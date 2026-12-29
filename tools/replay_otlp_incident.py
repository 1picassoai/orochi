#!/usr/bin/env python3
"""
OROCHI Telemetry — OpenTelemetry (OTLP/HTTP JSON) Incident Generator, Validator & Replayer
=========================================================================================

Generates, validates, and replays realistic multi-megabyte OpenTelemetry OTLP/HTTP JSON
bundles (`ExportTraceServiceRequest`, `ExportLogsServiceRequest`, `ExportMetricsServiceRequest`)
strictly conforming to the official OpenTelemetry OTLP/HTTP JSON specification, plus wraps
real LogHub production logs (OpenStack, HDFS_v1, BGL) into OTLP log payloads with ground-truth
anomaly manifests.

Scenarios:
  - scenario_a_crm_sql_cascade:
      API Gateway -> Auth Service -> Dynamics CRM Order Plugin -> Payment Integration Webhook
      -> SQL Server connection pool exhaustion & TLS handshake timeout cascade buried in
      15,000+ noisy healthy spans & logs.
  - scenario_b_otel_checkout_backpressure:
      OpenTelemetry Demo topology (Frontend -> CheckoutService -> CartService -> PaymentService
      -> FraudDetection API timeout & gRPC DEADLINE_EXCEEDED retry storm + Kafka rebalance +
      Redis eviction storm) with OTLP/Prometheus metrics spikes (`http_server_duration_ms`,
      `db_pool_wait_ms`, `redis_evicted_keys`).
  - scenario_c_loghub_cluster_outage:
      Real production LogHub logs (OpenStack Nova/Compute/Network + HDFS_v1 block corruption /
      DataNode failures) packaged into OTLP ExportLogsServiceRequest JSON using official
      LogHub anomaly labels as ground truth.

Usage:
  # Generate Scenario A & B bundles + validate strictly against OTLP JSON schema
  python3 tools/replay_otlp_incident.py generate --out datasets/enterprise_logs/otlp --scenarios A B

  # Generate Scenario C from extracted LogHub OpenStack + HDFS_v1 directories
  python3 tools/replay_otlp_incident.py wrap-loghub \
      --openstack-dir /workspace/datasets/loghub/OpenStack \
      --hdfs-dir /workspace/datasets/loghub/HDFS_v1 \
      --out /workspace/datasets/otlp/scenario_c_loghub_cluster_outage \
      --max-lines 25000

  # Validate any OTLP bundle directory
  python3 tools/replay_otlp_incident.py validate --bundle datasets/enterprise_logs/otlp/scenario_a_crm_sql_cascade

  # Replay an OTLP bundle against an OTLP/HTTP receiver (e.g., OROCHI Telemetry or OTel Collector)
  python3 tools/replay_otlp_incident.py replay \
      --bundle datasets/enterprise_logs/otlp/scenario_a_crm_sql_cascade \
      --endpoint http://127.0.0.1:4318 \
      --batch-size 250 --delay-ms 10
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ---------------------------------------------------------------------------
# OTLP/HTTP JSON Helpers (Strict Proto3-JSON Mapping)
# ---------------------------------------------------------------------------

def attr_str(key: str, value: str) -> Dict[str, Any]:
    return {"key": key, "value": {"stringValue": str(value)}}


def attr_int(key: str, value: int) -> Dict[str, Any]:
    # OTLP Proto3 JSON encodes int64 as decimal string
    return {"key": key, "value": {"intValue": str(int(value))}}


def attr_double(key: str, value: float) -> Dict[str, Any]:
    return {"key": key, "value": {"doubleValue": float(value)}}


def attr_bool(key: str, value: bool) -> Dict[str, Any]:
    return {"key": key, "value": {"boolValue": bool(value)}}


def make_resource(
    service_name: str,
    service_version: str,
    namespace: str,
    host: str,
    pod: str,
    sdk_lang: str,
    cluster: str = "prod-eu-west-1",
    env: str = "production",
) -> Dict[str, Any]:
    return {
        "attributes": [
            attr_str("service.name", service_name),
            attr_str("service.version", service_version),
            attr_str("service.namespace", namespace),
            attr_str("deployment.environment.name", env),
            attr_str("host.name", host),
            attr_str("k8s.cluster.name", cluster),
            attr_str("k8s.namespace.name", namespace),
            attr_str("k8s.pod.name", pod),
            attr_str("telemetry.sdk.name", "opentelemetry"),
            attr_str("telemetry.sdk.language", sdk_lang),
            attr_str("telemetry.sdk.version", "1.28.0"),
        ]
    }


def hex_id(rng: random.Random, num_bytes: int) -> str:
    return "".join(f"{rng.randrange(256):02x}" for _ in range(num_bytes))


def ns_str(epoch_sec: float) -> str:
    return str(int(epoch_sec * 1_000_000_000))


# SpanKind enum values (OTLP proto)
SPAN_KIND_INTERNAL = 1
SPAN_KIND_SERVER = 2
SPAN_KIND_CLIENT = 3
SPAN_KIND_PRODUCER = 4
SPAN_KIND_CONSUMER = 5

# StatusCode enum values (OTLP proto)
STATUS_UNSET = 0
STATUS_OK = 1
STATUS_ERROR = 2

# SeverityNumber enum values (OTLP proto)
SEV_DEBUG = 5
SEV_INFO = 9
SEV_WARN = 13
SEV_ERROR = 17
SEV_FATAL = 21


class TelemetryCollector:
    """Groups spans, logs, and metrics by (service_name, scope_name) into valid OTLP JSON."""

    def __init__(self) -> None:
        self.resources: Dict[str, Dict[str, Any]] = {}
        self.spans: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        self.logs: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        self.metrics: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}

    def register_service(self, service_name: str, resource: Dict[str, Any]) -> None:
        self.resources[service_name] = resource

    def add_span(
        self,
        service: str,
        scope_name: str,
        scope_version: str,
        span: Dict[str, Any],
    ) -> None:
        self.spans.setdefault((service, scope_name, scope_version), []).append(span)

    def add_log(
        self,
        service: str,
        scope_name: str,
        scope_version: str,
        record: Dict[str, Any],
    ) -> None:
        self.logs.setdefault((service, scope_name, scope_version), []).append(record)

    def add_metric(
        self,
        service: str,
        scope_name: str,
        scope_version: str,
        metric: Dict[str, Any],
    ) -> None:
        self.metrics.setdefault((service, scope_name, scope_version), []).append(metric)

    def build_traces_request(self) -> Dict[str, Any]:
        by_svc: Dict[str, List[Dict[str, Any]]] = {}
        for (svc, sname, sver), span_list in self.spans.items():
            by_svc.setdefault(svc, []).append(
                {
                    "scope": {"name": sname, "version": sver},
                    "spans": span_list,
                }
            )
        return {
            "resourceSpans": [
                {
                    "resource": self.resources[svc],
                    "scopeSpans": scope_list,
                    "schemaUrl": "https://opentelemetry.io/schemas/1.28.0",
                }
                for svc, scope_list in by_svc.items()
            ]
        }

    def build_logs_request(self) -> Dict[str, Any]:
        by_svc: Dict[str, List[Dict[str, Any]]] = {}
        for (svc, sname, sver), log_list in self.logs.items():
            by_svc.setdefault(svc, []).append(
                {
                    "scope": {"name": sname, "version": sver},
                    "logRecords": log_list,
                }
            )
        return {
            "resourceLogs": [
                {
                    "resource": self.resources[svc],
                    "scopeLogs": scope_list,
                    "schemaUrl": "https://opentelemetry.io/schemas/1.28.0",
                }
                for svc, scope_list in by_svc.items()
            ]
        }

    def build_metrics_request(self) -> Dict[str, Any]:
        by_svc: Dict[str, List[Dict[str, Any]]] = {}
        for (svc, sname, sver), metric_list in self.metrics.items():
            by_svc.setdefault(svc, []).append(
                {
                    "scope": {"name": sname, "version": sver},
                    "metrics": metric_list,
                }
            )
        return {
            "resourceMetrics": [
                {
                    "resource": self.resources[svc],
                    "scopeMetrics": scope_list,
                    "schemaUrl": "https://opentelemetry.io/schemas/1.28.0",
                }
                for svc, scope_list in by_svc.items()
            ]
        }


# ---------------------------------------------------------------------------
# Scenario A: CRM/Dynamics Plugin & SQL Connection Pool Cascade
# ---------------------------------------------------------------------------

def generate_scenario_a(
    out_dir: Path,
    seed: int = 42,
    healthy_traces: int = 4200,
    incident_traces: int = 65,
) -> Dict[str, Any]:
    """
    Generates Scenario A:
      API Gateway -> Auth Service -> Dynamics CRM Order Plugin -> Payment Integration Webhook
      -> SQL Server connection pool exhaustion & TLS handshake timeout cascade.
      ~16,000+ spans & ~10,000+ logs (~26,000+ total noisy healthy records burying 65 correlated
      multi-service cascade traces).
    """
    rng = random.Random(seed)
    col = TelemetryCollector()

    services = {
        "api-gateway": ("2.14.3", "edge-ingress", "gw-eu-01.corp.internal", "api-gateway-7c9d4b-k8m2x", "go"),
        "auth-service": ("4.2.1", "identity", "id-eu-02.corp.internal", "auth-service-5f8b6c-9p2qr", "java"),
        "dynamics-crm-order-plugin": ("9.2.2410.14", "crm-erp", "crm-win-04.corp.internal", "dynamics-crm-plugin-6b4d9-v7t1n", "dotnet"),
        "payment-webhook-integrator": ("3.8.0", "integrations", "int-eu-03.corp.internal", "payment-webhook-8d2f1-x4w8z", "nodejs"),
        "sqlserver-orders-db": ("16.0.4150", "data-tier", "sql-ag-primary-01.corp.internal", "mssql-orders-ag-0", "cpp"),
    }
    for svc, (ver, ns, host, pod, lang) in services.items():
        col.register_service(svc, make_resource(svc, ver, ns, host, pod, lang))

    # 12-minute incident timeline: t0..t0+720s
    # Incident window: t0+360s .. t0+510s (2.5 minutes buried right in the middle!)
    base_ts = 1735500000.0
    incident_start = base_ts + 360.0
    incident_peak = base_ts + 402.0
    incident_end = base_ts + 510.0

    healthy_endpoints = [
        ("GET", "/api/v2/accounts/{id}", 200, "DynamicsCRM.AccountRetrievePlugin", "SELECT AccountId, CreditLimit FROM AccountBase WHERE AccountId = @p0"),
        ("GET", "/api/v2/orders/{id}/status", 200, "DynamicsCRM.OrderStatusPlugin", "SELECT OrderId, StateCode, TotalAmount FROM SalesOrderBase WHERE OrderId = @p0"),
        ("POST", "/api/v2/orders/finalize", 200, "DynamicsCRM.OrderFinalizePlugin", "UPDATE SalesOrderBase SET StateCode = 3, ModifiedOn = GETUTCDATE() WHERE OrderId = @p0"),
        ("POST", "/api/v2/crm/sync", 202, "DynamicsCRM.ContactSyncPlugin", "MERGE ContactExtensionBase USING @batch AS src ON ContactId = src.ContactId"),
        ("GET", "/healthz", 200, None, None),
    ]

    tenants = ["acme-uk-001", "nordic-logistics-014", "helios-manufacturing-089", "vanguard-retail-203", "solaris-energy-042"]
    incident_trace_ids: List[str] = []
    span_count = 0
    log_count = 0

    # 1) Generate thousands of noisy healthy traces & logs across the entire 12-minute window
    for i in range(healthy_traces):
        t = base_ts + rng.uniform(0.0, 720.0)
        method, path, status, plugin_name, sql_stmt = rng.choice(healthy_endpoints)
        tenant = rng.choice(tenants)
        req_id = f"req-{i:06d}-{rng.randrange(1000,9999)}"
        trace_id = hex_id(rng, 16)

        gw_span_id = hex_id(rng, 8)
        gw_dur = rng.uniform(0.008, 0.085) if plugin_name else rng.uniform(0.001, 0.005)
        col.add_span(
            "api-gateway",
            "io.opentelemetry.kong",
            "2.14.3",
            {
                "traceId": trace_id,
                "spanId": gw_span_id,
                "name": f"{method} {path}",
                "kind": SPAN_KIND_SERVER,
                "startTimeUnixNano": ns_str(t),
                "endTimeUnixNano": ns_str(t + gw_dur),
                "attributes": [
                    attr_str("http.request.method", method),
                    attr_str("http.route", path),
                    attr_int("http.response.status_code", status),
                    attr_str("tenant.id", tenant),
                    attr_str("x.request.id", req_id),
                ],
                "status": {"code": STATUS_OK},
            },
        )
        span_count += 1

        if i % 3 == 0:
            col.add_log(
                "api-gateway",
                "gateway.access",
                "2.14.3",
                {
                    "timeUnixNano": ns_str(t + gw_dur),
                    "observedTimeUnixNano": ns_str(t + gw_dur + 0.0005),
                    "severityNumber": SEV_INFO,
                    "severityText": "INFO",
                    "traceId": trace_id,
                    "spanId": gw_span_id,
                    "body": {"stringValue": f"access_log method={method} route={path} status={status} tenant={tenant} latency_ms={gw_dur*1000:.1f} req_id={req_id}"},
                    "attributes": [attr_str("tenant.id", tenant), attr_int("http.response.status_code", status)],
                },
            )
            log_count += 1

        if not plugin_name:
            continue

        # Auth span
        auth_span_id = hex_id(rng, 8)
        auth_dur = rng.uniform(0.003, 0.014)
        col.add_span(
            "auth-service",
            "io.opentelemetry.spring-security",
            "4.2.1",
            {
                "traceId": trace_id,
                "spanId": auth_span_id,
                "parentSpanId": gw_span_id,
                "name": "OIDC.IntrospectToken",
                "kind": SPAN_KIND_SERVER,
                "startTimeUnixNano": ns_str(t + 0.001),
                "endTimeUnixNano": ns_str(t + 0.001 + auth_dur),
                "attributes": [
                    attr_str("enduser.scope", "crm.orders.write"),
                    attr_str("auth.token.cache", "hit"),
                    attr_str("tenant.id", tenant),
                ],
                "status": {"code": STATUS_OK},
            },
        )
        span_count += 1

        # Dynamics CRM Plugin span
        crm_span_id = hex_id(rng, 8)
        crm_start = t + 0.002 + auth_dur
        crm_dur = rng.uniform(0.012, 0.055)
        col.add_span(
            "dynamics-crm-order-plugin",
            "OpenTelemetry.Instrumentation.DynamicsCRM",
            "9.2.2410",
            {
                "traceId": trace_id,
                "spanId": crm_span_id,
                "parentSpanId": gw_span_id,
                "name": f"ExecutePlugin {plugin_name}",
                "kind": SPAN_KIND_SERVER,
                "startTimeUnixNano": ns_str(crm_start),
                "endTimeUnixNano": ns_str(crm_start + crm_dur),
                "attributes": [
                    attr_str("crm.plugin.type", plugin_name),
                    attr_str("crm.org.name", tenant),
                    attr_int("crm.plugin.depth", 1),
                    attr_int("db.pool.active_connections", rng.randint(14, 32)),
                    attr_int("db.pool.max_connections", 100),
                ],
                "status": {"code": STATUS_OK},
            },
        )
        span_count += 1

        # SQL Server span
        sql_span_id = hex_id(rng, 8)
        sql_start = crm_start + 0.003
        sql_dur = rng.uniform(0.003, 0.018)
        col.add_span(
            "sqlserver-orders-db",
            "OpenTelemetry.Instrumentation.SqlClient",
            "1.9.0",
            {
                "traceId": trace_id,
                "spanId": sql_span_id,
                "parentSpanId": crm_span_id,
                "name": "MSSQL OrdersDB",
                "kind": SPAN_KIND_CLIENT,
                "startTimeUnixNano": ns_str(sql_start),
                "endTimeUnixNano": ns_str(sql_start + sql_dur),
                "attributes": [
                    attr_str("db.system", "mssql"),
                    attr_str("db.name", "CRM_Orders_Prod"),
                    attr_str("db.statement", sql_stmt),
                    attr_str("server.address", "sql-ag-primary-01.corp.internal"),
                    attr_int("server.port", 1433),
                    attr_double("db.pool.wait_ms", round(rng.uniform(0.1, 1.8), 2)),
                ],
                "status": {"code": STATUS_OK},
            },
        )
        span_count += 1

        # Payment webhook span on order finalize
        if path == "/api/v2/orders/finalize":
            pay_span_id = hex_id(rng, 8)
            pay_start = sql_start + sql_dur + 0.001
            pay_dur = rng.uniform(0.018, 0.060)
            col.add_span(
                "payment-webhook-integrator",
                "@opentelemetry/instrumentation-http",
                "0.54.0",
                {
                    "traceId": trace_id,
                    "spanId": pay_span_id,
                    "parentSpanId": crm_span_id,
                    "name": "POST https://psp-eu-west.gateway.example/v3/webhooks/capture",
                    "kind": SPAN_KIND_CLIENT,
                    "startTimeUnixNano": ns_str(pay_start),
                    "endTimeUnixNano": ns_str(pay_start + pay_dur),
                    "attributes": [
                        attr_str("http.request.method", "POST"),
                        attr_str("server.address", "psp-eu-west.gateway.example"),
                        attr_int("server.port", 443),
                        attr_int("http.response.status_code", 200),
                        attr_str("tls.protocol.version", "1.3"),
                        attr_double("tls.handshake.duration_ms", round(rng.uniform(4.2, 11.5), 2)),
                    ],
                    "status": {"code": STATUS_OK},
                },
            )
            span_count += 1

        # Routine healthy plugin/worker logs (high noise)
        if i % 2 == 0:
            col.add_log(
                "dynamics-crm-order-plugin",
                "DynamicsCRM.PluginHost",
                "9.2.2410",
                {
                    "timeUnixNano": ns_str(crm_start + crm_dur),
                    "observedTimeUnixNano": ns_str(crm_start + crm_dur + 0.0004),
                    "severityNumber": SEV_INFO if i % 6 != 0 else SEV_DEBUG,
                    "severityText": "INFO" if i % 6 != 0 else "DEBUG",
                    "traceId": trace_id,
                    "spanId": crm_span_id,
                    "body": {"stringValue": f"Plugin {plugin_name} completed for org={tenant} in {crm_dur*1000:.1f}ms (pool_active={rng.randint(14,32)}/100, retries=0)"},
                    "attributes": [attr_str("crm.plugin.type", plugin_name), attr_str("tenant.id", tenant)],
                },
            )
            log_count += 1

    # Add harmless background warning noise (red herrings!)
    red_herrings = [
        ("auth-service", SEV_WARN, "WARN", "JWKS background refresh took 412ms (threshold 300ms); cached keys still valid for 23h"),
        ("api-gateway", SEV_WARN, "WARN", "Client 10.42.8.19 sent deprecated header X-Legacy-Client-Version=1.4; ignored"),
        ("dynamics-crm-order-plugin", SEV_WARN, "WARN", "Optional telemetry enrichment field 'CampaignSourceCode' was null on order sync; defaulted to NONE"),
        ("payment-webhook-integrator", SEV_INFO, "INFO", "Scheduled webhook certificate inventory audit passed for 4/5 secondary endpoints"),
    ]
    for k in range(420):
        svc, sev_n, sev_t, msg = rng.choice(red_herrings)
        t = base_ts + rng.uniform(0.0, 720.0)
        col.add_log(
            svc,
            f"{svc}.background",
            "1.0.0",
            {
                "timeUnixNano": ns_str(t),
                "observedTimeUnixNano": ns_str(t + 0.001),
                "severityNumber": sev_n,
                "severityText": sev_t,
                "body": {"stringValue": msg},
                "attributes": [attr_str("log.category", "background_housekeeping")],
            },
        )
        log_count += 1

    # 2) Inject the genuine correlated multi-service incident cascade (65 failing traces)
    # Phase 1 (t0+360..t0+402): External PSP TLS 1.3 handshake timeout -> CRM plugin holds UPDLOCK SQL txn open for 30s
    # Phase 2 (t0+402..t0+510): ADO.NET SQL connection pool (Max Pool Size=100) completely exhausted -> Auth & CRM 503/504 cascade
    for idx in range(incident_traces):
        if idx < 22:
            # Phase 1: TLS handshake timeout holding SQL transaction open
            t = incident_start + (idx / 22.0) * 42.0 + rng.uniform(-0.3, 0.3)
            phase = "phase1_tls_timeout_holding_sql_lock"
        else:
            # Phase 2: Full SQL connection pool exhaustion across Order + CRM Sync + Auth
            t = incident_peak + ((idx - 22) / max(1, incident_traces - 22)) * 105.0 + rng.uniform(-0.5, 0.5)
            phase = "phase2_sql_pool_exhaustion_cascade"

        trace_id = hex_id(rng, 16)
        incident_trace_ids.append(trace_id)
        tenant = tenants[idx % len(tenants)]
        order_id = f"SO-2026-{90000 + idx}"

        gw_span_id = hex_id(rng, 8)
        auth_span_id = hex_id(rng, 8)
        crm_span_id = hex_id(rng, 8)
        sql_span_id = hex_id(rng, 8)
        pay_span_id = hex_id(rng, 8)

        if phase == "phase1_tls_timeout_holding_sql_lock":
            tls_wait = rng.uniform(29.8, 30.2)
            gw_dur = tls_wait + 0.12
            col.add_span(
                "api-gateway",
                "io.opentelemetry.kong",
                "2.14.3",
                {
                    "traceId": trace_id,
                    "spanId": gw_span_id,
                    "name": "POST /api/v2/orders/finalize",
                    "kind": SPAN_KIND_SERVER,
                    "startTimeUnixNano": ns_str(t),
                    "endTimeUnixNano": ns_str(t + gw_dur),
                    "attributes": [
                        attr_str("http.request.method", "POST"),
                        attr_str("http.route", "/api/v2/orders/finalize"),
                        attr_int("http.response.status_code", 504),
                        attr_str("error.type", "GATEWAY_TIMEOUT"),
                        attr_str("tenant.id", tenant),
                        attr_str("order.id", order_id),
                    ],
                    "status": {"code": STATUS_ERROR, "message": "upstream request timeout after 30000ms"},
                },
            )
            col.add_span(
                "dynamics-crm-order-plugin",
                "OpenTelemetry.Instrumentation.DynamicsCRM",
                "9.2.2410",
                {
                    "traceId": trace_id,
                    "spanId": crm_span_id,
                    "parentSpanId": gw_span_id,
                    "name": "ExecutePlugin DynamicsCRM.OrderFinalizePlugin",
                    "kind": SPAN_KIND_SERVER,
                    "startTimeUnixNano": ns_str(t + 0.015),
                    "endTimeUnixNano": ns_str(t + 0.015 + tls_wait + 0.05),
                    "attributes": [
                        attr_str("crm.plugin.type", "DynamicsCRM.OrderFinalizePlugin"),
                        attr_bool("db.transaction.open_during_external_call", True),
                        attr_str("db.lock.held", "UPDLOCK SalesOrderBase"),
                        attr_int("db.pool.active_connections", min(100, 48 + idx * 3)),
                        attr_int("db.pool.max_connections", 100),
                        attr_str("order.id", order_id),
                    ],
                    "events": [
                        {
                            "timeUnixNano": ns_str(t + 0.015 + tls_wait),
                            "name": "exception",
                            "attributes": [
                                attr_str("exception.type", "System.Threading.Tasks.TaskCanceledException"),
                                attr_str("exception.message", "PaymentWebhookClient.CaptureAsync timed out after 30000ms while holding active SQL transaction on SalesOrderBase"),
                                attr_str("exception.stacktrace", "at DynamicsCRM.Plugins.OrderFinalizePlugin.Execute(IServiceProvider sp) in OrderFinalizePlugin.cs:line 214\n  at DynamicsCRM.Integrations.PaymentWebhookClient.CaptureAsync(OrderDto order) in PaymentWebhookClient.cs:line 89"),
                            ],
                        }
                    ],
                    "status": {"code": STATUS_ERROR, "message": "Synchronous external webhook timeout while holding DB transaction"},
                },
            )
            col.add_span(
                "payment-webhook-integrator",
                "@opentelemetry/instrumentation-http",
                "0.54.0",
                {
                    "traceId": trace_id,
                    "spanId": pay_span_id,
                    "parentSpanId": crm_span_id,
                    "name": "POST https://psp-eu-west.gateway.example/v3/webhooks/capture",
                    "kind": SPAN_KIND_CLIENT,
                    "startTimeUnixNano": ns_str(t + 0.045),
                    "endTimeUnixNano": ns_str(t + 0.045 + tls_wait),
                    "attributes": [
                        attr_str("http.request.method", "POST"),
                        attr_str("server.address", "psp-eu-west.gateway.example"),
                        attr_int("server.port", 443),
                        attr_str("tls.protocol.version", "1.3"),
                        attr_str("error.type", "ERR_TLS_HANDSHAKE_TIMEOUT"),
                        attr_str("tls.ocsp.status", "staple_expired_intermediate_ca_ocsp_responder_unreachable"),
                        attr_double("tls.handshake.duration_ms", round(tls_wait * 1000.0, 1)),
                    ],
                    "events": [
                        {
                            "timeUnixNano": ns_str(t + 0.045 + tls_wait),
                            "name": "exception",
                            "attributes": [
                                attr_str("exception.type", "ERR_TLS_HANDSHAKE_TIMEOUT"),
                                attr_str("exception.message", "TLS 1.3 handshake to psp-eu-west.gateway.example:443 timed out after 30000ms (OCSP responder 198.51.100.44:80 ETIMEDOUT for DigiCert-PSP-Interm-G2)"),
                            ],
                        }
                    ],
                    "status": {"code": STATUS_ERROR, "message": "ERR_TLS_HANDSHAKE_TIMEOUT"},
                },
            )
            col.add_span(
                "sqlserver-orders-db",
                "OpenTelemetry.Instrumentation.SqlClient",
                "1.9.0",
                {
                    "traceId": trace_id,
                    "spanId": sql_span_id,
                    "parentSpanId": crm_span_id,
                    "name": "MSSQL BEGIN TRAN UPDLOCK SalesOrderBase",
                    "kind": SPAN_KIND_CLIENT,
                    "startTimeUnixNano": ns_str(t + 0.020),
                    "endTimeUnixNano": ns_str(t + 0.020 + tls_wait + 0.03),
                    "attributes": [
                        attr_str("db.system", "mssql"),
                        attr_str("db.name", "CRM_Orders_Prod"),
                        attr_str("db.statement", f"BEGIN TRAN; SELECT OrderId FROM SalesOrderBase WITH (UPDLOCK, ROWLOCK) WHERE OrderId = '{order_id}'; -- waiting on external webhook before COMMIT"),
                        attr_bool("db.transaction.rolled_back", True),
                    ],
                    "status": {"code": STATUS_ERROR, "message": "Transaction rolled back after 30s lock hold"},
                },
            )
            span_count += 4

            col.add_log(
                "payment-webhook-integrator",
                "payment.tls",
                "3.8.0",
                {
                    "timeUnixNano": ns_str(t + 0.045 + tls_wait),
                    "observedTimeUnixNano": ns_str(t + 0.045 + tls_wait + 0.001),
                    "severityNumber": SEV_ERROR,
                    "severityText": "ERROR",
                    "traceId": trace_id,
                    "spanId": pay_span_id,
                    "body": {"stringValue": f"ERR_TLS_HANDSHAKE_TIMEOUT host=psp-eu-west.gateway.example:443 order_id={order_id} elapsed_ms={tls_wait*1000:.0f} reason='OCSP stapling validation blocked on unreachable responder 198.51.100.44:80; keepAliveAgent socket pool exhausted'"},
                    "attributes": [attr_str("error.type", "ERR_TLS_HANDSHAKE_TIMEOUT"), attr_str("order.id", order_id)],
                },
            )
            log_count += 1
        else:
            # Phase 2: SQL Connection Pool completely saturated (100/100 active) -> 15s pool wait timeout!
            pool_wait = rng.uniform(15.0, 15.3)
            route = "/api/v2/orders/finalize" if idx % 2 == 0 else "/api/v2/crm/sync"
            col.add_span(
                "api-gateway",
                "io.opentelemetry.kong",
                "2.14.3",
                {
                    "traceId": trace_id,
                    "spanId": gw_span_id,
                    "name": f"POST {route}",
                    "kind": SPAN_KIND_SERVER,
                    "startTimeUnixNano": ns_str(t),
                    "endTimeUnixNano": ns_str(t + pool_wait + 0.04),
                    "attributes": [
                        attr_str("http.request.method", "POST"),
                        attr_str("http.route", route),
                        attr_int("http.response.status_code", 503),
                        attr_str("error.type", "SERVICE_UNAVAILABLE"),
                        attr_str("tenant.id", tenant),
                    ],
                    "status": {"code": STATUS_ERROR, "message": "HTTP 503 Service Unavailable (downstream DB pool exhaustion)"},
                },
            )
            # Auth service also intermittently fails when revocations DB query hits same SQL Server instance
            auth_failed = (idx % 3 == 0)
            col.add_span(
                "auth-service",
                "io.opentelemetry.spring-security",
                "4.2.1",
                {
                    "traceId": trace_id,
                    "spanId": auth_span_id,
                    "parentSpanId": gw_span_id,
                    "name": "OIDC.CheckTokenRevocation",
                    "kind": SPAN_KIND_SERVER,
                    "startTimeUnixNano": ns_str(t + 0.002),
                    "endTimeUnixNano": ns_str(t + (pool_wait if auth_failed else 0.011)),
                    "attributes": [
                        attr_str("tenant.id", tenant),
                        attr_str("db.instance", "sql-ag-primary-01.corp.internal"),
                    ],
                    "status": (
                        {"code": STATUS_ERROR, "message": "HikariPool-1 - Connection is not available, request timed out after 15000ms"}
                        if auth_failed
                        else {"code": STATUS_OK}
                    ),
                },
            )
            col.add_span(
                "dynamics-crm-order-plugin",
                "OpenTelemetry.Instrumentation.DynamicsCRM",
                "9.2.2410",
                {
                    "traceId": trace_id,
                    "spanId": crm_span_id,
                    "parentSpanId": gw_span_id,
                    "name": "ExecutePlugin DynamicsCRM.OrderFinalizePlugin",
                    "kind": SPAN_KIND_SERVER,
                    "startTimeUnixNano": ns_str(t + 0.012),
                    "endTimeUnixNano": ns_str(t + 0.012 + pool_wait),
                    "attributes": [
                        attr_str("crm.plugin.type", "DynamicsCRM.OrderFinalizePlugin"),
                        attr_int("db.pool.active_connections", 100),
                        attr_int("db.pool.max_connections", 100),
                        attr_int("db.pool.pending_waiters", rng.randint(64, 185)),
                        attr_double("db.pool.wait_ms", round(pool_wait * 1000.0, 1)),
                    ],
                    "events": [
                        {
                            "timeUnixNano": ns_str(t + 0.012 + pool_wait),
                            "name": "exception",
                            "attributes": [
                                attr_str("exception.type", "System.InvalidOperationException"),
                                attr_str("exception.message", "Timeout expired. The timeout period elapsed prior to obtaining a connection from the pool. This may have occurred because all pooled connections were in use and max pool size (100) was reached."),
                                attr_str("exception.stacktrace", "at Microsoft.Data.SqlClient.SqlConnection.TryOpen(TaskCompletionSource`1 retry)\n  at DynamicsCRM.Data.OrderRepository.BeginOrderTransactionAsync() in OrderRepository.cs:line 64"),
                            ],
                        }
                    ],
                    "status": {"code": STATUS_ERROR, "message": "ADO.NET SQL Connection Pool Exhausted (100/100)"},
                },
            )
            col.add_span(
                "sqlserver-orders-db",
                "OpenTelemetry.Instrumentation.SqlClient",
                "1.9.0",
                {
                    "traceId": trace_id,
                    "spanId": sql_span_id,
                    "parentSpanId": crm_span_id,
                    "name": "MSSQL PoolAcquire CRM_Orders_Prod",
                    "kind": SPAN_KIND_CLIENT,
                    "startTimeUnixNano": ns_str(t + 0.014),
                    "endTimeUnixNano": ns_str(t + 0.014 + pool_wait),
                    "attributes": [
                        attr_str("db.system", "mssql"),
                        attr_str("db.name", "CRM_Orders_Prod"),
                        attr_str("error.type", "SQL_POOL_WAIT_TIMEOUT"),
                        attr_int("db.mssql.error_number", -2),
                        attr_double("db.pool.wait_ms", round(pool_wait * 1000.0, 1)),
                    ],
                    "status": {"code": STATUS_ERROR, "message": "PoolWaitTimeout after 15000ms (100/100 connections held by OrderFinalizePlugin)"},
                },
            )
            span_count += 4

            col.add_log(
                "dynamics-crm-order-plugin",
                "DynamicsCRM.SqlPool",
                "9.2.2410",
                {
                    "timeUnixNano": ns_str(t + 0.012 + pool_wait),
                    "observedTimeUnixNano": ns_str(t + 0.012 + pool_wait + 0.001),
                    "severityNumber": SEV_FATAL if idx % 5 == 0 else SEV_ERROR,
                    "severityText": "FATAL" if idx % 5 == 0 else "ERROR",
                    "traceId": trace_id,
                    "spanId": crm_span_id,
                    "body": {"stringValue": f"System.InvalidOperationException: SQL connection pool exhausted (active=100/100, waiters={rng.randint(64,185)}, wait_ms={pool_wait*1000:.0f}) on sql-ag-primary-01/CRM_Orders_Prod; top holder=DynamicsCRM.OrderFinalizePlugin awaiting PaymentWebhookClient"},
                    "attributes": [attr_str("error.type", "SQL_POOL_WAIT_TIMEOUT"), attr_str("tenant.id", tenant)],
                },
            )
            log_count += 1

    # 3) Generate OTLP Metrics (15s resolution over 12 minutes = 48 buckets)
    http_dp, pool_wait_dp, pool_active_dp, tls_dp = [], [], [], []
    for step in range(48):
        ts = base_ts + step * 15.0
        in_p1 = incident_start <= ts < incident_peak
        in_p2 = incident_peak <= ts <= incident_end
        if in_p1:
            p99_http = rng.uniform(4200.0, 29800.0)
            p_wait = rng.uniform(45.0, 1200.0)
            p_active = min(100, int(45 + (ts - incident_start) * 1.4))
            tls_ms = rng.uniform(18000.0, 30000.0)
        elif in_p2:
            p99_http = rng.uniform(15100.0, 30200.0)
            p_wait = rng.uniform(14800.0, 15400.0)
            p_active = 100
            tls_ms = rng.uniform(25000.0, 30000.0)
        else:
            p99_http = rng.uniform(28.0, 74.0)
            p_wait = rng.uniform(0.3, 2.1)
            p_active = rng.randint(16, 29)
            tls_ms = rng.uniform(5.0, 12.0)

        http_dp.append({"timeUnixNano": ns_str(ts), "asDouble": round(p99_http, 2), "attributes": [attr_str("http.route", "/api/v2/orders/finalize")]})
        pool_wait_dp.append({"timeUnixNano": ns_str(ts), "asDouble": round(p_wait, 2), "attributes": [attr_str("db.name", "CRM_Orders_Prod")]})
        pool_active_dp.append({"timeUnixNano": ns_str(ts), "asInt": str(p_active), "attributes": [attr_str("db.name", "CRM_Orders_Prod")]})
        tls_dp.append({"timeUnixNano": ns_str(ts), "asDouble": round(tls_ms, 2), "attributes": [attr_str("server.address", "psp-eu-west.gateway.example")]})

    col.add_metric(
        "api-gateway",
        "io.opentelemetry.kong.metrics",
        "2.14.3",
        {"name": "http_server_duration_ms", "description": "HTTP server request duration p99", "unit": "ms", "gauge": {"dataPoints": http_dp}},
    )
    col.add_metric(
        "dynamics-crm-order-plugin",
        "OpenTelemetry.Instrumentation.SqlClient",
        "1.9.0",
        {"name": "db_pool_wait_ms", "description": "ADO.NET SQL connection pool acquisition wait time", "unit": "ms", "gauge": {"dataPoints": pool_wait_dp}},
    )
    col.add_metric(
        "dynamics-crm-order-plugin",
        "OpenTelemetry.Instrumentation.SqlClient",
        "1.9.0",
        {"name": "db_pool_active_connections", "description": "Active SQL Server pooled connections (max 100)", "unit": "{connection}", "gauge": {"dataPoints": pool_active_dp}},
    )
    col.add_metric(
        "payment-webhook-integrator",
        "@opentelemetry/instrumentation-http",
        "0.54.0",
        {"name": "tls_handshake_duration_ms", "description": "Outbound PSP TLS 1.3 handshake duration", "unit": "ms", "gauge": {"dataPoints": tls_dp}},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    traces_req = col.build_traces_request()
    logs_req = col.build_logs_request()
    metrics_req = col.build_metrics_request()

    ground_truth = {
        "scenario_id": "scenario_a_crm_sql_cascade",
        "title": "CRM/Dynamics Plugin & SQL Connection Pool Cascade",
        "timeline_utc": {
            "window_start_unix": base_ts,
            "incident_start_unix": incident_start,
            "pool_saturation_unix": incident_peak,
            "incident_end_unix": incident_end,
            "window_end_unix": base_ts + 720.0,
        },
        "counts": {
            "total_spans": span_count,
            "total_logs": log_count,
            "healthy_traces": healthy_traces,
            "incident_traces": incident_traces,
            "metric_series": 4,
        },
        "root_cause_chain": [
            {
                "step": 1,
                "service": "payment-webhook-integrator",
                "fault": "ERR_TLS_HANDSHAKE_TIMEOUT (30,000ms) connecting to psp-eu-west.gateway.example:443 caused by expired intermediate CA OCSP staple and unreachable OCSP responder 198.51.100.44:80",
            },
            {
                "step": 2,
                "service": "dynamics-crm-order-plugin",
                "fault": "OrderFinalizePlugin holds an open MSSQL transaction (UPDLOCK on SalesOrderBase) synchronously across the 30s outbound PaymentWebhookClient.CaptureAsync call (OrderFinalizePlugin.cs:214)",
            },
            {
                "step": 3,
                "service": "sqlserver-orders-db",
                "fault": "ADO.NET connection pool saturates at 100/100 active connections within 42s -> System.InvalidOperationException PoolWaitTimeout (15,000ms) across CRM_Orders_Prod",
            },
            {
                "step": 4,
                "service": "auth-service -> api-gateway",
                "fault": "Shared SQL Server instance starves auth-service OIDC token revocation queries (HikariPool-1 timeout), cascading into 503/504 errors at api-gateway",
            },
        ],
        "red_herrings": [
            "auth-service JWKS background refresh 412ms warning (cached keys valid 23h)",
            "api-gateway deprecated header X-Legacy-Client-Version=1.4 warning",
            "dynamics-crm-order-plugin null CampaignSourceCode warning",
        ],
        "sample_incident_trace_ids": incident_trace_ids[:10],
    }

    _write_bundle(out_dir, traces_req, logs_req, metrics_req, ground_truth)
    return ground_truth


# ---------------------------------------------------------------------------
# Scenario B: OpenTelemetry Demo Checkout & Redis/Kafka Backpressure Storm
# ---------------------------------------------------------------------------

def generate_scenario_b(
    out_dir: Path,
    seed: int = 1337,
    healthy_traces: int = 3600,
    incident_traces: int = 80,
) -> Dict[str, Any]:
    """
    Generates Scenario B (OpenTelemetry Demo microservices topology):
      frontend -> checkoutservice -> cartservice (Redis) -> paymentservice -> frauddetectionservice
      + Kafka consumer group rebalance lag + gRPC DEADLINE_EXCEEDED retry storm + Redis eviction storm
      + Prometheus/OTLP metrics (`http_server_duration_ms`, `db_pool_wait_ms`, `redis_evicted_keys`).
    """
    rng = random.Random(seed)
    col = TelemetryCollector()

    services = {
        "frontend": ("1.12.0", "otel-demo", "node-app-01.k8s.local", "frontend-6d9c7f84b-2k9mp", "nodejs"),
        "checkoutservice": ("1.12.0", "otel-demo", "node-app-02.k8s.local", "checkoutservice-7b8d5c9f-8w4qt", "go"),
        "cartservice": ("1.12.0", "otel-demo", "node-app-02.k8s.local", "cartservice-5c4e9a12-x7n3v", "dotnet"),
        "paymentservice": ("1.12.0", "otel-demo", "node-app-03.k8s.local", "paymentservice-9f2a1d7c-m5r8k", "nodejs"),
        "frauddetectionservice": ("1.12.0", "otel-demo", "node-app-03.k8s.local", "frauddetectionservice-4a7e3b2-p9j6l", "java"),
        "productcatalogservice": ("1.12.0", "otel-demo", "node-app-01.k8s.local", "productcatalogservice-8e1f6c4-q2v5w", "go"),
        "redis-cart": ("7.2.5", "otel-demo", "node-data-01.k8s.local", "redis-cart-0", "cpp"),
    }
    for svc, (ver, ns, host, pod, lang) in services.items():
        col.register_service(svc, make_resource(svc, ver, ns, host, pod, lang, cluster="otel-demo-prod"))

    base_ts = 1735503600.0
    incident_start = base_ts + 300.0
    incident_end = base_ts + 480.0

    skus = ["OLJCESPC7Z", "66VCHSJNUP", "1YMWWN1N4O", "L9ECAV7KIM", "2ZYFJ3GM2N", "0PUK6V6EV0"]
    span_count = 0
    log_count = 0
    incident_trace_ids: List[str] = []

    # 1) Noisy healthy microservices traffic (15,000+ spans + logs)
    for i in range(healthy_traces):
        t = base_ts + rng.uniform(0.0, 720.0)
        trace_id = hex_id(rng, 16)
        user_id = f"usr-{rng.randint(10000, 99999)}"
        sku = rng.choice(skus)
        is_checkout = (i % 2 == 0)

        fe_span = hex_id(rng, 8)
        if not is_checkout:
            # Healthy catalog browse (stays healthy even during incident!)
            cat_span = hex_id(rng, 8)
            cat_dur = rng.uniform(0.004, 0.018)
            fe_dur = cat_dur + rng.uniform(0.004, 0.012)
            col.add_span(
                "frontend",
                "@opentelemetry/instrumentation-http",
                "0.54.0",
                {
                    "traceId": trace_id,
                    "spanId": fe_span,
                    "name": f"GET /api/products/{sku}",
                    "kind": SPAN_KIND_SERVER,
                    "startTimeUnixNano": ns_str(t),
                    "endTimeUnixNano": ns_str(t + fe_dur),
                    "attributes": [
                        attr_str("http.request.method", "GET"),
                        attr_str("http.route", "/api/products/{id}"),
                        attr_int("http.response.status_code", 200),
                    ],
                    "status": {"code": STATUS_OK},
                },
            )
            col.add_span(
                "productcatalogservice",
                "go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc",
                "0.55.0",
                {
                    "traceId": trace_id,
                    "spanId": cat_span,
                    "parentSpanId": fe_span,
                    "name": "oteldemo.ProductCatalogService/GetProduct",
                    "kind": SPAN_KIND_SERVER,
                    "startTimeUnixNano": ns_str(t + 0.002),
                    "endTimeUnixNano": ns_str(t + 0.002 + cat_dur),
                    "attributes": [
                        attr_str("rpc.system", "grpc"),
                        attr_str("rpc.service", "oteldemo.ProductCatalogService"),
                        attr_str("rpc.method", "GetProduct"),
                        attr_int("rpc.grpc.status_code", 0),
                        attr_str("app.product.id", sku),
                    ],
                    "status": {"code": STATUS_OK},
                },
            )
            span_count += 2
            continue

        # Healthy full checkout chain (6 spans per trace!)
        chk_span = hex_id(rng, 8)
        cart_span = hex_id(rng, 8)
        redis_span = hex_id(rng, 8)
        pay_span = hex_id(rng, 8)
        fraud_span = hex_id(rng, 8)

        redis_dur = rng.uniform(0.001, 0.004)
        cart_dur = redis_dur + rng.uniform(0.004, 0.011)
        fraud_dur = rng.uniform(0.012, 0.045)
        pay_dur = fraud_dur + rng.uniform(0.008, 0.025)
        chk_dur = cart_dur + pay_dur + rng.uniform(0.008, 0.020)
        fe_dur = chk_dur + rng.uniform(0.005, 0.015)

        col.add_span("frontend", "@opentelemetry/instrumentation-http", "0.54.0", {
            "traceId": trace_id, "spanId": fe_span, "name": "POST /api/checkout", "kind": SPAN_KIND_SERVER,
            "startTimeUnixNano": ns_str(t), "endTimeUnixNano": ns_str(t + fe_dur),
            "attributes": [attr_str("http.request.method", "POST"), attr_str("http.route", "/api/checkout"), attr_int("http.response.status_code", 200), attr_str("app.user.id", user_id)],
            "status": {"code": STATUS_OK},
        })
        col.add_span("checkoutservice", "go.opentelemetry.io/otelgrpc", "0.55.0", {
            "traceId": trace_id, "spanId": chk_span, "parentSpanId": fe_span, "name": "oteldemo.CheckoutService/PlaceOrder", "kind": SPAN_KIND_SERVER,
            "startTimeUnixNano": ns_str(t + 0.003), "endTimeUnixNano": ns_str(t + 0.003 + chk_dur),
            "attributes": [attr_str("rpc.system", "grpc"), attr_str("rpc.service", "oteldemo.CheckoutService"), attr_str("rpc.method", "PlaceOrder"), attr_int("rpc.grpc.status_code", 0)],
            "status": {"code": STATUS_OK},
        })
        col.add_span("cartservice", "OpenTelemetry.Instrumentation.AspNetCore", "1.9.0", {
            "traceId": trace_id, "spanId": cart_span, "parentSpanId": chk_span, "name": "oteldemo.CartService/GetCart", "kind": SPAN_KIND_SERVER,
            "startTimeUnixNano": ns_str(t + 0.006), "endTimeUnixNano": ns_str(t + 0.006 + cart_dur),
            "attributes": [attr_str("rpc.system", "grpc"), attr_str("rpc.service", "oteldemo.CartService"), attr_int("rpc.grpc.status_code", 0), attr_str("app.user.id", user_id)],
            "status": {"code": STATUS_OK},
        })
        col.add_span("redis-cart", "OpenTelemetry.Instrumentation.StackExchangeRedis", "1.9.0", {
            "traceId": trace_id, "spanId": redis_span, "parentSpanId": cart_span, "name": "HGETALL", "kind": SPAN_KIND_CLIENT,
            "startTimeUnixNano": ns_str(t + 0.008), "endTimeUnixNano": ns_str(t + 0.008 + redis_dur),
            "attributes": [attr_str("db.system", "redis"), attr_str("db.statement", f"HGETALL cart:{user_id}"), attr_str("server.address", "redis-cart-0.otel-demo.svc")],
            "status": {"code": STATUS_OK},
        })
        col.add_span("paymentservice", "@opentelemetry/instrumentation-grpc", "0.54.0", {
            "traceId": trace_id, "spanId": pay_span, "parentSpanId": chk_span, "name": "oteldemo.PaymentService/Charge", "kind": SPAN_KIND_SERVER,
            "startTimeUnixNano": ns_str(t + 0.008 + cart_dur), "endTimeUnixNano": ns_str(t + 0.008 + cart_dur + pay_dur),
            "attributes": [attr_str("rpc.system", "grpc"), attr_str("rpc.service", "oteldemo.PaymentService"), attr_int("rpc.grpc.status_code", 0), attr_str("app.payment.amount", f"{rng.uniform(19.99, 499.0):.2f}")],
            "status": {"code": STATUS_OK},
        })
        col.add_span("frauddetectionservice", "io.opentelemetry.kafka-clients", "2.8.0", {
            "traceId": trace_id, "spanId": fraud_span, "parentSpanId": pay_span, "name": "oteldemo.FraudDetectionService/ScoreOrder", "kind": SPAN_KIND_SERVER,
            "startTimeUnixNano": ns_str(t + 0.011 + cart_dur), "endTimeUnixNano": ns_str(t + 0.011 + cart_dur + fraud_dur),
            "attributes": [attr_str("rpc.system", "grpc"), attr_str("messaging.system", "kafka"), attr_str("messaging.destination.name", "orders.created"), attr_double("fraud.risk_score", round(rng.uniform(0.01, 0.28), 3))],
            "status": {"code": STATUS_OK},
        })
        span_count += 6

        if i % 2 == 0:
            col.add_log("checkoutservice", "checkout.logger", "1.12.0", {
                "timeUnixNano": ns_str(t + 0.003 + chk_dur),
                "observedTimeUnixNano": ns_str(t + 0.004 + chk_dur),
                "severityNumber": SEV_INFO,
                "severityText": "INFO",
                "traceId": trace_id,
                "spanId": chk_span,
                "body": {"stringValue": f"Order placed user_id={user_id} sku={sku} total_ms={chk_dur*1000:.1f} payment=approved fraud_score=ok"},
                "attributes": [attr_str("app.user.id", user_id)],
            })
            log_count += 1

    # Harmless background log noise
    for k in range(1800):
        t = base_ts + rng.uniform(0.0, 720.0)
        svc = rng.choice(["productcatalogservice", "frontend", "cartservice", "frauddetectionservice"])
        msg = rng.choice([
            "Kafka consumer heartbeat OK group=fraud-scoring-cg generation=142",
            "Redis INFO memory used_memory_human=1.18G maxmemory_human=2.00G evicted_keys=0",
            "Product catalog cache refresh completed: 124 items loaded in 3.2ms",
            "gRPC keepalive ping acknowledged by peer",
        ])
        col.add_log(svc, f"{svc}.runtime", "1.12.0", {
            "timeUnixNano": ns_str(t),
            "observedTimeUnixNano": ns_str(t + 0.001),
            "severityNumber": SEV_INFO if k % 15 != 0 else SEV_WARN,
            "severityText": "INFO" if k % 15 != 0 else "WARN",
            "body": {"stringValue": msg if k % 15 != 0 else "CurrencyService exchange rate feed returned stale ETag; using cached ECB table"},
            "attributes": [attr_str("log.source", "runtime_heartbeat")],
        })
        log_count += 1

    # 2) Inject the genuine Multi-Service Backpressure & Retry Storm (80 failing traces with 5x retry fanout!)
    for idx in range(incident_traces):
        t = incident_start + (idx / float(incident_traces)) * (incident_end - incident_start) + rng.uniform(-0.4, 0.4)
        trace_id = hex_id(rng, 16)
        incident_trace_ids.append(trace_id)
        user_id = f"usr-inc-{5000 + idx}"

        fe_span = hex_id(rng, 8)
        chk_span = hex_id(rng, 8)
        cart_span = hex_id(rng, 8)
        redis_span = hex_id(rng, 8)
        pay_span = hex_id(rng, 8)

        # 5x aggressive gRPC retry storm (50ms backoff, no jitter, 2.0s deadline each -> 10.25s total)
        retry_total_dur = 10.25 + rng.uniform(0.05, 0.35)
        redis_oom = idx >= 25

        col.add_span("frontend", "@opentelemetry/instrumentation-http", "0.54.0", {
            "traceId": trace_id, "spanId": fe_span, "name": "POST /api/checkout", "kind": SPAN_KIND_SERVER,
            "startTimeUnixNano": ns_str(t), "endTimeUnixNano": ns_str(t + retry_total_dur + 0.08),
            "attributes": [
                attr_str("http.request.method", "POST"),
                attr_str("http.route", "/api/checkout"),
                attr_int("http.response.status_code", 504),
                attr_str("error.type", "GATEWAY_TIMEOUT"),
                attr_str("app.user.id", user_id),
            ],
            "status": {"code": STATUS_ERROR, "message": "upstream checkoutservice deadline exceeded"},
        })
        col.add_span("checkoutservice", "go.opentelemetry.io/otelgrpc", "0.55.0", {
            "traceId": trace_id, "spanId": chk_span, "parentSpanId": fe_span, "name": "oteldemo.CheckoutService/PlaceOrder", "kind": SPAN_KIND_SERVER,
            "startTimeUnixNano": ns_str(t + 0.005), "endTimeUnixNano": ns_str(t + retry_total_dur + 0.05),
            "attributes": [
                attr_str("rpc.system", "grpc"),
                attr_str("rpc.service", "oteldemo.CheckoutService"),
                attr_str("rpc.method", "PlaceOrder"),
                attr_int("rpc.grpc.status_code", 4),  # DEADLINE_EXCEEDED
                attr_int("go.goroutines.active", 1800 + idx * 35),
            ],
            "status": {"code": STATUS_ERROR, "message": "rpc error: code = DeadlineExceeded desc = context deadline exceeded"},
        })
        col.add_span("cartservice", "OpenTelemetry.Instrumentation.AspNetCore", "1.9.0", {
            "traceId": trace_id, "spanId": cart_span, "parentSpanId": chk_span, "name": "oteldemo.CartService/SetCartCheckpoint", "kind": SPAN_KIND_SERVER,
            "startTimeUnixNano": ns_str(t + 0.008), "endTimeUnixNano": ns_str(t + 0.045),
            "attributes": [attr_str("rpc.system", "grpc"), attr_int("rpc.grpc.status_code", 8 if redis_oom else 0)],
            "status": {"code": STATUS_ERROR, "message": "Redis OOM / eviction storm"} if redis_oom else {"code": STATUS_OK},
        })
        col.add_span("redis-cart", "OpenTelemetry.Instrumentation.StackExchangeRedis", "1.9.0", {
            "traceId": trace_id, "spanId": redis_span, "parentSpanId": cart_span, "name": "HSET", "kind": SPAN_KIND_CLIENT,
            "startTimeUnixNano": ns_str(t + 0.010), "endTimeUnixNano": ns_str(t + 0.042),
            "attributes": [
                attr_str("db.system", "redis"),
                attr_str("db.statement", f"HSET cart:checkpoint:{user_id} payload <48KB>"),
                attr_int("redis.evicted_keys_delta", rng.randint(180, 420) if redis_oom else rng.randint(10, 45)),
                attr_str("redis.maxmemory_policy", "volatile-lru"),
            ],
            "events": ([{
                "timeUnixNano": ns_str(t + 0.041),
                "name": "exception",
                "attributes": [
                    attr_str("exception.type", "StackExchange.Redis.RedisServerException"),
                    attr_str("exception.message", "OOM command not allowed when used memory > 'maxmemory' (2147483648 bytes); volatile-lru exhausted non-TTL checkout checkpoint keys"),
                ],
            }] if redis_oom else []),
            "status": {"code": STATUS_ERROR, "message": "OOM command not allowed when used memory > 'maxmemory'"} if redis_oom else {"code": STATUS_OK},
        })
        col.add_span("paymentservice", "@opentelemetry/instrumentation-grpc", "0.54.0", {
            "traceId": trace_id, "spanId": pay_span, "parentSpanId": chk_span, "name": "oteldemo.PaymentService/Charge", "kind": SPAN_KIND_SERVER,
            "startTimeUnixNano": ns_str(t + 0.046), "endTimeUnixNano": ns_str(t + retry_total_dur + 0.04),
            "attributes": [
                attr_str("rpc.system", "grpc"),
                attr_str("rpc.service", "oteldemo.PaymentService"),
                attr_int("rpc.grpc.status_code", 4),
                attr_int("grpc.retry.attempts", 5),
                attr_str("grpc.retry.policy", "maxAttempts=5,initialBackoff=50ms,jitter=false"),
            ],
            "status": {"code": STATUS_ERROR, "message": "DEADLINE_EXCEEDED after 5 aggressive retries to frauddetectionservice"},
        })
        span_count += 5

        # Emit all 5 retry spans to frauddetectionservice!
        for attempt in range(1, 6):
            f_span = hex_id(rng, 8)
            a_start = t + 0.050 + (attempt - 1) * 2.05
            a_end = a_start + 2.00
            col.add_span("frauddetectionservice", "io.opentelemetry.kafka-clients", "2.8.0", {
                "traceId": trace_id, "spanId": f_span, "parentSpanId": pay_span,
                "name": "oteldemo.FraudDetectionService/ScoreOrder",
                "kind": SPAN_KIND_SERVER,
                "startTimeUnixNano": ns_str(a_start),
                "endTimeUnixNano": ns_str(a_end),
                "attributes": [
                    attr_str("rpc.system", "grpc"),
                    attr_int("rpc.grpc.status_code", 4),  # DEADLINE_EXCEEDED
                    attr_int("grpc.retry.attempt", attempt),
                    attr_str("error.type", "DEADLINE_EXCEEDED"),
                    attr_str("fraud.rule_bundle.version", "rules-2026.12.29-hotfix-v9"),
                    attr_double("jvm.gc.stw_pause_ms", round(rng.uniform(3850.0, 4920.0), 1)),
                    attr_int("kafka.consumer_group.lag", 12000 + idx * 460),
                ],
                "events": [{
                    "timeUnixNano": ns_str(a_end),
                    "name": "exception",
                    "attributes": [
                        attr_str("exception.type", "io.grpc.StatusRuntimeException"),
                        attr_str("exception.message", f"DEADLINE_EXCEEDED: Fraud ML rule-engine blocked during G1 GC Full Evacuation Pause (4.3s) & Kafka consumer group fraud-scoring-cg CommitFailedException rebalance (attempt {attempt}/5)"),
                    ],
                }],
                "status": {"code": STATUS_ERROR, "message": "DEADLINE_EXCEEDED (GC STW + Kafka rebalance)"},
            })
            span_count += 1

        col.add_log("frauddetectionservice", "fraud.engine", "1.12.0", {
            "timeUnixNano": ns_str(t + 4.2),
            "observedTimeUnixNano": ns_str(t + 4.201),
            "severityNumber": SEV_ERROR,
            "severityText": "ERROR",
            "traceId": trace_id,
            "spanId": pay_span,
            "body": {"stringValue": f"org.apache.kafka.clients.consumer.CommitFailedException: Offset commit cannot be completed since group fraud-scoring-cg rebalanced (max.poll.interval.ms=30000 exceeded after hot-reload of rules-2026.12.29-hotfix-v9 triggered 4380ms G1 GC STW pause); lag={12000 + idx * 460}"},
            "attributes": [attr_str("messaging.system", "kafka"), attr_str("error.type", "CommitFailedException")],
        })
        if redis_oom:
            col.add_log("cartservice", "cart.redis", "1.12.0", {
                "timeUnixNano": ns_str(t + 0.042),
                "observedTimeUnixNano": ns_str(t + 0.043),
                "severityNumber": SEV_ERROR,
                "severityText": "ERROR",
                "traceId": trace_id,
                "spanId": redis_span,
                "body": {"stringValue": f"RedisServerException: OOM command not allowed when used memory > 'maxmemory' on redis-cart-0; evicted_keys spike={14000 + idx*85}/min caused by checkoutservice retry-inflight non-TTL checkpoints"},
                "attributes": [attr_str("db.system", "redis"), attr_str("error.type", "REDIS_OOM_EVICTION_STORM")],
            })
            log_count += 1
        log_count += 1

    # 3) Prometheus/OTLP metrics spikes (`http_server_duration_ms`, `db_pool_wait_ms`, `redis_evicted_keys`, `kafka_consumer_group_lag`)
    http_dp, db_wait_dp, redis_ev_dp, kafka_lag_dp = [], [], [], []
    for step in range(48):
        ts = base_ts + step * 15.0
        in_inc = incident_start <= ts <= incident_end
        progress = max(0.0, min(1.0, (ts - incident_start) / max(1.0, incident_end - incident_start))) if in_inc else 0.0
        if in_inc:
            http_ms = 2400.0 + progress * 8200.0 + rng.uniform(-250, 250)
            db_wait = 180.0 + progress * 1450.0 + rng.uniform(-30, 30)
            evicted = int(1200 + progress * 17250 + rng.randint(-150, 150))
            lag = int(4500 + progress * 44420)
        else:
            http_ms = rng.uniform(32.0, 88.0)
            db_wait = rng.uniform(0.4, 2.5)
            evicted = 0
            lag = rng.randint(2, 18)

        http_dp.append({"timeUnixNano": ns_str(ts), "asDouble": round(http_ms, 2), "attributes": [attr_str("http.route", "/api/checkout")]})
        db_wait_dp.append({"timeUnixNano": ns_str(ts), "asDouble": round(db_wait, 2), "attributes": [attr_str("db.system", "redis"), attr_str("service.name", "cartservice")]})
        redis_ev_dp.append({"timeUnixNano": ns_str(ts), "asInt": str(evicted), "attributes": [attr_str("redis.instance", "redis-cart-0")]})
        kafka_lag_dp.append({"timeUnixNano": ns_str(ts), "asInt": str(lag), "attributes": [attr_str("kafka.consumer_group", "fraud-scoring-cg"), attr_str("kafka.topic", "orders.created")]})

    col.add_metric("frontend", "@opentelemetry/instrumentation-http", "0.54.0", {
        "name": "http_server_duration_ms", "description": "Frontend checkout HTTP server duration p99", "unit": "ms", "gauge": {"dataPoints": http_dp},
    })
    col.add_metric("cartservice", "OpenTelemetry.Instrumentation.StackExchangeRedis", "1.9.0", {
        "name": "db_pool_wait_ms", "description": "CartService Redis/DB connection pool wait latency", "unit": "ms", "gauge": {"dataPoints": db_wait_dp},
    })
    col.add_metric("redis-cart", "otel.redis.exporter", "7.2.5", {
        "name": "redis_evicted_keys", "description": "Redis keys evicted per minute due to maxmemory pressure", "unit": "{key}/min", "gauge": {"dataPoints": redis_ev_dp},
    })
    col.add_metric("frauddetectionservice", "io.opentelemetry.kafka-clients", "2.8.0", {
        "name": "kafka_consumer_group_lag", "description": "Kafka consumer lag on orders.created", "unit": "{message}", "gauge": {"dataPoints": kafka_lag_dp},
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    traces_req = col.build_traces_request()
    logs_req = col.build_logs_request()
    metrics_req = col.build_metrics_request()

    ground_truth = {
        "scenario_id": "scenario_b_otel_checkout_backpressure",
        "title": "Microservices OTel Demo Checkout & Redis/Kafka Backpressure Storm",
        "timeline_utc": {
            "window_start_unix": base_ts,
            "incident_start_unix": incident_start,
            "incident_end_unix": incident_end,
            "window_end_unix": base_ts + 720.0,
        },
        "counts": {
            "total_spans": span_count,
            "total_logs": log_count,
            "healthy_traces": healthy_traces,
            "incident_traces": incident_traces,
            "metric_series": 4,
        },
        "root_cause_chain": [
            {
                "step": 1,
                "service": "frauddetectionservice",
                "fault": "Hot-reloaded rule bundle `rules-2026.12.29-hotfix-v9` triggers 4.3s G1 GC stop-the-world pauses, causing Kafka consumer group `fraud-scoring-cg` CommitFailedException rebalance storm and lag spike to 48,920 messages",
            },
            {
                "step": 2,
                "service": "paymentservice",
                "fault": "Aggressive jitter-free gRPC retry policy (`maxAttempts=5, initialBackoff=50ms`) amplifies frauddetectionservice timeouts into a 5x gRPC `DEADLINE_EXCEEDED` (code 4) retry storm",
            },
            {
                "step": 3,
                "service": "checkoutservice -> cartservice -> redis-cart",
                "fault": "Stalled checkout goroutines accumulate non-TTL 48KB checkpoint keys on `redis-cart-0` (2GiB maxmemory, volatile-lru), sparking a Redis eviction storm (`redis_evicted_keys` -> 18,450/min) and `OOM command not allowed` errors",
            },
            {
                "step": 4,
                "service": "frontend",
                "fault": "POST /api/checkout returns 504 Gateway Timeout (`http_server_duration_ms` > 10,000ms) while `productcatalogservice` remains 100% healthy",
            },
        ],
        "red_herrings": [
            "CurrencyService stale ETag warning (cached ECB table working normally)",
            "productcatalogservice remains 100% healthy with <20ms p99 latency",
        ],
        "sample_incident_trace_ids": incident_trace_ids[:10],
    }

    _write_bundle(out_dir, traces_req, logs_req, metrics_req, ground_truth)
    return ground_truth


# ---------------------------------------------------------------------------
# Scenario C: Real LogHub Massive Cluster Outage (OpenStack + HDFS_v1) -> OTLP
# ---------------------------------------------------------------------------

_BLK_RE = re.compile(r"(blk_-?\d+)")
_INST_RE = re.compile(r"\[instance:\s*([0-9a-fA-F-]+)\]")
_LEVEL_MAP = {
    "FATAL": (SEV_FATAL, "FATAL"),
    "ERROR": (SEV_ERROR, "ERROR"),
    "WARN": (SEV_WARN, "WARN"),
    "WARNING": (SEV_WARN, "WARN"),
    "INFO": (SEV_INFO, "INFO"),
    "DEBUG": (SEV_DEBUG, "DEBUG"),
}


def _detect_level(line: str) -> Tuple[int, str]:
    upper = line[:160].upper()
    for tok, pair in _LEVEL_MAP.items():
        if f" {tok} " in upper or f" {tok}:" in upper or f"[{tok}]" in upper:
            return pair
    return (SEV_INFO, "INFO")


def wrap_loghub_scenario_c(
    openstack_dir: Path,
    hdfs_dir: Path,
    out_dir: Path,
    max_lines_per_source: int = 12000,
) -> Dict[str, Any]:
    """
    Packages REAL LogHub production logs (OpenStack Nova/Compute/Network + HDFS_v1)
    with their official LogHub anomaly ground-truth labels into:
      1. Strictly valid OTLP/HTTP JSON (`logs.json`, `traces.json`, `metrics.json`)
      2. Raw interleaved production slice (`combined_cluster_outage.log`)
      3. Ground-truth anomaly manifest (`ground_truth.json`)
    """
    col = TelemetryCollector()
    col.register_service("openstack-nova-cloud", make_resource("openstack-nova-cloud", "mitaka", "cloud-iaas", "cp-1.slowvm1.tcloud-pg0.utah.cloudlab.us", "nova-api-01", "python", cluster="loghub-openstack"))
    col.register_service("hdfs-storage-cluster", make_resource("hdfs-storage-cluster", "2.7.3", "distributed-storage", "hdfs-namenode-01.ec2.internal", "hdfs-datanode-cluster", "java", cluster="loghub-hdfs-v1"))

    # 1) Load OpenStack official anomaly instance IDs
    os_anomaly_ids: set[str] = set()
    os_label_file = None
    for cand in list(openstack_dir.rglob("*abnormal*label*")) + list(openstack_dir.rglob("*anomaly*label*")):
        if cand.is_file():
            os_label_file = cand
            break
    if os_label_file:
        for raw in os_label_file.read_text(errors="replace").splitlines():
            m = re.search(r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})", raw)
            if m:
                os_anomaly_ids.add(m.group(1))

    # Collect OpenStack normal + abnormal log files
    os_normal_files = sorted(openstack_dir.rglob("*normal*.log"))
    os_abnormal_files = sorted(openstack_dir.rglob("*abnormal*.log"))
    # Exclude abnormal from normal list if substring matched
    os_normal_files = [p for p in os_normal_files if "abnormal" not in p.name.lower()]

    os_lines: List[Tuple[str, bool, Optional[str]]] = []
    # Take mostly normal production lines + embed real abnormal lines!
    normal_quota = int(max_lines_per_source * 0.85)
    abnormal_quota = max_lines_per_source - normal_quota

    for p in os_normal_files:
        with p.open("r", errors="replace") as fh:
            for line in fh:
                if len(os_lines) >= normal_quota:
                    break
                s = line.rstrip("\r\n")
                if s:
                    m = _INST_RE.search(s)
                    inst = m.group(1) if m else None
                    os_lines.append((s, inst in os_anomaly_ids if inst else False, inst))
        if len(os_lines) >= normal_quota:
            break

    # Include ALL genuine labeled anomalous OpenStack VM instance lines from openstack_abnormal.log
    # plus surrounding abnormal context up to abnormal_quota
    abn_labeled_lines: List[Tuple[str, bool, Optional[str]]] = []
    abn_context_lines: List[Tuple[str, bool, Optional[str]]] = []
    os_observed_anomalies: set[str] = set()
    for p in os_abnormal_files:
        with p.open("r", errors="replace") as fh:
            for line in fh:
                s = line.rstrip("\r\n")
                if not s:
                    continue
                m = _INST_RE.search(s)
                inst = m.group(1) if m else None
                matched_id = inst if (inst and inst in os_anomaly_ids) else None
                if not matched_id:
                    for aid in os_anomaly_ids:
                        if aid in s:
                            matched_id = aid
                            break
                if matched_id:
                    os_observed_anomalies.add(matched_id)
                    abn_labeled_lines.append((s, True, matched_id))
                elif len(abn_context_lines) < abnormal_quota:
                    abn_context_lines.append((s, False, inst))

    os_lines.extend(abn_labeled_lines)
    rem_abn = max(0, abnormal_quota - len(abn_labeled_lines))
    os_lines.extend(abn_context_lines[:rem_abn])

    # 2) Load HDFS_v1 official anomaly_label.csv
    hdfs_anomaly_blocks: set[str] = set()
    hdfs_label_csv = None
    for cand in hdfs_dir.rglob("*anomaly_label*.csv"):
        if cand.is_file():
            hdfs_label_csv = cand
            break
    if hdfs_label_csv:
        with hdfs_label_csv.open("r", errors="replace") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                blk = (row.get("BlockId") or row.get("block_id") or "").strip()
                lbl = (row.get("Label") or row.get("label") or "").strip().lower()
                if blk and lbl in ("anomaly", "abnormal", "1", "true"):
                    hdfs_anomaly_blocks.add(blk)

    hdfs_log_file = None
    for cand in sorted(hdfs_dir.rglob("*.log"), key=lambda p: p.stat().st_size, reverse=True):
        if cand.is_file():
            hdfs_log_file = cand
            break

    hdfs_lines: List[Tuple[str, bool, Optional[str]]] = []
    hdfs_observed_anomalies: set[str] = set()
    if hdfs_log_file:
        norm_target = int(max_lines_per_source * 0.88)
        abn_target = max_lines_per_source - norm_target
        n_norm, n_abn = 0, 0
        with hdfs_log_file.open("r", errors="replace") as fh:
            for line in fh:
                if n_norm >= norm_target and n_abn >= abn_target:
                    break
                s = line.rstrip("\r\n")
                if not s:
                    continue
                m = _BLK_RE.search(s)
                blk = m.group(1) if m else None
                is_abn = bool(blk and blk in hdfs_anomaly_blocks)
                if is_abn and n_abn < abn_target:
                    hdfs_lines.append((s, True, blk))
                    hdfs_observed_anomalies.add(blk)
                    n_abn += 1
                elif not is_abn and n_norm < norm_target:
                    hdfs_lines.append((s, False, blk))
                    n_norm += 1

    # Interleave & wrap as strict OTLP ExportLogsServiceRequest + summary metrics
    base_ts = 1735507200.0
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_combined_path = out_dir / "combined_loghub_outage.log"
    os_err_count = 0
    hdfs_err_count = 0

    with raw_combined_path.open("w", encoding="utf-8") as raw_out:
        total = max(len(os_lines), len(hdfs_lines))
        seq = 0
        for i in range(total):
            if i < len(os_lines):
                line, is_abn, inst = os_lines[i]
                raw_out.write(f"[OPENSTACK] {line}\n")
                sev_n, sev_t = _detect_level(line)
                if sev_n >= SEV_ERROR:
                    os_err_count += 1
                t_ns = ns_str(base_ts + seq * 0.015)
                attrs = [
                    attr_str("loghub.dataset", "OpenStack"),
                    attr_bool("loghub.ground_truth_anomaly", is_abn),
                ]
                if inst:
                    attrs.append(attr_str("openstack.instance.id", inst))
                col.add_log("openstack-nova-cloud", "loghub.openstack.nova", "1.0.0", {
                    "timeUnixNano": t_ns,
                    "observedTimeUnixNano": t_ns,
                    "severityNumber": sev_n,
                    "severityText": sev_t,
                    "body": {"stringValue": line},
                    "attributes": attrs,
                })
                seq += 1

            if i < len(hdfs_lines):
                line, is_abn, blk = hdfs_lines[i]
                raw_out.write(f"[HDFS_V1] {line}\n")
                sev_n, sev_t = _detect_level(line)
                if sev_n >= SEV_ERROR:
                    hdfs_err_count += 1
                t_ns = ns_str(base_ts + seq * 0.015)
                attrs = [
                    attr_str("loghub.dataset", "HDFS_v1"),
                    attr_bool("loghub.ground_truth_anomaly", is_abn),
                ]
                if blk:
                    attrs.append(attr_str("hdfs.block.id", blk))
                col.add_log("hdfs-storage-cluster", "loghub.hdfs.datanode", "1.0.0", {
                    "timeUnixNano": t_ns,
                    "observedTimeUnixNano": t_ns,
                    "severityNumber": sev_n,
                    "severityText": sev_t,
                    "body": {"stringValue": line},
                    "attributes": attrs,
                })
                seq += 1

    # Add corresponding OTLP cluster health metrics derived from actual anomaly counts
    col.add_metric("openstack-nova-cloud", "loghub.openstack.metrics", "1.0.0", {
        "name": "openstack_anomalous_vm_instances",
        "description": "Count of LogHub labeled anomalous OpenStack VM instances observed in slice",
        "unit": "{instance}",
        "gauge": {"dataPoints": [{"timeUnixNano": ns_str(base_ts + 300), "asInt": str(len(os_observed_anomalies))}]},
    })
    col.add_metric("hdfs-storage-cluster", "loghub.hdfs.metrics", "1.0.0", {
        "name": "hdfs_anomalous_blocks_total",
        "description": "Count of LogHub labeled anomalous HDFS_v1 blocks observed in slice",
        "unit": "{block}",
        "gauge": {"dataPoints": [{"timeUnixNano": ns_str(base_ts + 300), "asInt": str(len(hdfs_observed_anomalies))}]},
    })

    # Minimal valid traces.json linking anomalous OpenStack instances / HDFS blocks for OTLP trace ingest
    rng = random.Random(2026)
    for inst in sorted(os_observed_anomalies)[:15]:
        col.add_span("openstack-nova-cloud", "loghub.openstack.nova", "1.0.0", {
            "traceId": hex_id(rng, 16),
            "spanId": hex_id(rng, 8),
            "name": "nova.compute.instance_lifecycle",
            "kind": SPAN_KIND_INTERNAL,
            "startTimeUnixNano": ns_str(base_ts + 120),
            "endTimeUnixNano": ns_str(base_ts + 125),
            "attributes": [attr_str("openstack.instance.id", inst), attr_str("loghub.dataset", "OpenStack")],
            "status": {"code": STATUS_ERROR, "message": "LogHub ground-truth abnormal OpenStack VM trace"},
        })
    for blk in sorted(hdfs_observed_anomalies)[:25]:
        col.add_span("hdfs-storage-cluster", "loghub.hdfs.datanode", "1.0.0", {
            "traceId": hex_id(rng, 16),
            "spanId": hex_id(rng, 8),
            "name": "hdfs.datanode.block_replication",
            "kind": SPAN_KIND_INTERNAL,
            "startTimeUnixNano": ns_str(base_ts + 140),
            "endTimeUnixNano": ns_str(base_ts + 143),
            "attributes": [attr_str("hdfs.block.id", blk), attr_str("loghub.dataset", "HDFS_v1")],
            "status": {"code": STATUS_ERROR, "message": "LogHub ground-truth anomalous HDFS block (DataNode IO/transfer/corruption failure)"},
        })

    ground_truth = {
        "scenario_id": "scenario_c_loghub_cluster_outage",
        "title": "Real LogHub Massive Cluster Outage (OpenStack + HDFS_v1)",
        "sources": {
            "openstack_dir": str(openstack_dir),
            "openstack_label_file": str(os_label_file) if os_label_file else None,
            "hdfs_dir": str(hdfs_dir),
            "hdfs_log_file": str(hdfs_log_file) if hdfs_log_file else None,
            "hdfs_label_csv": str(hdfs_label_csv) if hdfs_label_csv else None,
        },
        "counts": {
            "openstack_lines": len(os_lines),
            "openstack_anomalous_lines": sum(1 for _, a, _ in os_lines if a),
            "openstack_unique_anomalous_instances": len(os_observed_anomalies),
            "hdfs_lines": len(hdfs_lines),
            "hdfs_anomalous_lines": sum(1 for _, a, _ in hdfs_lines if a),
            "hdfs_unique_anomalous_blocks": len(hdfs_observed_anomalies),
            "total_log_records": len(os_lines) + len(hdfs_lines),
            "openstack_error_level_lines": os_err_count,
            "hdfs_error_level_lines": hdfs_err_count,
        },
        "ground_truth_anomalies": {
            "openstack_abnormal_instance_ids": sorted(os_observed_anomalies)[:20],
            "hdfs_anomalous_block_ids_sample": sorted(hdfs_observed_anomalies)[:25],
            "total_labeled_hdfs_anomalies_in_csv": len(hdfs_anomaly_blocks),
            "total_labeled_openstack_anomalies_in_file": len(os_anomaly_ids),
        },
    }

    _write_bundle(out_dir, col.build_traces_request(), col.build_logs_request(), col.build_metrics_request(), ground_truth)
    return ground_truth


def _write_bundle(
    out_dir: Path,
    traces_req: Dict[str, Any],
    logs_req: Dict[str, Any],
    metrics_req: Dict[str, Any],
    ground_truth: Dict[str, Any],
) -> None:
    for fname, obj in [
        ("traces.json", traces_req),
        ("logs.json", logs_req),
        ("metrics.json", metrics_req),
        ("ground_truth.json", ground_truth),
    ]:
        p = out_dir / fname
        with p.open("w", encoding="utf-8") as fh:
            json.dump(obj, fh, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Strict OTLP/HTTP JSON Schema Validator
# ---------------------------------------------------------------------------

_HEX32 = re.compile(r"^[0-9a-fA-F]{32}$")
_HEX16 = re.compile(r"^[0-9a-fA-F]{16}$")
_UINT64_STR = re.compile(r"^\d+$")


def _validate_any_value(v: Any, ctx: str) -> None:
    if not isinstance(v, dict) or len(v) != 1:
        raise ValueError(f"{ctx}: AnyValue must be a single-key dict, got {v!r}")
    k, val = next(iter(v.items()))
    if k == "stringValue" and not isinstance(val, str):
        raise ValueError(f"{ctx}: stringValue must be str")
    elif k == "boolValue" and not isinstance(val, bool):
        raise ValueError(f"{ctx}: boolValue must be bool")
    elif k == "intValue" and not (isinstance(val, str) and re.match(r"^-?\d+$", val)):
        raise ValueError(f"{ctx}: intValue must be int64 decimal string, got {val!r}")
    elif k == "doubleValue" and not isinstance(val, (int, float)):
        raise ValueError(f"{ctx}: doubleValue must be number")
    elif k not in ("stringValue", "boolValue", "intValue", "doubleValue", "arrayValue", "kvlistValue", "bytesValue"):
        raise ValueError(f"{ctx}: unknown AnyValue key {k!r}")


def _validate_attrs(attrs: Any, ctx: str) -> None:
    if not isinstance(attrs, list):
        raise ValueError(f"{ctx}: attributes must be list")
    for idx, a in enumerate(attrs):
        if not isinstance(a, dict) or "key" not in a or "value" not in a:
            raise ValueError(f"{ctx}[{idx}]: invalid KeyValue")
        _validate_any_value(a["value"], f"{ctx}[{idx}]({a['key']})")


def validate_otlp_bundle(bundle_dir: Path) -> Dict[str, Any]:
    stats: Dict[str, Any] = {"bundle": str(bundle_dir), "valid": True, "signals": {}}

    # 1. Validate traces.json
    tp = bundle_dir / "traces.json"
    if tp.exists():
        data = json.loads(tp.read_text(encoding="utf-8"))
        if "resourceSpans" not in data or not isinstance(data["resourceSpans"], list):
            raise ValueError("traces.json: missing top-level resourceSpans list")
        n_spans = 0
        for ri, rs in enumerate(data["resourceSpans"]):
            _validate_attrs(rs["resource"]["attributes"], f"resourceSpans[{ri}].resource")
            for si, ss in enumerate(rs["scopeSpans"]):
                for pi, sp in enumerate(ss["spans"]):
                    if not _HEX32.match(sp["traceId"]):
                        raise ValueError(f"Invalid traceId {sp['traceId']}")
                    if not _HEX16.match(sp["spanId"]):
                        raise ValueError(f"Invalid spanId {sp['spanId']}")
                    if "parentSpanId" in sp and sp["parentSpanId"] and not _HEX16.match(sp["parentSpanId"]):
                        raise ValueError(f"Invalid parentSpanId {sp['parentSpanId']}")
                    if not _UINT64_STR.match(sp["startTimeUnixNano"]) or not _UINT64_STR.match(sp["endTimeUnixNano"]):
                        raise ValueError("Span timestamps must be uint64 decimal strings")
                    if "attributes" in sp:
                        _validate_attrs(sp["attributes"], f"span[{pi}].attributes")
                    n_spans += 1
        stats["signals"]["traces"] = {"file_mb": round(tp.stat().st_size / (1024 * 1024), 2), "spans": n_spans, "resource_groups": len(data["resourceSpans"])}

    # 2. Validate logs.json
    lp = bundle_dir / "logs.json"
    if lp.exists():
        data = json.loads(lp.read_text(encoding="utf-8"))
        if "resourceLogs" not in data or not isinstance(data["resourceLogs"], list):
            raise ValueError("logs.json: missing top-level resourceLogs list")
        n_logs = 0
        for ri, rl in enumerate(data["resourceLogs"]):
            _validate_attrs(rl["resource"]["attributes"], f"resourceLogs[{ri}].resource")
            for sl in rl["scopeLogs"]:
                for li, lr in enumerate(sl["logRecords"]):
                    if not _UINT64_STR.match(lr["timeUnixNano"]):
                        raise ValueError("Log timeUnixNano must be uint64 string")
                    if "body" in lr:
                        _validate_any_value(lr["body"], f"log[{li}].body")
                    if "attributes" in lr:
                        _validate_attrs(lr["attributes"], f"log[{li}].attributes")
                    n_logs += 1
        stats["signals"]["logs"] = {"file_mb": round(lp.stat().st_size / (1024 * 1024), 2), "log_records": n_logs, "resource_groups": len(data["resourceLogs"])}

    # 3. Validate metrics.json
    mp = bundle_dir / "metrics.json"
    if mp.exists():
        data = json.loads(mp.read_text(encoding="utf-8"))
        if "resourceMetrics" not in data or not isinstance(data["resourceMetrics"], list):
            raise ValueError("metrics.json: missing top-level resourceMetrics list")
        n_metrics = 0
        n_points = 0
        for ri, rm in enumerate(data["resourceMetrics"]):
            _validate_attrs(rm["resource"]["attributes"], f"resourceMetrics[{ri}].resource")
            for sm in rm["scopeMetrics"]:
                for m in sm["metrics"]:
                    n_metrics += 1
                    for kind_key in ("gauge", "sum", "histogram", "exponentialHistogram"):
                        if kind_key in m:
                            for dp in m[kind_key]["dataPoints"]:
                                if not _UINT64_STR.match(dp["timeUnixNano"]):
                                    raise ValueError("Metric dataPoint timeUnixNano must be uint64 string")
                                if "attributes" in dp:
                                    _validate_attrs(dp["attributes"], f"metric({m['name']}).dp")
                                n_points += 1
        stats["signals"]["metrics"] = {"file_mb": round(mp.stat().st_size / (1024 * 1024), 2), "metrics": n_metrics, "data_points": n_points}

    return stats


# ---------------------------------------------------------------------------
# OTLP/HTTP JSON Replayer
# ---------------------------------------------------------------------------

def _post_otlp(url: str, payload: Dict[str, Any], compress: bool = False, timeout: float = 30.0) -> Tuple[int, str]:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "orochi-otlp-replayer/1.0"}
    if compress:
        raw = gzip.compress(raw)
        headers["Content-Encoding"] = "gzip"
    req = urllib.request.Request(url, data=raw, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _chunk_resource_signal(
    payload: Dict[str, Any],
    top_key: str,
    scope_key: str,
    item_key: str,
    batch_size: int,
) -> Iterable[Dict[str, Any]]:
    for res_group in payload.get(top_key, []):
        resource = res_group["resource"]
        schema_url = res_group.get("schemaUrl")
        for sc in res_group.get(scope_key, []):
            scope = sc.get("scope", {})
            items = sc.get(item_key, [])
            for i in range(0, len(items), batch_size):
                chunk = items[i : i + batch_size]
                entry: Dict[str, Any] = {
                    "resource": resource,
                    scope_key: [{"scope": scope, item_key: chunk}],
                }
                if schema_url:
                    entry["schemaUrl"] = schema_url
                yield {top_key: [entry]}


def replay_bundle(
    bundle_dir: Path,
    endpoint: str,
    batch_size: int = 250,
    delay_ms: int = 0,
    compress: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    endpoint = endpoint.rstrip("/")
    summary: Dict[str, Any] = {"bundle": str(bundle_dir), "endpoint": endpoint, "dry_run": dry_run, "batches_sent": {}}

    plan = [
        ("traces.json", "/v1/traces", "resourceSpans", "scopeSpans", "spans"),
        ("logs.json", "/v1/logs", "resourceLogs", "scopeLogs", "logRecords"),
        ("metrics.json", "/v1/metrics", "resourceMetrics", "scopeMetrics", "metrics"),
    ]

    for fname, path, top_key, scope_key, item_key in plan:
        fp = bundle_dir / fname
        if not fp.exists():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        sent = 0
        for batch in _chunk_resource_signal(data, top_key, scope_key, item_key, batch_size):
            if not dry_run:
                status, _ = _post_otlp(f"{endpoint}{path}", batch, compress=compress)
                if status not in (200, 202, 204):
                    raise RuntimeError(f"POST {endpoint}{path} failed with HTTP {status}")
            sent += 1
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
        summary["batches_sent"][path] = sent
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OROCHI OpenTelemetry OTLP/HTTP JSON Incident Generator, Validator & Replayer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate Scenario A and/or B OTLP/HTTP JSON bundles")
    p_gen.add_argument("--out", type=Path, required=True, help="Output root directory")
    p_gen.add_argument("--scenarios", nargs="+", choices=["A", "B"], default=["A", "B"])
    p_gen.add_argument("--scale", type=float, default=1.0, help="Scale factor for healthy traffic volume (e.g. 1.0 or 3.0)")
    p_gen.add_argument("--seed", type=int, default=42)

    p_wrap = sub.add_parser("wrap-loghub", help="Wrap real LogHub OpenStack + HDFS_v1 logs into Scenario C OTLP bundle")
    p_wrap.add_argument("--openstack-dir", type=Path, required=True)
    p_wrap.add_argument("--hdfs-dir", type=Path, required=True)
    p_wrap.add_argument("--out", type=Path, required=True)
    p_wrap.add_argument("--max-lines", type=int, default=12000, help="Max lines per source (OpenStack + HDFS_v1)")

    p_val = sub.add_parser("validate", help="Strictly validate an OTLP/HTTP JSON bundle directory")
    p_val.add_argument("--bundle", type=Path, required=True)

    p_rep = sub.add_parser("replay", help="Replay an OTLP/HTTP JSON bundle to an OTLP/HTTP collector endpoint")
    p_rep.add_argument("--bundle", type=Path, required=True)
    p_rep.add_argument("--endpoint", type=str, default="http://127.0.0.1:4318")
    p_rep.add_argument("--batch-size", type=int, default=250)
    p_rep.add_argument("--delay-ms", type=int, default=0)
    p_rep.add_argument("--gzip", action="store_true")
    p_rep.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "generate":
        results = {}
        if "A" in args.scenarios:
            d = args.out / "scenario_a_crm_sql_cascade"
            gt = generate_scenario_a(d, seed=args.seed, healthy_traces=int(4200 * args.scale))
            val = validate_otlp_bundle(d)
            results["A"] = {"ground_truth_counts": gt["counts"], "validation": val}
        if "B" in args.scenarios:
            d = args.out / "scenario_b_otel_checkout_backpressure"
            gt = generate_scenario_b(d, seed=args.seed + 1000, healthy_traces=int(3600 * args.scale))
            val = validate_otlp_bundle(d)
            results["B"] = {"ground_truth_counts": gt["counts"], "validation": val}
        print(json.dumps(results, indent=2))
        return 0

    if args.cmd == "wrap-loghub":
        gt = wrap_loghub_scenario_c(args.openstack_dir, args.hdfs_dir, args.out, max_lines_per_source=args.max_lines)
        val = validate_otlp_bundle(args.out)
        print(json.dumps({"ground_truth_counts": gt["counts"], "validation": val}, indent=2))
        return 0

    if args.cmd == "validate":
        res = validate_otlp_bundle(args.bundle)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "replay":
        res = replay_bundle(args.bundle, args.endpoint, batch_size=args.batch_size, delay_ms=args.delay_ms, compress=args.gzip, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
