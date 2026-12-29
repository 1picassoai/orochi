#pragma once
// triage_pipeline.hpp — 3-Stage Pacific Rim Dual-Brain Triage Engine (ORO-11)
// Connects TelemetryStore to OniDriftEngine (co-resident Left Reasoning + Right Synthesis hemispheres)
// with a deterministic C++ Citation Guard between Stage 1 (RCA) and Stage 3 (Executive Report).

#include "telemetry_store.hpp"

#ifndef OROCHI_TELEMETRY_NO_DRIFT_ENGINE
#include "../drift/drift_engine.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace orochi::telemetry {

enum class TriagePhase {
    Indexing,
    LeftReasoning,
    Verifying,
    RightSynthesis,
    Complete,
    Cancelled,
    Error
};

inline const char* triage_phase_name(TriagePhase p) {
    switch (p) {
        case TriagePhase::Indexing:       return "Indexing";
        case TriagePhase::LeftReasoning:  return "LeftReasoning";
        case TriagePhase::Verifying:      return "Verifying";
        case TriagePhase::RightSynthesis: return "RightSynthesis";
        case TriagePhase::Complete:       return "Complete";
        case TriagePhase::Cancelled:      return "Cancelled";
        case TriagePhase::Error:          return "Error";
    }
    return "Indexing";
}

struct TriageEvent {
    TriagePhase phase = TriagePhase::Indexing;
    std::string active_hemisphere; // "indexer", "left", "verifier", "right", ""
    std::string left_reasoning;
    std::string right_answer;
    double left_tps = 0.0;
    double right_tps = 0.0;
    std::string evidence_sha256;
    std::string audit_receipt_sha256;
    size_t citations_total = 0;
    size_t citations_verified = 0;
    std::string verified_citations_json;
    std::string evidence_preview;
    double wall_ms = 0.0;
    bool done = false;
    std::string error_message;
};

struct TriageRequest {
    std::string user_query;
    std::string source_filter;
    std::string trace_id_focus;
    bool mask_pii = true;
    size_t max_evidence_chars = 24000;
    int left_max_tokens = 2048;
    int right_max_tokens = 3072;
    float left_temp = 0.10f;
    float right_temp = 0.0f;
    std::atomic<bool>* cancel_req = nullptr;
    std::function<void(const TriageEvent&)> on_event;
};

struct TriageResponse {
    TriagePhase phase = TriagePhase::Indexing;
    std::string left_reasoning;
    std::string right_answer;
    double left_tps = 0.0;
    double right_tps = 0.0;
    std::string evidence_sha256;
    std::string audit_receipt_sha256;
    size_t citations_total = 0;
    size_t citations_verified = 0;
    std::vector<std::string> unverified_citations;
    std::string verified_citations_json;
    std::string evidence_preview;
    double wall_ms = 0.0;
    bool cancelled = false;
    std::string error_message;

    std::string to_json() const {
        std::string out = "{\"phase\":\"" + std::string(triage_phase_name(phase)) +
                          "\",\"left_reasoning\":\"" + json_escape_str(left_reasoning) +
                          "\",\"right_answer\":\"" + json_escape_str(right_answer) +
                          "\",\"left_tps\":" + fmt_double_json(left_tps, 2) +
                          ",\"right_tps\":" + fmt_double_json(right_tps, 2) +
                          ",\"evidence_sha256\":\"" + json_escape_str(evidence_sha256) +
                          "\",\"audit_receipt_sha256\":\"" + json_escape_str(audit_receipt_sha256) +
                          "\",\"citations_total\":" + std::to_string(citations_total) +
                          ",\"citations_verified\":" + std::to_string(citations_verified) +
                          ",\"verified_citations\":" + (verified_citations_json.empty() ? "{}" : verified_citations_json) +
                          ",\"evidence_preview\":\"" + json_escape_str(evidence_preview) +
                          "\",\"wall_ms\":" + fmt_double_json(wall_ms, 1) +
                          ",\"cancelled\":" + (cancelled ? "true" : "false") +
                          ",\"error\":\"" + json_escape_str(error_message) + "\"}";
        return out;
    }
};

struct TriageHemiRunResult {
    std::string text;
    double decode_tps = 0.0;
    bool cancelled = false;
};

using HemisphereRunner = std::function<TriageHemiRunResult(
    bool is_left,
    const std::vector<std::pair<std::string, std::string>>& msgs,
    bool enable_think,
    int max_tokens,
    float temperature,
    std::atomic<bool>* cancel_req,
    const std::function<void(const std::string& text_so_far, double cur_tps)>& on_delta)>;

namespace triage_detail {

inline std::string strip_reasoning_tags(const std::string& raw) {
    static const char* kEndTags[] = {"</think>", "<|eom|>", "<channel|>"};
    for (const char* tag : kEndTags) {
        size_t p = raw.rfind(tag);
        if (p != std::string::npos) {
            std::string tail = trim_ascii(raw.substr(p + std::strlen(tag)));
            if (!tail.empty()) return tail;
        }
    }
    return trim_ascii(raw);
}

inline std::string build_left_rca_prompt(
    const std::string& user_query,
    const EvidencePack& pack) {
    std::ostringstream oss;
    oss << "You are the Left Hemisphere (Principal SRE Root-Cause Analyst) inside an air-gapped Dual-Brain Triage Engine.\n"
        << "Analyze the Citation-Anchored Evidence Pack below to answer the incident question.\n\n"
        << "STRICT ENGINEERING & CITATION RULES:\n"
        << "1. Separate the PRIMARY ROOT CAUSE from downstream cascading symptoms.\n"
        << "2. Correlate OTLP trace waterfalls, Grafana alerts, log error clusters, and metric anomalies across services.\n"
        << "3. CITE ONLY EXACT `[source:line]` and `[trace:<id>]` anchors that literally appear in the Evidence Pack below.\n"
        << "4. NEVER invent, guess, or extrapolate line numbers, source names, or trace IDs.\n"
        << "5. If evidence for a hypothesis is missing from the pack, explicitly state what is missing.\n"
        << "6. Keep your RCA structured and tight (<= 450 words): Primary Root Cause, Cascade Mechanism, Correlated Evidence Citations, and Specific Fix Target.\n\n"
        << "INCIDENT QUESTION:\n"
        << user_query << "\n\n"
        << "CITATION-ANCHORED EVIDENCE PACK (SHA-256: " << pack.evidence_sha256 << "):\n"
        << pack.text << "\n";
    return oss.str();
}

inline std::string build_right_synthesis_prompt(
    const std::string& user_query,
    const std::string& left_rca,
    const CitationAudit& left_audit,
    const EvidencePack& pack) {
    std::ostringstream oss;
    oss << "You are the Right Hemisphere (Principal Incident Commander & Remediation Engineer).\n"
        << "Synthesize a crisp, executive-ready, citation-locked incident report from the Left Hemisphere RCA and Deterministic Citation Audit below.\n\n"
        << "STRICT CITATION LOCK RULES:\n"
        << "- ONLY include `[source:line]` and `[trace:<id>]` citations that are VERIFIED in the Citation Audit or literally present in the Evidence Pack.\n"
        << "- NEVER repeat any citation listed under UNVERIFIED / HALLUCINATED CITATIONS below — drop or replace them strictly with verified anchors.\n"
        << "- All remediations MUST be strictly READ-ONLY proposals (exact config/code diff, kubectl/SQL inspection query, or rollback command for human approval).\n"
        << "- Output EXACTLY these 4 markdown sections:\n"
        << "  ## Root Cause (Citation-Locked)\n"
        << "  ## Failure Cascade & Timeline\n"
        << "  ## Verified Evidence\n"
        << "  ## Recommended Remediation (Read-Only)\n\n"
        << "INCIDENT QUESTION:\n"
        << user_query << "\n\n"
        << "LEFT HEMISPHERE RCA:\n"
        << left_rca << "\n\n"
        << "DETERMINISTIC C++ CITATION AUDIT (" << left_audit.verified_citations << "/"
        << left_audit.total_citations << " verified):\n";

    if (!left_audit.unverified_list.empty()) {
        oss << "UNVERIFIED / HALLUCINATED CITATIONS (DO NOT REPEAT THESE!):\n";
        for (const auto& bad : left_audit.unverified_list) {
            oss << "  - REJECTED: " << bad << "\n";
        }
    } else {
        oss << "All citations in Left RCA passed deterministic verification.\n";
    }

    if (!left_audit.resolved_snippets.empty()) {
        oss << "\nVERIFIED VERBATIM EVIDENCE SNIPPETS:\n";
        size_t shown = 0;
        for (const auto& r : left_audit.resolved_snippets) {
            if (!r.verified) continue;
            oss << "  - " << r.raw_tag << " -> " << r.snippet << "\n";
            if (++shown >= 20) break;
        }
    }

    // Include compact corpus summary & key evidence tail if Left missed citations
    const size_t ref_cap = std::min<size_t>(pack.text.size(), 6000);
    oss << "\nEVIDENCE PACK REFERENCE EXCERPT (SHA-256: " << pack.evidence_sha256 << "):\n"
        << pack.text.substr(0, ref_cap) << "\n";
    return oss.str();
}

} // namespace triage_detail

// Generic 3-Stage Pacific Rim Triage Orchestrator (testable with mock runner or real OniDriftEngine)
inline TriageResponse execute_triage_with_runner(
    const TelemetryStore& store,
    const HemisphereRunner& runner,
    const TriageRequest& req) {
    TriageResponse resp{};
    const auto t0 = std::chrono::steady_clock::now();

    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    auto is_cancelled = [&]() -> bool {
        return req.cancel_req && req.cancel_req->load(std::memory_order_relaxed);
    };

    TriageEvent ev{};
    auto emit = [&](TriagePhase ph, const std::string& hemi, bool done) {
        ev.phase = ph;
        ev.active_hemisphere = hemi;
        ev.wall_ms = elapsed_ms();
        ev.done = done;
        resp.phase = ph;
        resp.wall_ms = ev.wall_ms;
        if (req.on_event) req.on_event(ev);
    };

    if (!runner) {
        resp.error_message = "Triage hemisphere runner not configured";
        ev.error_message = resp.error_message;
        emit(TriagePhase::Error, "", true);
        return resp;
    }

    // ------------------------------------------------------------------------
    // Stage 0: Indexing — Build Citation-Anchored Evidence Pack + SHA-256
    // ------------------------------------------------------------------------
    emit(TriagePhase::Indexing, "indexer", false);
    const std::string query = req.user_query.empty()
        ? "Identify the primary root cause of errors and anomalies in this telemetry corpus."
        : req.user_query;

    EvidencePack pack = store.build_evidence_pack(
        query,
        req.max_evidence_chars > 0 ? req.max_evidence_chars : 24000,
        req.mask_pii,
        req.source_filter,
        req.trace_id_focus);

    resp.evidence_sha256 = pack.evidence_sha256;
    resp.evidence_preview = (pack.text.size() > 2400)
        ? (pack.text.substr(0, 2400) + "\n... [preview truncated]")
        : pack.text;
    ev.evidence_sha256 = resp.evidence_sha256;
    ev.evidence_preview = resp.evidence_preview;
    emit(TriagePhase::Indexing, "indexer", false);

    if (is_cancelled()) {
        resp.cancelled = true;
        emit(TriagePhase::Cancelled, "", true);
        return resp;
    }

    // ------------------------------------------------------------------------
    // Stage 1: LeftReasoning — Left Hemisphere Deep Root-Cause Analysis
    // ------------------------------------------------------------------------
    emit(TriagePhase::LeftReasoning, "left", false);
    const std::string left_prompt = triage_detail::build_left_rca_prompt(query, pack);
    TriageHemiRunResult left_res = runner(
        true,
        {{"user", left_prompt}},
        true,
        req.left_max_tokens > 0 ? req.left_max_tokens : 2048,
        req.left_temp,
        req.cancel_req,
        [&](const std::string& cur_text, double cur_tps) {
            ev.left_reasoning = cur_text;
            ev.left_tps = cur_tps;
            emit(TriagePhase::LeftReasoning, "left", false);
        });

    std::string left_rca = triage_detail::strip_reasoning_tags(left_res.text);
    if (left_rca.empty()) left_rca = trim_ascii(left_res.text);
    resp.left_reasoning = left_rca;
    resp.left_tps = left_res.decode_tps;
    ev.left_reasoning = left_rca;
    ev.left_tps = left_res.decode_tps;

    if (left_res.cancelled || is_cancelled()) {
        resp.cancelled = true;
        emit(TriagePhase::Cancelled, "", true);
        return resp;
    }

    // ------------------------------------------------------------------------
    // Stage 2: Verifying — Deterministic C++ Citation Guard
    // ------------------------------------------------------------------------
    emit(TriagePhase::Verifying, "verifier", false);
    CitationAudit left_audit = store.verify_citations(left_rca, req.mask_pii);
    ev.citations_total = left_audit.total_citations;
    ev.citations_verified = left_audit.verified_citations;
    ev.verified_citations_json = left_audit.to_json();
    emit(TriagePhase::Verifying, "verifier", false);

    if (is_cancelled()) {
        resp.cancelled = true;
        emit(TriagePhase::Cancelled, "", true);
        return resp;
    }

    // ------------------------------------------------------------------------
    // Stage 3: RightSynthesis — Right Hemisphere Executive Incident Report
    // ------------------------------------------------------------------------
    emit(TriagePhase::RightSynthesis, "right", false);
    const std::string right_prompt = triage_detail::build_right_synthesis_prompt(query, left_rca, left_audit, pack);
    TriageHemiRunResult right_res = runner(
        false,
        {{"user", right_prompt}},
        false,
        req.right_max_tokens > 0 ? req.right_max_tokens : 3072,
        req.right_temp,
        req.cancel_req,
        [&](const std::string& cur_text, double cur_tps) {
            ev.right_answer = cur_text;
            ev.right_tps = cur_tps;
            emit(TriagePhase::RightSynthesis, "right", false);
        });

    std::string right_answer = triage_detail::strip_reasoning_tags(right_res.text);
    if (right_answer.empty()) right_answer = trim_ascii(right_res.text);
    resp.right_answer = right_answer;
    resp.right_tps = right_res.decode_tps;
    ev.right_answer = right_answer;
    ev.right_tps = right_res.decode_tps;

    if (right_res.cancelled || is_cancelled()) {
        resp.cancelled = true;
        emit(TriagePhase::Cancelled, "", true);
        return resp;
    }

    // Final deterministic citation audit on the executive report + cryptographic Audit Receipt
    CitationAudit final_audit = store.verify_citations(right_answer, req.mask_pii);
    resp.citations_total = final_audit.total_citations;
    resp.citations_verified = final_audit.verified_citations;
    resp.unverified_citations = final_audit.unverified_list;
    resp.verified_citations_json = final_audit.to_json();

    resp.audit_receipt_sha256 = sha256_hex(
        resp.evidence_sha256 + "|" + query + "|" + resp.left_reasoning + "|" + resp.right_answer);

    ev.citations_total = resp.citations_total;
    ev.citations_verified = resp.citations_verified;
    ev.verified_citations_json = resp.verified_citations_json;
    ev.audit_receipt_sha256 = resp.audit_receipt_sha256;

    emit(TriagePhase::Complete, "", true);
    return resp;
}

#ifndef OROCHI_TELEMETRY_NO_DRIFT_ENGINE
// Direct OniDriftEngine entrypoint (co-resident Left + Right Dual-Brain runtime)
inline TriageResponse execute_triage(
    const TelemetryStore& store,
    orochi::drift::OniDriftEngine& engine,
    const TriageRequest& req) {
    if (!engine.loaded) {
        TriageResponse resp{};
        resp.phase = TriagePhase::Error;
        resp.error_message = "OniDriftEngine is not loaded";
        if (req.on_event) {
            TriageEvent ev{};
            ev.phase = TriagePhase::Error;
            ev.error_message = resp.error_message;
            ev.done = true;
            req.on_event(ev);
        }
        return resp;
    }

    HemisphereRunner runner = [&engine](
        bool is_left,
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_think,
        int max_tokens,
        float temperature,
        std::atomic<bool>* cancel_req,
        const std::function<void(const std::string&, double)>& on_delta) -> TriageHemiRunResult {
        orochi::drift::HemiGenStats st{};
        TriageHemiRunResult out{};
        out.text = engine.run_hemisphere(
            is_left, msgs, enable_think, max_tokens, temperature, cancel_req, on_delta, &st);
        out.decode_tps = st.decode_tps;
        out.cancelled = st.cancelled;
        return out;
    };

    return execute_triage_with_runner(store, runner, req);
}
#endif

} // namespace orochi::telemetry
