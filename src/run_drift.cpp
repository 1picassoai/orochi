// run_drift.cpp — CLI & HTTP Entrypoint for ONI DRIFT Dual-Hemisphere Engine
// Supports:
//   1. CLI one-shot (--prompt "..." or --prompt @file.txt) with live stderr progress + stdout verified output + JSON summary
//   2. Live Two-Hemisphere Console & OpenAI HTTP Server (--port 8080)

#include "cli_dispatch.hpp"
#include "drift/drift_engine.hpp"
#include "drift/drift_http.hpp"
#include "drift/drift_protocol.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace orochi {
namespace {

std::atomic<bool> g_drift_sigint{false};

void drift_sigint_handler(int) {
    g_drift_sigint.store(true);
}

bool load_prompt_arg(const std::string& raw, std::string& out) {
    if (!raw.empty() && raw[0] == '@') {
        std::string path = raw.substr(1);
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "[ONI DRIFT ERR] Failed to read prompt file: %s\n", path.c_str());
            return false;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        out = ss.str();
        return true;
    }
    out = raw;
    return true;
}

} // namespace

int run_drift(const CliOptions& opt) {
    if (opt.left_spec.empty() || opt.right_spec.empty()) {
        std::fprintf(stderr,
            "Usage:\n"
            "  %s drift --left <reasoning-model> --right <coding-model> "
            "[--split 0.5] [--left-gpu N] [--right-gpu N] "
            "[--left-vram-gb X] [--right-vram-gb Y] [--vram-reserve <GiB>] "
            "[--mode full|fast|left|right] [--rounds 3] "
            "[--ctx 16384] [--port 8080] [--prompt \"...\"|@file.txt]\n",
            opt.prog.c_str());
        return 1;
    }

    orochi::drift::DriftLoadConfig lcfg;
    lcfg.left_spec = opt.left_spec;
    lcfg.right_spec = opt.right_spec;
    lcfg.ctx = (opt.ctx > 0) ? opt.ctx : 16384;
    lcfg.threads = opt.threads;
    lcfg.split_ratio = opt.drift_split;
    lcfg.left_gpu = opt.left_gpu;
    lcfg.right_gpu = opt.right_gpu;
    lcfg.left_vram_gb = opt.left_vram_gb;
    lcfg.right_vram_gb = opt.right_vram_gb;
    lcfg.vram_reserve_gb = opt.vram_reserve_gb;
    lcfg.use_cache = opt.use_cache;

    orochi::drift::OniDriftEngine eng;
    if (!eng.load(lcfg)) {
        std::fprintf(stderr, "[ONI DRIFT ERR] Failed to load dual-hemisphere engine.\n");
        return 1;
    }

    const orochi::drift::DriftMode mode = orochi::drift::parse_drift_mode(opt.drift_mode);
    const int rounds = std::clamp(opt.drift_rounds, 0, 10);

    std::fprintf(stderr,
        "[ONI DRIFT] Loaded | LEFT=%s (%.2f GiB) | RIGHT=%s (%.2f GiB) | VRAM=%.2f/%.2f GiB | ctx=%d | mode=%s | rounds=%d\n",
        eng.left_label().c_str(), eng.left_vram_gib(),
        eng.right_label().c_str(), eng.right_vram_gib(),
        eng.total_vram_gib(), eng.hw_vram_gib(),
        eng.max_ctx(), opt.drift_mode.c_str(), rounds);
    std::fflush(stderr);

    // Mode 1: CLI one-shot execution (--prompt "..." or --prompt @file.txt)
    if (!opt.prompt.empty() && opt.port <= 0 && !opt.is_serve_cmd) {
        std::string prompt_text;
        if (!load_prompt_arg(opt.prompt, prompt_text)) {
            return 1;
        }
        if (prompt_text.empty()) {
            std::fprintf(stderr, "[ONI DRIFT ERR] Prompt is empty.\n");
            return 1;
        }

        g_drift_sigint.store(false);
        std::signal(SIGINT, drift_sigint_handler);

        orochi::drift::DriftRequest req;
        req.user_prompt = prompt_text;
        req.mode = mode;
        req.max_sync_rounds = rounds;
        if (opt.max_tok > 0 && opt.max_tok < 32768) {
            req.right_max_tokens = opt.max_tok;
        }
        if (opt.temp_set) {
            req.left_temp = opt.temp;
            req.right_temp = opt.temp;
        }
        req.enable_verify = true;
        req.cancel_req = &g_drift_sigint;

        auto t0 = std::chrono::steady_clock::now();
        auto last_log = t0;
        orochi::drift::DriftPhase last_phase = orochi::drift::DriftPhase::Idle;
        int last_round = -1;
        std::string last_hemi;
        std::string last_badge;

        req.on_event = [&](const orochi::drift::DriftEvent& ev) {
            auto now = std::chrono::steady_clock::now();
            double dt_log = std::chrono::duration<double>(now - last_log).count();
            bool changed = (ev.phase != last_phase) ||
                           (ev.round != last_round) ||
                           (ev.active_hemisphere != last_hemi) ||
                           (ev.verify_badge != last_badge);
            if (!changed && dt_log < 1.0 && !ev.done) return;

            last_phase = ev.phase;
            last_round = ev.round;
            last_hemi = ev.active_hemisphere;
            last_badge = ev.verify_badge;
            last_log = now;

            double elapsed_s = std::chrono::duration<double>(now - t0).count();
            std::fprintf(stderr,
                "[ONI DRIFT %5.1fs] phase=%-10s hemi=%-5s R%d/%d L=%.1f tok/s R=%.1f tok/s%s%s\n",
                elapsed_s,
                orochi::drift::drift_phase_name(ev.phase),
                ev.active_hemisphere.empty() ? "-" : ev.active_hemisphere.c_str(),
                ev.round, ev.max_rounds,
                ev.left_tps, ev.right_tps,
                ev.verify_badge.empty() ? "" : " | ",
                ev.verify_badge.c_str());
            std::fflush(stderr);
        };

        orochi::drift::DriftResponse resp = eng.execute_drift(req);

        // Emit verified output cleanly to stdout
        if (!resp.final_answer.empty()) {
            std::fwrite(resp.final_answer.data(), 1, resp.final_answer.size(), stdout);
            if (resp.final_answer.back() != '\n') std::fputc('\n', stdout);
            std::fflush(stdout);
        }

        // Emit exact JSON summary to stderr
        const double lv = (resp.left_vram_gib > 0.0) ? resp.left_vram_gib : eng.left_vram_gib();
        const double rv = (resp.right_vram_gib > 0.0) ? resp.right_vram_gib : eng.right_vram_gib();
        std::string summary;
        summary.reserve(512);
        summary += "{\"left_model\":\"";
        summary += json_escape(eng.left_label());
        summary += "\",\"right_model\":\"";
        summary += json_escape(eng.right_label());
        summary += "\",\"mode\":\"";
        summary += json_escape(opt.drift_mode);
        summary += "\",\"compiled_ok\":";
        summary += resp.compiled_ok ? "true" : "false";
        summary += ",\"tests_ok\":";
        summary += resp.tests_ok ? "true" : "false";
        summary += ",\"tests_passed\":";
        summary += std::to_string(resp.tests_passed);
        summary += ",\"tests_failed\":";
        summary += std::to_string(resp.tests_failed);
        summary += ",\"verify_badge\":\"";
        summary += json_escape(resp.verify_badge);
        summary += "\",\"verify_engine\":\"";
        summary += json_escape(resp.verify_engine);
        summary += "\",\"remaining_error\":\"";
        summary += json_escape(resp.remaining_error);
        summary += "\",\"left_vram_gib\":";
        summary += orochi::drift::detail::fmt_num(lv, 2);
        summary += ",\"right_vram_gib\":";
        summary += orochi::drift::detail::fmt_num(rv, 2);
        summary += ",\"total_vram_gib\":";
        summary += orochi::drift::detail::fmt_num(eng.total_vram_gib(), 2);
        summary += ",\"hw_vram_gib\":";
        summary += orochi::drift::detail::fmt_num(eng.hw_vram_gib(), 2);
        summary += ",\"left_avg_tps\":";
        summary += orochi::drift::detail::fmt_num(resp.left_avg_tps, 2);
        summary += ",\"right_avg_tps\":";
        summary += orochi::drift::detail::fmt_num(resp.right_avg_tps, 2);
        summary += ",\"total_wall_ms\":";
        summary += orochi::drift::detail::fmt_num(resp.total_wall_ms, 1);
        summary += ",\"sync_rounds_used\":";
        summary += std::to_string(resp.sync_rounds_used);
        summary += ",\"cancelled\":";
        summary += resp.cancelled ? "true" : "false";
        summary += ",\"trace\":";
        summary += orochi::drift::detail::trace_to_json(resp.trace);
        summary += "}";

        std::fprintf(stderr, "[ONI DRIFT SUMMARY] %s\n", summary.c_str());
        std::fflush(stderr);
        return resp.cancelled ? 130 : 0;
    }

    // Mode 2: Live Two-Hemisphere Console + OpenAI HTTP Server (--port 8080)
    orochi::drift::DriftHttpOptions hopt;
    hopt.host = opt.host;
    hopt.port = (opt.port > 0) ? opt.port : 8080;
    hopt.default_mode = mode;
    hopt.default_rounds = rounds;
    if (opt.max_tok > 0 && opt.max_tok < 32768) {
        hopt.right_max_tokens = opt.max_tok;
    }
    if (opt.temp_set) {
        hopt.left_temp = opt.temp;
        hopt.right_temp = opt.temp;
    }
    hopt.enable_verify = true;
    return orochi::drift::serve_drift_http(eng, hopt);
}

} // namespace orochi
