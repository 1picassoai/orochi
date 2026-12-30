// tiered_http.cpp — MOLOCH v0.1 · AI-on-SoC Unified HTTP + Web UI + Live Prefill HUD + OpenAI /v1/chat/completions Server
// Also owns the single definition of OROCHI_CHAT_UI_HTML so UI edits recompile in ~1s.
#include "tiered_http.hpp"
#include "http_common.hpp"
#include "chat_format.hpp"
#include "anthropic_api.hpp"
#include "orochi_studio_ui.hpp"
#include "../chat_ui.hpp"
#include "../ouro/ouro_ui_components.hpp"
#include "../moloch/actor_fabric.hpp"
#include "../moloch/compiler_actor.hpp"
#include "../moloch/session_coordinator.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orochi {

namespace {

std::string build_moloch_json(const orochi::moloch::CompileReport& rep,
                              const orochi::moloch::ActorFabric& fabric,
                              const std::string& teacher_review = "",
                              double student_tps = 0.0) {
    std::string out;
    out.reserve(640 + rep.diagnostics.size() + teacher_review.size());
    char numbuf[64];
    std::snprintf(numbuf, sizeof(numbuf), "%.1f", rep.elapsed_ms);

    out += "{\"has_code\":";
    out += rep.has_code ? "true" : "false";
    out += ",\"verified\":";
    out += rep.verified ? "true" : "false";
    out += ",\"repaired\":";
    out += rep.repaired ? "true" : "false";
    out += ",\"compiler\":\"";
    out += json_escape(rep.compiler);
    out += "\",\"compile_exit\":";
    out += std::to_string(rep.compile_exit);
    out += ",\"run_exit\":";
    out += std::to_string(rep.run_exit);
    out += ",\"elapsed_ms\":";
    out += numbuf;
    if (student_tps > 0.0) {
        char sbuf[32];
        std::snprintf(sbuf, sizeof(sbuf), "%.1f", student_tps);
        out += ",\"student_tps\":";
        out += sbuf;
    }
    out += ",\"files\":[";
    for (size_t i = 0; i < rep.files.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('"');
        out += json_escape(rep.files[i]);
        out.push_back('"');
    }
    out += "],\"diagnostics\":\"";
    out += json_escape(rep.diagnostics);
    if (!teacher_review.empty()) {
        out += "\",\"teacher_review\":\"";
        out += json_escape(teacher_review);
    }
    out += "\",\"actors\":";
    out += fabric.trace_json();
    out.push_back('}');
    return out;
}

std::string extract_last_user_prompt(const std::vector<std::pair<std::string, std::string>>& msgs) {
    for (auto it = msgs.rbegin(); it != msgs.rend(); ++it) {
        if (it->first == "user" && !it->second.empty()) return it->second;
    }
    return {};
}

std::string extract_verify_payload(const std::string& body, int& timeout_sec) {
    timeout_sec = 6;
    size_t first = skip_json_ws(body, 0);
    if (first >= body.size()) return {};
    if (body[first] == '{') {
        int tv = 0;
        if (top_level_json_try_int(body, "timeout", tv) && tv >= 1 && tv <= 30) {
            timeout_sec = tv;
        }
        for (const char* key : {"text", "code", "markdown", "content"}) {
            std::string extracted;
            if (top_level_json_try_string(body, key, extracted)) {
                return extracted;
            }
        }
    }
    return body;
}

} // namespace

int serve_tiered_http(const TieredHttpAdapter& H) {
#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    oro_sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == ORO_INVALID_SOCK) {
        std::fprintf(stderr, "[OROCHI ERR] Failed to create listen socket\n");
        return 1;
    }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)H.port);
    addr.sin_addr.s_addr = INADDR_ANY;
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 16) != 0) {
        std::fprintf(stderr, "[OROCHI ERR] Failed to bind port %d\n", H.port);
        oro_close_sock(srv);
        return 1;
    }
    std::printf("[MOLOCH v0.1 · AI-on-SoC] Live on http://%s:%d (%s · %.2f/%.2f GiB VRAM · 0%% CUDA)\n",
                H.host.c_str(), H.port, H.mlabel.c_str(), H.vram_gib, H.total_vram_gib);
    std::fflush(stdout);

    BgJobState bg;
    orochi::moloch::ActorFabric fabric;
    fabric.activate(orochi::moloch::ActorKind::MemoryFabric);
    if (H.dspark_active) fabric.activate(orochi::moloch::ActorKind::TinyBrain);

    double bg_pf_tps = 0.0;
    auto bg_t_start = std::chrono::steady_clock::now();
    std::thread worker;

    auto parse_req_temp = [](const std::string& b, float def_t) -> float {
        double v = 0.0;
        if (top_level_json_try_double(b, "temperature", v) && v >= 0.0 && v <= 2.0) {
            return (float)v;
        }
        return def_t;
    };
    auto parse_req_think = [&](const std::string& b) -> bool {
        bool tv = false;
        for (const char* k : {"think", "thinking", "enable_thinking"}) {
            if (top_level_json_try_bool(b, k, tv)) return tv;
        }
        std::string reff;
        if (top_level_json_try_string(b, "reasoning_effort", reff)) {
            for (char& ch : reff) ch = (char)std::tolower((unsigned char)ch);
            return (reff != "none" && reff != "off" && reff != "0" && reff != "false");
        }
        if (const char* dt = std::getenv("OROCHI_DEFAULT_THINK")) {
            return std::atoi(dt) != 0;
        }
        return false;
    };
    auto parse_max_tokens = [&](const std::string& b) -> int {
        int req_mt = 0;
        if (top_level_json_try_int(b, "max_tokens", req_mt) ||
            top_level_json_try_int(b, "max_completion_tokens", req_mt)) {
            return std::max(16, std::min(H.max_ctx, req_mt));
        }
        return H.max_ctx;
    };
    auto make_repair_prompt = [&](const std::string& orig_user_prompt,
                                  const std::string& broken_code,
                                  const orochi::moloch::CompileReport& rep) -> std::string {
        std::string repair_user = orochi::moloch::build_repair_prompt(orig_user_prompt, broken_code, rep);
        std::vector<std::pair<std::string, std::string>> rmsgs = {
            {"system", "You are MOLOCH CompilerActor auto-repair. Fix all compiler and runtime errors cleanly. Output complete, valid, runnable code files with zero duplicate headers, zero placeholders, and zero extra commentary."},
            {"user", repair_user}
        };
        return H.format_msgs(rmsgs, false);
    };
    auto record_memory_turn = [&]() {
        char mbuf[128];
        std::snprintf(mbuf, sizeof(mbuf), "VRAM %.2f/%.2f GiB · max_ctx %d%s",
                      H.vram_gib, H.total_vram_gib, H.max_ctx,
                      H.engram_active ? " · Engram" : "");
        fabric.dispatch_turn(orochi::moloch::ActorKind::MemoryFabric, "residency", mbuf, []() {});
    };
    auto send_json = [&](oro_sock_t cfd, const std::string& body, const char* status = "200 OK") {
        std::string r = std::string("HTTP/1.1 ") + status +
            "\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        send_all(cfd, r.data(), r.size());
    };

    while (true) {
        oro_sock_t cfd = accept(srv, nullptr, nullptr);
        if (cfd == ORO_INVALID_SOCK) continue;
        std::string req;
        char buf[8192];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && req.size() < 65536) {
            ssize_t n = recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            hdr_end = req.find("\r\n\r\n");
        }
        if (req.empty()) { oro_close_sock(cfd); continue; }
        std::string body;
        if (hdr_end != std::string::npos) {
            std::string hdrs_low = req.substr(0, hdr_end);
            for (char& ch : hdrs_low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
            size_t clp = hdrs_low.find("content-length:");
            if (clp != std::string::npos) {
                size_t cl = (size_t)std::strtoull(hdrs_low.c_str() + clp + 15, nullptr, 10);
                req.reserve(std::min<size_t>(hdr_end + 4 + cl, 64ULL << 20));
                while (req.size() < hdr_end + 4 + cl) {
                    ssize_t m = recv(cfd, buf, sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, (size_t)m);
                }
                body = req.substr(hdr_end + 4, std::min(cl, req.size() - (hdr_end + 4)));
            } else if (hdrs_low.find("transfer-encoding: chunked") != std::string::npos) {
                while (req.find("\r\n0\r\n", hdr_end) == std::string::npos &&
                       req.find("0\r\n\r\n", hdr_end) == std::string::npos &&
                       req.size() < (64ULL << 20)) {
                    ssize_t m = recv(cfd, buf, sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, (size_t)m);
                }
                body = decode_http_chunked_body(req.substr(hdr_end + 4));
            } else {
                body = req.substr(hdr_end + 4);
            }
        }

        bool sock_closed = false;
        if (req.rfind("OPTIONS ", 0) == 0) {
            std::string r = std::string("HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: ") +
                            kAnthropicCorsAllowHeaders + "\r\nConnection: close\r\n\r\n";
            send_all(cfd, r.data(), r.size());
        } else if (req.rfind("GET / ", 0) == 0 || req.rfind("GET /?", 0) == 0 || req.rfind("GET /index.html", 0) == 0) {
            constexpr size_t html_len = sizeof(OROCHI_STUDIO_HTML) - 1;
            std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-cache\r\nContent-Length: " +
                std::to_string(html_len) + "\r\nConnection: close\r\n\r\n";
            if (send_all(cfd, hdr.data(), hdr.size())) {
                send_all(cfd, OROCHI_STUDIO_HTML, html_len);
            }
        } else if (req.rfind("GET /legacy", 0) == 0 || req.rfind("GET /moloch", 0) == 0) {
            std::string html(OROCHI_CHAT_UI_HTML);
            if (H.ouro_ling_active) {
                size_t p_css = html.find("</style>");
                if (p_css != std::string::npos) {
                    html.insert(p_css, orochi::ouro_ui::OROCHI_OURO_UI_CSS);
                }
                size_t p_hud = html.find("<div class=\"hud\">");
                if (p_hud != std::string::npos) {
                    html.insert(p_hud, orochi::ouro_ui::OROCHI_OURO_UI_CONTROLS_HTML);
                }
                size_t p_js = html.find("<script>");
                if (p_js != std::string::npos) {
                    html.insert(p_js + 8, std::string("\n") + orochi::ouro_ui::OROCHI_OURO_UI_JS + "\n");
                }
            }
            std::string r = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-cache\r\nContent-Length: " +
                std::to_string(html.size()) + "\r\nConnection: close\r\n\r\n" + html;
            send_all(cfd, r.data(), r.size());
        } else if (req.rfind("GET /health", 0) == 0 || req.rfind("GET /v1/status", 0) == 0) {
            send_json(cfd, H.status_json ? H.status_json() : H.health_json);
        } else if (req.rfind("POST /v1/orochi/vault/save", 0) == 0) {
            if (worker.joinable()) worker.join();
            if (!H.vault_save) {
                send_json(cfd, "{\"ok\":false,\"error\":\"KV vault not supported by active engine\"}", "501 Not Implemented");
            } else {
                std::string target = top_level_json_string(body, "path");
                if (target.empty()) target = H.vault_path;
                if (target.empty()) {
                    send_json(cfd, "{\"ok\":false,\"error\":\"No vault path specified (pass {\\\"path\\\":\\\"...\\\"} or start with --kv-vault <path>)\"}", "400 Bad Request");
                } else {
                    VaultOpResult vr = fabric.dispatch_turn(
                        orochi::moloch::ActorKind::MemoryFabric, "vault_save", target,
                        [&]() { return H.vault_save(target); });
                    char jb[256];
                    if (vr.ok) {
                        std::snprintf(jb, sizeof(jb),
                            "{\"ok\":true,\"tokens\":%u,\"bytes\":%llu,\"sec\":%.3f,\"path\":\"",
                            vr.tokens, (unsigned long long)vr.bytes, vr.sec);
                        send_json(cfd, std::string(jb) + json_escape(vr.path.empty() ? target : vr.path) + "\"}");
                    } else {
                        std::snprintf(jb, sizeof(jb),
                            "{\"ok\":false,\"tokens\":%u,\"bytes\":%llu,\"sec\":%.3f,\"error\":\"",
                            vr.tokens, (unsigned long long)vr.bytes, vr.sec);
                        send_json(cfd, std::string(jb) + json_escape(vr.error.empty() ? "vault save failed" : vr.error) + "\"}", "500 Internal Server Error");
                    }
                }
            }
        } else if (req.rfind("POST /v1/orochi/vault/load", 0) == 0) {
            bg.cancel_req.store(true);
            if (worker.joinable()) worker.join();
            if (!H.vault_load) {
                send_json(cfd, "{\"ok\":false,\"error\":\"KV vault not supported by active engine\"}", "501 Not Implemented");
            } else {
                std::string target = top_level_json_string(body, "path");
                if (target.empty()) target = H.vault_path;
                if (target.empty()) {
                    send_json(cfd, "{\"ok\":false,\"error\":\"No vault path specified (pass {\\\"path\\\":\\\"...\\\"} or start with --kv-vault <path>)\"}", "400 Bad Request");
                } else {
                    VaultOpResult vr = fabric.dispatch_turn(
                        orochi::moloch::ActorKind::MemoryFabric, "vault_load", target,
                        [&]() { return H.vault_load(target); });
                    char jb[256];
                    if (vr.ok) {
                        std::snprintf(jb, sizeof(jb),
                            "{\"ok\":true,\"tokens\":%u,\"bytes\":%llu,\"sec\":%.3f,\"path\":\"",
                            vr.tokens, (unsigned long long)vr.bytes, vr.sec);
                        send_json(cfd, std::string(jb) + json_escape(vr.path.empty() ? target : vr.path) + "\"}");
                    } else {
                        std::snprintf(jb, sizeof(jb),
                            "{\"ok\":false,\"tokens\":%u,\"sec\":%.3f,\"error\":\"",
                            vr.tokens, vr.sec);
                        const char* http_code = (vr.error.find("not found") != std::string::npos)
                                                    ? "404 Not Found"
                                                    : "500 Internal Server Error";
                        send_json(cfd, std::string(jb) + json_escape(vr.error.empty() ? "vault load failed" : vr.error) + "\"}", http_code);
                    }
                }
            }
        } else if (req.rfind("GET /api/moloch", 0) == 0) {
            send_json(cfd, "{\"version\":\"0.1\",\"actors\":" + fabric.status_json() + ",\"trace\":" + fabric.trace_json() + "}");
        } else if (req.rfind("POST /api/verify", 0) == 0) {
            int timeout_sec = 6;
            std::string src = extract_verify_payload(body, timeout_sec);
            auto rep = fabric.dispatch_turn(orochi::moloch::ActorKind::Compiler, "verify", "standalone", [&]() {
                return orochi::moloch::verify_code_output(src, timeout_sec);
            });
            send_json(cfd, rep.to_json());
        } else if (req.rfind("GET /v1/models", 0) == 0) {
            send_json(cfd, "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(H.mlabel) + "\",\"object\":\"model\",\"owned_by\":\"orochi\"}]}");
        } else if (req.rfind("GET /api/models", 0) == 0) {
            send_json(cfd, "{\"active\":\"" + json_escape(H.mlabel) + "\",\"models\":[{\"name\":\"" + json_escape(H.mlabel) + "\",\"size_bytes\":" + std::to_string(H.size_bytes) + "}]}");
        } else if (req.rfind("GET /api/brains", 0) == 0) {
            send_json(cfd, "{\"active\":\"\",\"brains\":[]}");
        } else if (req.rfind("POST /api/brain/reset", 0) == 0) {
            bg.cancel_req.store(true);
            if (worker.joinable()) worker.join();
            fabric.dispatch_turn(orochi::moloch::ActorKind::MemoryFabric, "reset_kv", "clear KV vault", [&]() {
                if (H.reset_state) H.reset_state();
            });
            send_json(cfd, "{\"ok\":true}");
        } else if (req.rfind("POST /api/stop", 0) == 0) {
            bg.cancel_req.store(true);
            send_json(cfd, "{\"ok\":true}");
        } else if (req.rfind("GET /api/poll", 0) == 0) {
            std::lock_guard<std::mutex> lk(bg.state_mu);
            double live_pf_ms = bg.pf_ms;
            double live_pf_tps = bg_pf_tps;
            double live_sec = bg.sec;
            if (bg.phase == "prefill") {
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bg_t_start).count();
                live_pf_ms = ms;
                live_sec = ms / 1000.0;
                if (bg.pf_done > 0 && ms > 1.0)
                    live_pf_tps = (double)bg.pf_done / (ms / 1000.0);
            }
            char jb[512];
            std::snprintf(jb, sizeof(jb),
                "{\"job_id\":%llu,\"phase\":\"%s\",\"tok\":%d,\"tps\":%.2f,\"sec\":%.3f,\"pf_ms\":%.1f,\"pf_tps\":%.1f,\"pf_done\":%d,\"pf_total\":%d,\"pf_cached\":0,\"max_ctx\":%d,\"vram_gib\":%.2f,\"text\":\"",
                (unsigned long long)bg.job_id, bg.phase.c_str(), bg.tok_count, bg.tps, live_sec,
                live_pf_ms, live_pf_tps, bg.pf_done, bg.pf_total, H.max_ctx, H.vram_gib);
            std::string resp = std::string(jb) + json_escape(bg.text) + "\",\"moloch\":" +
                (bg.moloch_json.empty() ? std::string("null") : bg.moloch_json) +
                ",\"ouro_pipeline\":" +
                (bg.ouro_pipeline_json.empty() ? std::string("null") : bg.ouro_pipeline_json) + "}";
            send_json(cfd, resp);
        } else if (req.rfind("POST /api/start", 0) == 0) {
            bg.cancel_req.store(true);
            if (worker.joinable()) worker.join();
            bg.cancel_req.store(false);
            auto msgs = parse_messages(body);
            std::string orig_user_prompt = extract_last_user_prompt(msgs);
            bool req_think = parse_req_think(body);
            std::string fprompt = H.format_msgs ? H.format_msgs(msgs, req_think) : std::string();
            bool verify_on = top_level_json_bool(body, "verify", true);
            float req_temp = parse_req_temp(body, 0.2f);
            std::string req_mode = "ling_ttt";
            {
                std::string parsed_mode;
                if (top_level_json_try_string(body, "mode", parsed_mode) && !parsed_mode.empty()) {
                    req_mode = std::move(parsed_mode);
                }
            }
            float req_exit_thresh = 1.0f;
            {
                double v = 0.0;
                if (top_level_json_try_double(body, "exit_threshold", v) && v >= 0.1 && v <= 1.0) {
                    req_exit_thresh = (float)v;
                }
            }
            if (H.set_temp) H.set_temp(req_temp);
            if (H.student_active && H.student_set_temp) H.student_set_temp(req_temp);
            int mt = parse_max_tokens(body);
            bool use_ouro_ling = (H.ouro_ling_active && (bool)H.ouro_ling_run);
            bool use_student = (!use_ouro_ling && H.student_active && verify_on && H.student_generate_stream && H.student_format_msgs);
            uint64_t jid = 0;
            {
                std::lock_guard<std::mutex> lk(bg.state_mu);
                bg.job_id++; jid = bg.job_id;
                bg_t_start = std::chrono::steady_clock::now();
                bg.phase = use_ouro_ling ? (req_mode == "raw_ouro" ? "ouro_gen" : "ling_blueprint") : "prefill";
                bg.tok_count = 0; bg.tps = 0; bg.sec = 0;
                bg.pf_ms = 0; bg_pf_tps = 0; bg.pf_done = 0; bg.pf_total = 0;
                bg.text.clear();
                bg.moloch_json.clear();
                bg.ouro_pipeline_json.clear();
            }
            worker = std::thread([&, msgs, fprompt, orig_user_prompt, mt, verify_on, use_ouro_ling, use_student, req_temp, req_mode, req_exit_thresh]() {
                fabric.clear_trace();
                record_memory_turn();
                if (H.dspark_active || use_student) {
                    fabric.activate(orochi::moloch::ActorKind::TinyBrain);
                }

                bool first_tok = true;
                if (use_ouro_ling) {
                    OuroPipelineRequest oreq;
                    oreq.user_prompt = orig_user_prompt;
                    oreq.mode = req_mode;
                    oreq.exit_threshold = req_exit_thresh;
                    oreq.temperature = req_temp;
                    oreq.max_tokens = mt;
                    oreq.verify = verify_on;
                    oreq.cancel_req = &bg.cancel_req;
                    oreq.on_update = [&](const std::string& ph, const std::string& txt,
                                         const std::string& tel_json, int tc, double live_tps, double pf_ms) {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        if (!ph.empty()) bg.phase = ph;
                        if (!txt.empty()) bg.text = txt;
                        if (!tel_json.empty()) bg.ouro_pipeline_json = tel_json;
                        if (tc > 0) bg.tok_count = tc;
                        if (live_tps > 0.0) bg.tps = live_tps;
                        if (pf_ms > 0.0) bg.pf_ms = pf_ms;
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - bg_t_start).count();
                    };
                    auto ores = H.ouro_ling_run(oreq);
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.text = std::move(ores.final_text);
                    bg.ouro_pipeline_json = std::move(ores.telemetry_json);
                    if (ores.tokens > 0) bg.tok_count = ores.tokens;
                    if (ores.tps > 0.0) bg.tps = ores.tps;
                    if (ores.pf_ms > 0.0) bg.pf_ms = ores.pf_ms;
                } else if (use_student) {
                    orochi::moloch::SessionHooks hooks;
                    hooks.student_label = H.student_label;
                    hooks.student_format = H.student_format_msgs;
                    hooks.student_set_temp = H.student_set_temp;
                    hooks.student_gen = H.student_generate_stream;
                    hooks.teacher_format = H.format_msgs;
                    hooks.teacher_set_temp = H.set_temp;
                    hooks.teacher_gen = H.generate_stream;
                    hooks.strip_think = strip_think_block;
                    hooks.cancel_req = &bg.cancel_req;
                    hooks.on_phase = [&](const std::string& ph) {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.phase = ph;
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - bg_t_start).count();
                    };
                    hooks.on_replace_text = [&](const std::string& txt, int tc, double live_tps) {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.text = txt;
                        bg.tok_count = tc;
                        if (live_tps > 0.0) bg.tps = live_tps;
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - bg_t_start).count();
                    };
                    hooks.on_stream_piece = [&](const std::string& piece, int tc, double live_tps) {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        auto now = std::chrono::steady_clock::now();
                        if (first_tok) {
                            double ms = std::chrono::duration<double, std::milli>(now - bg_t_start).count();
                            bg.pf_ms = ms;
                            if (bg.pf_total > 0) {
                                bg.pf_done = bg.pf_total;
                                if (ms > 1.0) bg_pf_tps = (double)bg.pf_total / (ms / 1000.0);
                            }
                            bg.phase = "stream";
                            first_tok = false;
                        }
                        bg.text += piece;
                        bg.tok_count = tc;
                        if (live_tps > 0.0) bg.tps = live_tps;
                        bg.sec = std::chrono::duration<double>(now - bg_t_start).count();
                    };
                    hooks.on_progress = [&](int pfd, int pft) {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.pf_done = pfd;
                        bg.pf_total = std::max(0, pft);
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bg_t_start).count();
                        if (bg.phase == "prefill") {
                            bg.pf_ms = ms;
                            if (pfd > 0 && ms > 1.0) bg_pf_tps = (double)pfd / (ms / 1000.0);
                        }
                        bg.sec = ms / 1000.0;
                    };

                    auto sres = orochi::moloch::run_student_teacher_session(
                        fabric, hooks, msgs, orig_user_prompt, req_temp, mt);
                    std::string mj = build_moloch_json(sres.report, fabric, sres.teacher_review, sres.student_tps);
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.moloch_json = std::move(mj);
                    if (sres.student_tps > 0.0) bg.tps = sres.student_tps;
                    bg.tok_count = sres.total_tokens;
                } else {
                    double pf_tps = 0, dec_tps = 0; int gtok = 0, ptok = 0;
                    orochi::moloch::RepeatLoopGuard loop_guard;
                    auto stream_cb = [&](const std::string& piece, int tc, double live_tps) -> bool {
                        bool looped = loop_guard.feed(piece);
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        auto now = std::chrono::steady_clock::now();
                        if (first_tok) {
                            double ms = std::chrono::duration<double, std::milli>(now - bg_t_start).count();
                            bg.pf_ms = ms;
                            if (bg.pf_total > 0) {
                                bg.pf_done = bg.pf_total;
                                if (ms > 1.0) bg_pf_tps = (double)bg.pf_total / (ms / 1000.0);
                            }
                            bg.phase = "stream";
                            first_tok = false;
                        }
                        bg.text += piece;
                        bg.tok_count = tc;
                        bg.tps = live_tps;
                        bg.sec = std::chrono::duration<double>(now - bg_t_start).count();
                        return !bg.cancel_req.load() && !looped;
                    };
                    auto pf_cb = [&](int pfd, int pft) -> bool {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.pf_done = pfd;
                        bg.pf_total = std::max(0, pft);
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bg_t_start).count();
                        bg.pf_ms = ms;
                        if (pfd > 0 && ms > 1.0) bg_pf_tps = (double)pfd / (ms / 1000.0);
                        return !bg.cancel_req.load();
                    };

                    fabric.dispatch_turn(orochi::moloch::ActorKind::BigBrain, "prefill+decode", H.mlabel, [&]() {
                        H.generate_stream(fprompt, mt, stream_cb, pf_cb, pf_tps, dec_tps, gtok, &ptok, nullptr);
                    });
                    if (H.dspark_active) {
                        fabric.record_trace(orochi::moloch::actor_kind_name(orochi::moloch::ActorKind::TinyBrain),
                                            "speculate", "DSpark active", 0.0, true);
                    }
                    std::string best_text;
                    int total_tok = 0;
                    {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        auto now = std::chrono::steady_clock::now();
                        if (ptok > 0 && bg.pf_total <= 0) { bg.pf_total = ptok; bg.pf_done = ptok; }
                        if (bg.pf_ms <= 0.0) bg.pf_ms = std::chrono::duration<double, std::milli>(now - bg_t_start).count();
                        if (pf_tps > 0.0) bg_pf_tps = pf_tps;
                        if (dec_tps > 0.0) bg.tps = dec_tps;
                        bg.sec = std::chrono::duration<double>(now - bg_t_start).count();
                        best_text = bg.text;
                        total_tok = bg.tok_count;
                    }
                    if (verify_on && !bg.cancel_req.load()) {
                        { std::lock_guard<std::mutex> lk(bg.state_mu); bg.phase = "verify"; }
                        std::string code_src = strip_think_block(best_text);
                        orochi::moloch::CompileReport rep = fabric.dispatch_turn(
                            orochi::moloch::ActorKind::Compiler, "verify", "pass 1",
                            [&]() { return orochi::moloch::verify_code_output(code_src, 6); });
                        if (rep.has_code && !rep.verified && !bg.cancel_req.load()) {
                            { std::lock_guard<std::mutex> lk(bg.state_mu); bg.phase = "repair"; }
                            std::string repair_prompt = make_repair_prompt(orig_user_prompt, code_src, rep);
                            std::string repaired_text;
                            bool first_rep_tok = true;
                            double rep_pf_tps = 0, rep_dec_tps = 0; int rep_gtok = 0, rep_ptok = 0;
                            orochi::moloch::RepeatLoopGuard rep_guard;
                            int rep_cap = std::min(mt, 4096);
                            fabric.dispatch_turn(orochi::moloch::ActorKind::BigBrain, "repair", "pass 1/1", [&]() {
                                H.generate_stream(repair_prompt, rep_cap,
                                    [&](const std::string& piece, int tc, double live_tps) -> bool {
                                        bool looped = rep_guard.feed(piece);
                                        repaired_text += piece;
                                        std::lock_guard<std::mutex> lk(bg.state_mu);
                                        if (first_rep_tok) { bg.text.clear(); first_rep_tok = false; }
                                        bg.text += piece;
                                        bg.tok_count = total_tok + tc;
                                        if (live_tps > 0.0) bg.tps = live_tps;
                                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - bg_t_start).count();
                                        return !bg.cancel_req.load() && !looped;
                                    },
                                    [&](int, int) -> bool { return !bg.cancel_req.load(); },
                                    rep_pf_tps, rep_dec_tps, rep_gtok, &rep_ptok, nullptr);
                            });
                            if (!bg.cancel_req.load() && !repaired_text.empty()) {
                                { std::lock_guard<std::mutex> lk(bg.state_mu); bg.phase = "verify"; }
                                orochi::moloch::CompileReport rep2 = fabric.dispatch_turn(
                                    orochi::moloch::ActorKind::Compiler, "verify", "post-repair",
                                    [&]() { return orochi::moloch::verify_code_output(strip_think_block(repaired_text), 6); });
                                if (rep2.verified) rep2.repaired = true;
                                if (rep2.has_code) rep = std::move(rep2);
                                else { std::lock_guard<std::mutex> lk(bg.state_mu); bg.text = best_text; }
                            } else if (repaired_text.empty()) {
                                std::lock_guard<std::mutex> lk(bg.state_mu);
                                bg.text = best_text;
                            }
                        }
                        std::string mj = build_moloch_json(rep, fabric);
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.moloch_json = std::move(mj);
                    }
                }

                if (!bg.cancel_req.load() && H.maybe_auto_save_vault) {
                    H.maybe_auto_save_vault();
                }

                std::lock_guard<std::mutex> lk(bg.state_mu);
                bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - bg_t_start).count();
                bg.phase = bg.cancel_req.load() ? "stopped" : "done";
            });
            send_json(cfd, "{\"job_id\":" + std::to_string(jid) + "}");
        } else if (req.rfind("POST /v1/chat/completions", 0) == 0) {
            bg.cancel_req.store(true);
            if (worker.joinable()) worker.join();
            auto msgs = parse_messages(body);
            auto tools = parse_openai_tools(body);
            std::string orig_user_prompt = extract_last_user_prompt(msgs);
            bool stream = top_level_json_bool(body, "stream", false);
            if (H.ouro_ling_active && H.ouro_ling_run && !stream) {
                OuroPipelineRequest oreq;
                oreq.user_prompt = orig_user_prompt;
                oreq.temperature = parse_req_temp(body, 0.15f);
                oreq.max_tokens = parse_max_tokens(body);
                oreq.verify = top_level_json_bool(body, "verify", true);
                std::string pm;
                if (top_level_json_try_string(body, "mode", pm) && !pm.empty()) {
                    oreq.mode = std::move(pm);
                }
                double ev = 0.0;
                if (top_level_json_try_double(body, "exit_threshold", ev) && ev >= 0.1 && ev <= 1.0) {
                    oreq.exit_threshold = (float)ev;
                }
                auto ores = H.ouro_ling_run(oreq);
                std::string resp = "{\"id\":\"" + H.chat_id + "\",\"object\":\"chat.completion\",\"model\":\"" + H.mlabel +
                    "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(ores.final_text) +
                    "\"},\"finish_reason\":\"stop\"}],\"ouro_pipeline\":" +
                    (ores.telemetry_json.empty() ? std::string("null") : ores.telemetry_json) + "}";
                send_json(cfd, resp);
                oro_close_sock(cfd);
                continue;
            }
            if (!tools.empty()) {
                append_tools_to_messages(msgs, tools, false);
            }
            std::string fprompt = H.format_msgs(msgs, parse_req_think(body));
            const bool is_harmony = prompt_is_harmony_style(fprompt);
            const bool start_in_reasoning = prompt_starts_in_reasoning(fprompt);
            bool verify_on = top_level_json_bool(body, "verify", false);
            H.set_temp(parse_req_temp(body, 0.2f));
            int mt = parse_max_tokens(body);
            double pf_tps = 0, dec_tps = 0; int gtok = 0, ptok = 0; bool hit_eos = false;
            bool req_aborted = false;
            if (stream) {
                std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                send_all(cfd, hdr.data(), hdr.size());
                std::string full_text;
                if (verify_on) {
                    fabric.clear_trace();
                    record_memory_turn();
                    if (H.dspark_active) fabric.activate(orochi::moloch::ActorKind::TinyBrain);
                }
                StreamChannelSplitter splitter(start_in_reasoning, is_harmony);
                auto emit_delta = [&](const char* field_name, const std::string& chunk_txt) -> bool {
                    if (chunk_txt.empty()) return true;
                    std::string ev = "data: {\"id\":\"" + H.chat_id + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" + H.mlabel +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field_name) + "\":\"" + json_escape(chunk_txt) +
                        "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_all(cfd, ev.data(), ev.size())) {
                        req_aborted = true;
                        return false;
                    }
                    return true;
                };
                auto run_sse = [&]() {
                    H.generate_stream(fprompt, mt,
                        [&](const std::string& piece, int, double) -> bool {
                            if (verify_on) full_text += piece;
                            std::string out_r, out_c;
                            splitter.push(piece, out_r, out_c);
                            if (!out_r.empty() && !emit_delta("reasoning_content", out_r)) return false;
                            if (!out_c.empty() && !emit_delta("content", out_c)) return false;
                            return true;
                        },
                        [&](int, int) -> bool {
                            if (oro_client_disconnected(cfd)) {
                                req_aborted = true;
                                return false;
                            }
                            return true;
                        },
                        pf_tps, dec_tps, gtok, &ptok, &hit_eos);
                };
                if (verify_on) {
                    fabric.dispatch_turn(orochi::moloch::ActorKind::BigBrain, "prefill+decode", H.mlabel, run_sse);
                    if (H.dspark_active) {
                        fabric.record_trace(orochi::moloch::actor_kind_name(orochi::moloch::ActorKind::TinyBrain),
                                            "speculate", "DSpark active", 0.0, true);
                    }
                } else {
                    run_sse();
                }
                if (!req_aborted) {
                    std::string out_r, out_c;
                    splitter.flush(out_r, out_c);
                    if (!out_r.empty()) emit_delta("reasoning_content", out_r);
                    if (!req_aborted && !out_c.empty()) emit_delta("content", out_c);
                }
                std::string fr = hit_eos ? "stop" : "length";
                std::string moloch_suffix;
                if (verify_on && !req_aborted && !oro_client_disconnected(cfd)) {
                    std::string code_src = strip_think_block(full_text);
                    auto rep = fabric.dispatch_turn(orochi::moloch::ActorKind::Compiler, "verify", "stream", [&]() {
                        return orochi::moloch::verify_code_output(code_src, 6);
                    });
                    moloch_suffix = ",\"moloch\":" + build_moloch_json(rep, fabric);
                }
                std::string tail = "data: {\"id\":\"" + H.chat_id + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" + H.mlabel +
                    "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr + "\"}]" + moloch_suffix + "}\n\ndata: [DONE]\n\n";
                send_all(cfd, tail.data(), tail.size());
            } else {
                std::string text;
                std::string moloch_suffix;
                auto check_alive = [&]() -> bool {
                    if (oro_client_disconnected(cfd)) {
                        req_aborted = true;
                        return false;
                    }
                    return true;
                };
                if (verify_on) {
                    fabric.clear_trace();
                    record_memory_turn();
                    if (H.dspark_active) fabric.activate(orochi::moloch::ActorKind::TinyBrain);
                    text = fabric.dispatch_turn(orochi::moloch::ActorKind::BigBrain, "prefill+decode", H.mlabel, [&]() {
                        return H.generate_stream(fprompt, mt,
                            [&](const std::string&, int, double) -> bool { return check_alive(); },
                            [&](int, int) -> bool { return check_alive(); },
                            pf_tps, dec_tps, gtok, &ptok, &hit_eos);
                    });
                    if (H.dspark_active) {
                        fabric.record_trace(orochi::moloch::actor_kind_name(orochi::moloch::ActorKind::TinyBrain),
                                            "speculate", "DSpark active", 0.0, true);
                    }
                    if (!req_aborted && !oro_client_disconnected(cfd)) {
                        std::string code_src = strip_think_block(text);
                        auto rep = fabric.dispatch_turn(orochi::moloch::ActorKind::Compiler, "verify", "pass 1", [&]() {
                            return orochi::moloch::verify_code_output(code_src, 6);
                        });
                        if (rep.has_code && !rep.verified && !oro_client_disconnected(cfd)) {
                            std::string repair_prompt = make_repair_prompt(orig_user_prompt, code_src, rep);
                            double rep_pf_tps = 0, rep_dec_tps = 0; int rep_gtok = 0, rep_ptok = 0; bool rep_eos = false;
                            std::string repaired_text = fabric.dispatch_turn(orochi::moloch::ActorKind::BigBrain, "repair", "pass 1/1", [&]() {
                                return H.generate_stream(repair_prompt, mt,
                                    [&](const std::string&, int, double) -> bool { return check_alive(); },
                                    [&](int, int) -> bool { return check_alive(); },
                                    rep_pf_tps, rep_dec_tps, rep_gtok, &rep_ptok, &rep_eos);
                            });
                            if (!repaired_text.empty() && !req_aborted && !oro_client_disconnected(cfd)) {
                                auto rep2 = fabric.dispatch_turn(orochi::moloch::ActorKind::Compiler, "verify", "post-repair", [&]() {
                                    return orochi::moloch::verify_code_output(strip_think_block(repaired_text), 6);
                                });
                                if (rep2.verified) rep2.repaired = true;
                                if (rep2.has_code) {
                                    text = std::move(repaired_text);
                                    gtok += rep_gtok;
                                    hit_eos = rep_eos;
                                    rep = std::move(rep2);
                                }
                            }
                        }
                        moloch_suffix = ",\"moloch\":" + build_moloch_json(rep, fabric);
                    }
                } else {
                    text = H.generate_stream(fprompt, mt,
                        [&](const std::string&, int, double) -> bool { return check_alive(); },
                        [&](int, int) -> bool { return check_alive(); },
                        pf_tps, dec_tps, gtok, &ptok, &hit_eos);
                }
                std::string reasoning_out, content_out;
                split_reasoning_and_content(text, start_in_reasoning, is_harmony, reasoning_out, content_out);
                std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(content_out) + "\"";
                if (!reasoning_out.empty()) {
                    msg_json += ",\"reasoning_content\":\"" + json_escape(reasoning_out) + "\"";
                }
                msg_json += "}";
                std::string fr = hit_eos ? "stop" : "length";
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                    "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},\"timings\":{\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f}",
                    ptok, gtok, ptok + gtok, pf_tps, dec_tps);
                std::string resp = "{\"id\":\"" + H.chat_id + "\",\"object\":\"chat.completion\",\"model\":\"" + H.mlabel +
                    "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                    ",\"finish_reason\":\"" + fr + "\"}]," + std::string(tb) + moloch_suffix + "}";
                send_json(cfd, resp);
            }
            oro_close_sock(cfd);
            sock_closed = true;
            if (!req_aborted && H.maybe_auto_save_vault) {
                H.maybe_auto_save_vault();
            }
        } else if (http_req_matches_route(req, "POST", "/v1/messages/count_tokens") ||
                   http_req_matches_route(req, "POST", "/messages/count_tokens")) {
            AnthropicRequest areq;
            std::string perr;
            if (!parse_anthropic_request(body, areq, perr, true)) {
                send_json(cfd, anthropic_error_json("invalid_request_error", perr), "400 Bad Request");
            } else {
                auto msgs = build_anthropic_chat_messages(areq, false);
                std::string fprompt = H.format_msgs ? H.format_msgs(msgs, areq.thinking_enabled) : std::string();
                int in_toks = H.count_tokens
                    ? H.count_tokens(fprompt)
                    : (int)std::max<size_t>(1, (fprompt.size() + 3) / 4);
                send_json(cfd, build_anthropic_count_tokens_json(in_toks));
            }
        } else if (http_req_matches_route(req, "POST", "/v1/messages") ||
                   http_req_matches_route(req, "POST", "/messages")) {
            AnthropicRequest areq;
            std::string perr;
            if (!parse_anthropic_request(body, areq, perr, true)) {
                send_json(cfd, anthropic_error_json("invalid_request_error", perr), "400 Bad Request");
            } else {
                bg.cancel_req.store(true);
                if (worker.joinable()) worker.join();

                auto msgs = build_anthropic_chat_messages(areq, false);
                std::string fprompt = H.format_msgs ? H.format_msgs(msgs, areq.thinking_enabled) : std::string();
                const bool is_harmony = prompt_is_harmony_style(fprompt);
                const bool start_in_reasoning = prompt_starts_in_reasoning(fprompt);
                const bool has_tools = (!areq.tools.empty() && areq.tool_choice_type != "none");
                const int mt = std::max(1, std::min(H.max_ctx, areq.max_tokens));
                const float req_temp = areq.has_temperature ? (float)areq.temperature : 0.2f;
                if (H.set_temp) H.set_temp(req_temp);

                const std::string mid = make_anthropic_message_id();
                const std::string resp_model = areq.model.empty() ? H.mlabel : areq.model;
                const int est_in_toks = H.count_tokens
                    ? H.count_tokens(fprompt)
                    : (int)std::max<size_t>(1, (fprompt.size() + 3) / 4);

                double pf_tps = 0.0, dec_tps = 0.0;
                int gtok = 0, ptok = est_in_toks;
                bool hit_eos = false;
                bool req_aborted = false;

                if (areq.stream) {
                    std::string hdr =
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                        "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                    if (send_all(cfd, hdr.data(), hdr.size())) {
                        AnthropicStreamEmitter emitter(
                            mid, resp_model, est_in_toks,
                            start_in_reasoning, is_harmony, has_tools,
                            areq.stop_sequences,
                            [&](const std::string& frame) -> bool {
                                if (!send_all(cfd, frame.data(), frame.size())) {
                                    req_aborted = true;
                                    return false;
                                }
                                return true;
                            });
                        if (emitter.start()) {
                            auto last_ping = std::chrono::steady_clock::now();
                            H.generate_stream(
                                fprompt, mt,
                                [&](const std::string& piece, int, double) -> bool {
                                    if (oro_client_disconnected(cfd)) {
                                        req_aborted = true;
                                        return false;
                                    }
                                    last_ping = std::chrono::steady_clock::now();
                                    return emitter.push(piece);
                                },
                                [&](int, int) -> bool {
                                    if (oro_client_disconnected(cfd)) {
                                        req_aborted = true;
                                        return false;
                                    }
                                    auto now = std::chrono::steady_clock::now();
                                    if (std::chrono::duration<double, std::milli>(now - last_ping).count() >= 1500.0) {
                                        if (!emitter.emit_ping()) return false;
                                        last_ping = now;
                                    }
                                    return true;
                                },
                                pf_tps, dec_tps, gtok, &ptok, &hit_eos);
                            if (!req_aborted && !emitter.io_failed()) {
                                emitter.finish(hit_eos, gtok);
                            }
                        }
                    } else {
                        req_aborted = true;
                    }
                } else {
                    AnthropicStopMatcher stop_guard(areq.stop_sequences);
                    std::string raw_text;
                    H.generate_stream(
                        fprompt, mt,
                        [&](const std::string& piece, int, double) -> bool {
                            if (oro_client_disconnected(cfd)) {
                                req_aborted = true;
                                return false;
                            }
                            raw_text += piece;
                            if (!areq.stop_sequences.empty()) {
                                std::string safe_unused;
                                if (!stop_guard.push(piece, safe_unused)) return false;
                            }
                            return true;
                        },
                        [&](int, int) -> bool {
                            if (oro_client_disconnected(cfd)) {
                                req_aborted = true;
                                return false;
                            }
                            return true;
                        },
                        pf_tps, dec_tps, gtok, &ptok, &hit_eos);
                    if (!req_aborted) {
                        std::string resp = build_anthropic_message_json(
                            mid, resp_model, raw_text,
                            start_in_reasoning, is_harmony, has_tools,
                            areq.stop_sequences, hit_eos,
                            ptok > 0 ? ptok : est_in_toks, gtok);
                        send_json(cfd, resp);
                    }
                }
                oro_close_sock(cfd);
                sock_closed = true;
                if (!req_aborted && H.maybe_auto_save_vault) {
                    H.maybe_auto_save_vault();
                }
            }
        } else {
            send_json(cfd, "{\"error\":\"not found\"}", "404 Not Found");
        }
        if (!sock_closed) oro_close_sock(cfd);
    }
    return 0;
}

} // namespace orochi
