#pragma once
// http_server.hpp — OpenAI-compatible HTTP/SSE server, prefix cache manager, and Safari-proof Web UI
#include "chat_format.hpp"
#include "../chat_ui.hpp"
#include "../decision.hpp"
#include "../vk_dense_engine.hpp"

#ifdef _WIN32
using oro_sock_t = SOCKET;
static constexpr oro_sock_t ORO_INVALID_SOCK = INVALID_SOCKET;
static inline void oro_close_sock(oro_sock_t s) { closesocket(s); }
static constexpr int ORO_SEND_FLAGS = 0;
static inline bool oro_client_disconnected(oro_sock_t) { return false; }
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
static inline void oro_close_sock(oro_sock_t s) { close(s); }
static constexpr int ORO_SEND_FLAGS = MSG_NOSIGNAL;
static inline bool oro_client_disconnected(oro_sock_t fd) {
    char b = 0;
    ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return true;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orochi {

static bool send_all(oro_sock_t fd, const char* data, size_t len) {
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
    std::string phase = "idle"; // idle, prefill, stream, done, stopped
    int pf_done = 0, pf_total = 0;
    int tok_count = 0;
    double tps = 0.0, sec = 0.0;
    std::string text;
    std::atomic<bool> cancel_req{false};
};

static std::string execute_decision_json(DenseVulkanEngine& eng, const BpeTokenizer& tok,
                                         const std::string& model_name, const std::string& body,
                                         int& out_http_code) {
    DecisionRequest dreq;
    std::string err;
    if (!parse_decision_request(body, eng.model.cfg, tok, dreq, err)) {
        out_http_code = 400;
        return "{\"error\":\"" + json_escape(err) + "\"}";
    }
    auto t0 = std::chrono::steady_clock::now();
    auto batches = prepare_decision_batches(dreq, eng.model.cfg, tok);
    std::vector<DecisionAnswer> answers(dreq.questions.size());
    int total_in_toks = 0;

    for (const auto& b : batches) {
        total_in_toks += (int)b.input_ids.size();
        auto hiddens = eng.forward_bidir_hidden(b.input_ids, b.pos_ids, b.seg_ids, b.layout_mode, b.readout_indices);
        for (size_t ri = 0; ri < b.question_indices.size(); ++ri) {
            int qi = b.question_indices[ri];
            const auto& q = dreq.questions[qi];
            std::vector<float> probs = eng.score_candidate_tokens(hiddens[ri].data(), q.candidate_tok_ids, q.temperature);
            int best = 0;
            double exp_sc = 0.0;
            for (size_t k = 0; k < probs.size(); ++k) {
                if (probs[k] > probs[best]) best = (int)k;
                exp_sc += (double)k * (double)probs[k];
            }
            DecisionAnswer ans;
            ans.name = q.name;
            ans.type = q.type;
            ans.options = q.options;
            ans.probs = std::move(probs);
            ans.best_idx = best;
            ans.expected_score = exp_sc;
            answers[qi] = std::move(ans);
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out_http_code = 200;
    return format_decision_response_json(model_name, answers, total_in_toks, ms, eng.vram_used_gib);
}

static void run_http_server(DenseVulkanEngine& eng, const BpeTokenizer& tok, int port, const std::string& model_name) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[OROCHI ERR] WSAStartup failed\n"); std::exit(1);
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    oro_sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == ORO_INVALID_SOCK) {
        fprintf(stderr, "[OROCHI ERR] Cannot create socket\n"); std::exit(1);
    }
    int opt = 1; setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_addr.s_addr = INADDR_ANY; addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 32) != 0) {
        fprintf(stderr, "[OROCHI ERR] Cannot bind port %d\n", port); std::exit(1);
    }
    printf("[OROCHI HTTP SERVER] Live on http://127.0.0.1:%d (Safari-Proof Job UI + OpenAI SSE /v1/chat/completions · 0%% Python · 0%% CUDA!)\n", port);
    fflush(stdout);

    std::mutex gpu_mu;
    BgJobState bg;
    std::thread bg_worker;
    uint64_t next_job_id = 1;
    std::vector<std::pair<std::string, std::string>> cached_msgs;
    std::vector<int> cached_tok_ids;

    auto build_prompt_ids = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool think) -> std::vector<int> {
        if (!cached_msgs.empty() && msgs.size() > cached_msgs.size() &&
            !cached_tok_ids.empty() && cached_tok_ids.size() == eng.kv_tok_ids.size()) {
            bool match = true;
            for (size_t i = 0; i < cached_msgs.size(); ++i) {
                if (msgs[i].first != cached_msgs[i].first) { match = false; break; }
                if (msgs[i].second != cached_msgs[i].second) {
                    if (msgs[i].first == "assistant" && strip_think_block(msgs[i].second) == strip_think_block(cached_msgs[i].second)) continue;
                    match = false; break;
                }
            }
            if (match) {
                std::vector<int> out = cached_tok_ids;
                std::string sfx = format_chat_suffix(tok, eng.model.cfg, msgs, cached_msgs.size(), think);
                std::vector<int> s_ids = tok.encode(sfx);
                out.insert(out.end(), s_ids.begin(), s_ids.end());
                return out;
            }
        }
        std::string chat = format_chat_msgs(tok, eng.model.cfg, msgs, think);
        return tok.encode(chat);
    };

    while (true) {
        oro_sock_t cli = accept(srv, nullptr, nullptr);
        if (cli == ORO_INVALID_SOCK) continue;
        int nd = 1; setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, (const char*)&nd, sizeof(nd));

        std::string req;
        char buf[8192];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && req.size() < 65536) {
            auto n = recv(cli, buf, (int)sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            hdr_end = req.find("\r\n\r\n");
        }
        std::string body_str;
        if (hdr_end != std::string::npos) {
            std::string hdrs_low = req.substr(0, hdr_end);
            for (char& c : hdrs_low) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            size_t clp = hdrs_low.find("content-length:");
            if (clp != std::string::npos) {
                size_t cl = std::strtoull(hdrs_low.c_str() + clp + 15, nullptr, 10);
                while (req.size() < hdr_end + 4 + cl) {
                    auto m = recv(cli, buf, (int)sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, (size_t)m);
                }
                body_str = req.substr(hdr_end + 4, cl);
            } else if (hdrs_low.find("transfer-encoding: chunked") != std::string::npos) {
                while (req.find("\r\n0\r\n", hdr_end) == std::string::npos && req.find("0\r\n\r\n", hdr_end) == std::string::npos) {
                    auto m = recv(cli, buf, (int)sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, (size_t)m);
                }
                std::string raw = req.substr(hdr_end + 4);
                size_t p = 0;
                while (p < raw.size()) {
                    size_t crlf = raw.find("\r\n", p);
                    if (crlf == std::string::npos) break;
                    size_t csz = std::strtoull(raw.substr(p, crlf - p).c_str(), nullptr, 16);
                    p = crlf + 2;
                    if (csz == 0) break;
                    if (p + csz <= raw.size()) body_str.append(raw, p, csz);
                    p += csz + 2;
                }
            } else {
                body_str = req.substr(hdr_end + 4);
            }
        }
        auto reply_raw = [&](int code, const char* ctype, const std::string& body) {
            std::ostringstream os;
            os << "HTTP/1.1 " << code << " OK\r\nContent-Type: " << ctype
               << "\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: "
               << body.size() << "\r\nConnection: close\r\n\r\n" << body;
            std::string s = os.str();
            send_all(cli, s.data(), s.size());
            oro_close_sock(cli);
        };
        auto reply_http = [&](int code, const std::string& body) { reply_raw(code, "application/json", body); };

        if (req.rfind("OPTIONS ", 0) == 0) {
            std::string r = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
            send_all(cli, r.data(), r.size()); oro_close_sock(cli); continue;
        }
        if (req.rfind("GET / ", 0) == 0 || req.rfind("GET /index.html", 0) == 0) {
            reply_raw(200, "text/html; charset=utf-8", OROCHI_CHAT_UI_HTML); continue;
        }
        if (req.rfind("GET /health", 0) == 0) {
            char j[384];
            const char* qstr = (eng.gpu_s2_active || (eng.dual_brain_active && eng.use_cold_s2))
                             ? "Mixed 4-bit / 2-bit"
                             : ((eng.dual_brain_active && eng.use_cold_s3) ? "Mixed 4-bit / 3-bit" : "4-bit S4");
            std::snprintf(j, sizeof(j), "{\"ok\":true,\"model\":\"%s\",\"decision_model\":%s,\"quant\":\"%s\",\"backend\":\"Vulkan 1.2 (0%% CUDA, 0%% Python)\",\"vram_gib\":%.3f,\"max_ctx\":%d,\"kv_mode\":\"%s\"}",
                          model_name.c_str(), eng.model.cfg.is_decision_model ? "true" : "false", qstr, eng.vram_used_gib, eng.max_ctx, eng.kv_vault.active ? "kv_vault_vram" : (eng.kv_on_host ? "host_pcie_4bit" : "gpu_vram_4bit"));
            reply_http(200, j); continue;
        }
        if (req.rfind("POST /v1/decisions", 0) == 0 && hdr_end != std::string::npos) {
            std::lock_guard<std::mutex> lk(gpu_mu);
            int code = 200;
            std::string resp = execute_decision_json(eng, tok, model_name, body_str, code);
            reply_http(code, resp);
            continue;
        }
        if (req.rfind("GET /v1/models", 0) == 0) {
            reply_http(200, "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name) + "\",\"object\":\"model\",\"owned_by\":\"orochi\"}]}");
            continue;
        }

        // Safari-Proof Background Job API: POST /api/start, GET /api/poll, POST /api/stop
        if (req.rfind("POST /api/stop", 0) == 0) {
            bg.cancel_req.store(true);
            reply_http(200, "{\"ok\":true}"); continue;
        }
        if (req.rfind("GET /api/poll", 0) == 0) {
            std::lock_guard<std::mutex> lk(bg.state_mu);
            char hdr[256];
            std::snprintf(hdr, sizeof(hdr),
                          "{\"job_id\":%llu,\"phase\":\"%s\",\"pf_done\":%d,\"pf_total\":%d,\"tok\":%d,\"tps\":%.2f,\"sec\":%.2f,\"vram_gib\":%.3f,\"text\":\"",
                          (unsigned long long)bg.job_id, bg.phase.c_str(), bg.pf_done, bg.pf_total,
                          bg.tok_count, bg.tps, bg.sec, eng.vram_used_gib);
            reply_http(200, std::string(hdr) + json_escape(bg.text) + "\"}");
            continue;
        }
        if (req.rfind("POST /api/start", 0) == 0) {
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();

            auto msgs = parse_messages(body_str);
            int max_tok = ModelConfig::get_int(body_str, "max_tokens", eng.max_ctx);
            bool think  = ModelConfig::get_bool(body_str, "think", false);
            double def_t = (think && eng.model.cfg.default_temp > 0.0f) ? (double)eng.model.cfg.default_temp : 0.6;
            double temp = ModelConfig::get_double(body_str, "temperature", def_t);

            uint64_t jid = next_job_id++;
            {
                std::lock_guard<std::mutex> lk(bg.state_mu);
                bg.job_id = jid;
                bg.phase = "prefill";
                bg.pf_done = 0; bg.pf_total = 0;
                bg.tok_count = 0; bg.tps = 0.0; bg.sec = 0.0;
                bg.text.clear();
                bg.cancel_req.store(false);
            }

            bg_worker = std::thread([&, msgs, max_tok, temp, think, jid]() {
                std::lock_guard<std::mutex> glk(gpu_mu);
                auto t_all = std::chrono::steady_clock::now();
                eng.samp_temp = (float)temp;
                std::vector<int> ids = build_prompt_ids(msgs, think);
                if ((int)ids.size() >= eng.max_ctx - 128) {
                    ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (eng.max_ctx - 512)));
                }
                size_t pf_start = eng.match_prefix(ids);
                if (pf_start == 0) eng.reset();
                else printf("[OROCHI PREFIX CACHE HIT] Reused %zu/%zu cached KV+DeltaNet tokens (0s re-prefill!)\n", pf_start, ids.size());
                fflush(stdout);
                {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.pf_total = (int)ids.size();
                    bg.pf_done = (int)pf_start;
                }
                size_t pf_new = (ids.size() > pf_start + 1) ? (ids.size() - 1 - pf_start) : 0;
                bool do_probe = (eng.dual_brain_active && !eng.gpu_s2_active && !eng.pcie_cold_active && pf_new >= 64 && (!eng.prompt_recycled_once || pf_start == 0));
                int p_target = (pf_new >= 256) ? 24 : 12;
                if (const char* pt = std::getenv("OROCHI_PROBE_TOKS")) p_target = std::max(4, std::atoi(pt));
                size_t p_stride = do_probe ? std::max<size_t>(1, pf_new / (size_t)p_target) : 1;
                if (do_probe) eng.begin_prompt_probe();
                if (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe) {
                    size_t pf_end = ids.size() - 1;
                    size_t batch_end = eng.kv_vault.active
                        ? ((pf_end > pf_start + 64) ? (pf_end - 64) : (eng.kv_vault.has_vault_pages() ? pf_start : pf_end))
                        : pf_end;
                    size_t i = pf_start;
                    while (i < batch_end && !bg.cancel_req.load()) {
                        if (do_probe && ((i - pf_start) % std::max<size_t>(1, p_stride) < 8) && eng.prompt_hm_toks < p_target) {
                            eng.probe_prompt_hm = true; eng.step(ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                            i++;
                        } else {
                            int bs = (int)std::min<size_t>(DenseVulkanEngine::MAX_SPEC_B, batch_end - i);
                            if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&ids[i], bs, (int)i);
                            else                      eng.verify_batch(&ids[i], bs, (int)i, true, nullptr);
                            i += (size_t)bs;
                        }
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.pf_done = (int)i;
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    }
                    if (!bg.cancel_req.load() && i < pf_end) {
                        if (eng.kv_vault.has_vault_pages()) {
                            for (; i < pf_end && !bg.cancel_req.load(); ++i) {
                                eng.step(ids[i], (int)i, true);
                                if (((i + 1) & 7u) == 0u || i + 1 == pf_end) {
                                    std::lock_guard<std::mutex> lk(bg.state_mu);
                                    bg.pf_done = (int)(i + 1);
                                    bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                                }
                            }
                            eng.kv_vault.fresh_decode_tokens = 0u;
                            eng.kv_vault.decode_ticks_since_recall = 0u;
                        } else {
                            while (i < pf_end && !bg.cancel_req.load()) {
                                int bs = (int)std::min<size_t>(DenseVulkanEngine::MAX_SPEC_B, pf_end - i);
                                if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&ids[i], bs, (int)i);
                                else                      eng.verify_batch(&ids[i], bs, (int)i, true, nullptr);
                                i += (size_t)bs;
                                std::lock_guard<std::mutex> lk(bg.state_mu);
                                bg.pf_done = (int)i;
                                bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                            }
                        }
                    }
                } else {
                    for (size_t i = pf_start; i + 1 < ids.size(); ++i) {
                        if (bg.cancel_req.load()) break;
                        if (do_probe && (i % p_stride == 0) && eng.prompt_hm_toks < p_target) {
                            eng.probe_prompt_hm = true; eng.step(ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                        } else {
                            eng.step(ids[i], (int)i, true);
                        }
                        if (((i + 1) & 15u) == 0u || i + 2 == ids.size()) {
                            std::lock_guard<std::mutex> lk(bg.state_mu);
                            bg.pf_done = (int)(i + 1);
                            bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                        }
                    }
                }
                if (do_probe && !bg.cancel_req.load()) eng.maybe_recycle_from_probe();
                if (bg.cancel_req.load()) {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.phase = "stopped"; return;
                }
                int nxt = 0;
                if (eng.dual_brain_active && eng.spec_k > 0) {
                    int last_id = ids.back();
                    eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
                } else {
                    nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
                }
                auto t_dec = std::chrono::steady_clock::now();
                int n_gen = 0;

                {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.phase = "stream";
                    bg.pf_done = (int)ids.size();
                }
                int pos_cur = (int)ids.size();
                if (eng.dual_brain_active && eng.spec_k > 0) {
                    std::vector<int> emitted;
                    bool stop_hit = false;
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && !bg.cancel_req.load() && !stop_hit) {
                        if (is_eos(eng.model.cfg, nxt)) break;
                        {
                            std::string piece = tok.decode_token(nxt);
                            n_gen++;
                            double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec).count());
                            std::lock_guard<std::mutex> lk(bg.state_mu);
                            bg.text += piece;
                            bg.tok_count = n_gen;
                            bg.tps = (double)n_gen / dt;
                            bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                        }
                        if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2 || bg.cancel_req.load()) break;
                        eng.step_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
                        pos_cur += (int)emitted.size();
                        for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                            int t_em = emitted[ei];
                            if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                            std::string piece = tok.decode_token(t_em);
                            n_gen++;
                            double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec).count());
                            std::lock_guard<std::mutex> lk(bg.state_mu);
                            bg.text += piece;
                            bg.tok_count = n_gen;
                            bg.tps = (double)n_gen / dt;
                            bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                            if (n_gen >= max_tok) { stop_hit = true; break; }
                        }
                        nxt = emitted.back();
                    }
                } else {
                    for (int k = 0; k < max_tok && pos_cur < eng.max_ctx - 1; ++k) {
                        if (bg.cancel_req.load()) break;
                        if (is_eos(eng.model.cfg, nxt)) break;
                        std::string piece = tok.decode_token(nxt);
                        n_gen++;
                        double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec).count());
                        {
                            std::lock_guard<std::mutex> lk(bg.state_mu);
                            bg.text += piece;
                            bg.tok_count = n_gen;
                            bg.tps = (double)n_gen / dt;
                            bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                        }
                        nxt = eng.step(nxt, pos_cur++, false);
                    }
                }
                {
                    std::string final_gen;
                    {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        final_gen = bg.text;
                        bg.phase = bg.cancel_req.load() ? "stopped" : "done";
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    }
                    if (!bg.cancel_req.load() && !final_gen.empty()) {
                        cached_msgs = msgs;
                        cached_msgs.push_back({"assistant", final_gen});
                        cached_tok_ids = eng.kv_tok_ids;
                    } else {
                        cached_msgs.clear();
                        cached_tok_ids.clear();
                    }
                }
                eng.promote_hot_experts(2);
            });

            char resp[64];
            std::snprintf(resp, sizeof(resp), "{\"job_id\":%llu}", (unsigned long long)jid);
            reply_http(200, resp);
            continue;
        }

        if (req.rfind("POST /v1/chat/completions", 0) == 0 && hdr_end != std::string::npos) {
            std::string body = body_str;
            auto msgs = parse_messages(body);
            if (msgs.empty()) {
                std::string prompt;
                size_t cp = body.rfind("\"content\"");
                if (cp != std::string::npos) {
                    size_t q = body.find('"', body.find(':', cp) + 1);
                    if (q != std::string::npos) BpeTokenizer::parse_json_str(body, q, prompt);
                }
                msgs.push_back({"user", prompt});
            }
            int max_tok = ModelConfig::get_int(body, "max_tokens", eng.max_ctx);
            double temp = ModelConfig::get_double(body, "temperature", 0.2);
            bool stream = ModelConfig::get_bool(body, "stream", false);
            bool think  = ModelConfig::get_bool(body, "think", false) || ModelConfig::get_bool(body, "enable_thinking", false);

            std::lock_guard<std::mutex> lk(gpu_mu);
            eng.samp_temp = (float)temp;
            std::vector<int> ids = build_prompt_ids(msgs, think);
            if ((int)ids.size() >= eng.max_ctx - 64) {
                ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (eng.max_ctx - 256)));
            }
            size_t pf_start = eng.match_prefix(ids);
            if (pf_start == 0) eng.reset();
            else printf("[OROCHI PREFIX CACHE HIT] Reused %zu/%zu cached KV+DeltaNet tokens (0s re-prefill!)\n", pf_start, ids.size());
            fflush(stdout);

            auto prefill_prompt = [&](oro_sock_t sock, const std::vector<int>& tok_ids, size_t start_pos, bool& cancelled) {
                cancelled = false;
                eng.cancel_requested.store(false, std::memory_order_relaxed);
                size_t pf_new = (tok_ids.size() > start_pos + 1) ? (tok_ids.size() - 1 - start_pos) : 0;
                bool do_probe = (eng.dual_brain_active && !eng.gpu_s2_active && !eng.pcie_cold_active && pf_new >= 64 && (!eng.prompt_recycled_once || start_pos == 0));
                int p_target = (pf_new >= 256) ? 24 : 12;
                if (const char* pt = std::getenv("OROCHI_PROBE_TOKS")) p_target = std::max(4, std::atoi(pt));
                size_t p_stride = do_probe ? std::max<size_t>(1, pf_new / (size_t)p_target) : 1;
                if (do_probe) eng.begin_prompt_probe();
                if (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe) {
                    size_t pf_end = tok_ids.size() - 1;
                    // When KV-Vault is active on long prompts or multi-turn follow-ups after a flush,
                    // run the final 64 question tokens with Vault-aware step() so queries attend to Vault pages!
                    size_t batch_end = eng.kv_vault.active
                        ? ((pf_end > start_pos + 64) ? (pf_end - 64) : (eng.kv_vault.has_vault_pages() ? start_pos : pf_end))
                        : pf_end;
                    size_t i = start_pos;
                    while (i < batch_end) {
                        if (oro_client_disconnected(sock)) { cancelled = true; break; }
                        if (do_probe && ((i - start_pos) % std::max<size_t>(1, p_stride) < 8) && eng.prompt_hm_toks < p_target) {
                            eng.probe_prompt_hm = true; eng.step(tok_ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                            i++;
                        } else {
                            int bs = (int)std::min<size_t>(DenseVulkanEngine::MAX_SPEC_B, batch_end - i);
                            if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&tok_ids[i], bs, (int)i);
                            else                      eng.verify_batch(&tok_ids[i], bs, (int)i, true, nullptr);
                            i += (size_t)bs;
                        }
                    }
                    if (!cancelled && i < pf_end) {
                        if (eng.kv_vault.has_vault_pages()) {
                            // Step the final question tokens with exact AVX2 Top-K Vault recall active!
                            for (; i < pf_end; ++i) {
                                if ((i & 7u) == 0u && oro_client_disconnected(sock)) { cancelled = true; break; }
                                eng.step(tok_ids[i], (int)i, true);
                            }
                            eng.kv_vault.fresh_decode_tokens = 0u;
                            eng.kv_vault.decode_ticks_since_recall = 0u;
                        } else {
                            while (i < pf_end) {
                                if (oro_client_disconnected(sock)) { cancelled = true; break; }
                                int bs = (int)std::min<size_t>(DenseVulkanEngine::MAX_SPEC_B, pf_end - i);
                                if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&tok_ids[i], bs, (int)i);
                                else                      eng.verify_batch(&tok_ids[i], bs, (int)i, true, nullptr);
                                i += (size_t)bs;
                            }
                        }
                    }
                } else {
                    for (size_t i = start_pos; i + 1 < tok_ids.size(); ++i) {
                        if ((i & 15u) == 0u && oro_client_disconnected(sock)) { cancelled = true; break; }
                        if (do_probe && (i % p_stride == 0) && eng.prompt_hm_toks < p_target) {
                            eng.probe_prompt_hm = true; eng.step(tok_ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                        } else { eng.step(tok_ids[i], (int)i, true); }
                    }
                }
                if (cancelled) {
                    printf("[OROCHI CANCEL] Client disconnected mid-prefill — releasing GPU cleanly!\n");
                    fflush(stdout);
                    eng.reset();
                    cached_msgs.clear();
                    cached_tok_ids.clear();
                    return;
                }
                if (do_probe) eng.maybe_recycle_from_probe();
            };

            if (stream) {
                std::string sh = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                 "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                if (!send_all(cli, sh.data(), sh.size())) { oro_close_sock(cli); continue; }
                bool alive = true;
                bool cancelled = false;
                auto t_pf0 = std::chrono::steady_clock::now();
                prefill_prompt(cli, ids, pf_start, cancelled);
                if (cancelled) { oro_close_sock(cli); continue; }
                int nxt = 0;
                if (eng.dual_brain_active && eng.spec_k > 0) {
                    int last_id = ids.back();
                    eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
                } else {
                    nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
                }
                auto t0 = std::chrono::steady_clock::now();
                double pf_ms = std::chrono::duration<double, std::milli>(t0 - t_pf0).count();
                int n_gen = 0;
                std::string final_gen;
                auto send_tok_chunk = [&](int tid) -> bool {
                    std::string piece = tok.decode_token(tid);
                    final_gen += piece;
                    n_gen++;
                    double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    char tail[256];
                    std::snprintf(tail, sizeof(tail),
                                  "\"},\"finish_reason\":null}],\"orochi_tps\":%.2f,\"orochi_tok\":%d,\"orochi_vram_gib\":%.3f,\"orochi_cached_tokens\":%zu,\"orochi_prompt_tokens\":%zu,\"orochi_prefill_ms\":%.1f}\n\n",
                                  (double)n_gen / dt, n_gen, eng.vram_used_gib, pf_start, ids.size(), pf_ms);
                    std::string ev = "data: {\"id\":\"chatcmpl-orochi\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                                   + json_escape(piece) + tail;
                    return send_all(cli, ev.data(), ev.size());
                };
                int pos_cur = (int)ids.size();
                if (eng.dual_brain_active && eng.spec_k > 0) {
                    std::vector<int> emitted;
                    bool stop_hit = false;
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && alive && !stop_hit) {
                        if (is_eos(eng.model.cfg, nxt)) break;
                        if (!send_tok_chunk(nxt)) { alive = false; break; }
                        if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2) break;
                        eng.step_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
                        pos_cur += (int)emitted.size();
                        for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                            int t_em = emitted[ei];
                            if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                            if (!send_tok_chunk(t_em)) { alive = false; stop_hit = true; break; }
                            if (n_gen >= max_tok) { stop_hit = true; break; }
                        }
                        nxt = emitted.back();
                    }
                } else {
                    for (int k = 0; k < max_tok && pos_cur < eng.max_ctx - 1; ++k) {
                        if (is_eos(eng.model.cfg, nxt)) break;
                        if (!send_tok_chunk(nxt)) { alive = false; break; }
                        nxt = eng.step(nxt, pos_cur++, false);
                    }
                }
                if (alive) {
                    double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    char fin[384];
                    std::snprintf(fin, sizeof(fin),
                                  "data: {\"id\":\"chatcmpl-orochi\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d},\"orochi_cached_tokens\":%zu,\"orochi_prefill_ms\":%.1f,\"orochi_tps\":%.2f,\"orochi_vram_gib\":%.3f}\n\ndata: [DONE]\n\n",
                                  ids.size(), n_gen, pf_start, pf_ms, (double)n_gen / dt, eng.vram_used_gib);
                    send_all(cli, fin, std::strlen(fin));
                }
                oro_close_sock(cli);
                if (alive && !final_gen.empty()) {
                    cached_msgs = msgs;
                    cached_msgs.push_back({"assistant", final_gen});
                    cached_tok_ids = eng.kv_tok_ids;
                } else {
                    cached_msgs.clear();
                    cached_tok_ids.clear();
                }
                eng.promote_hot_experts(2);
                continue;
            }

                bool cancelled = false;
                auto t_pf0 = std::chrono::steady_clock::now();
                prefill_prompt(cli, ids, pf_start, cancelled);
                if (cancelled) { oro_close_sock(cli); continue; }
            int nxt = 0;
            if (eng.dual_brain_active && eng.spec_k > 0) {
                int last_id = ids.back();
                eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
            } else {
                nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
            }
            std::vector<int> gen;
            auto t0 = std::chrono::steady_clock::now();
            if (eng.dual_brain_active && eng.spec_k > 0) {
                std::vector<int> emitted;
                int pos_cur = (int)ids.size();
                bool stop_hit = false;
                while ((int)gen.size() < max_tok && pos_cur < eng.max_ctx - 1 && !stop_hit) {
                    if (is_eos(eng.model.cfg, nxt)) break;
                    gen.push_back(nxt);
                    if ((int)gen.size() >= max_tok || pos_cur >= eng.max_ctx - 2) break;
                    eng.step_speculative(nxt, pos_cur, max_tok - (int)gen.size() + 1, emitted);
                    pos_cur += (int)emitted.size();
                    for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                        int t_em = emitted[ei];
                        if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                        gen.push_back(t_em);
                        if ((int)gen.size() >= max_tok) { stop_hit = true; break; }
                    }
                    nxt = emitted.back();
                }
            } else {
                for (int k = 0; k < max_tok && (int)(ids.size() + k) < eng.max_ctx - 1; ++k) {
                    if (is_eos(eng.model.cfg, nxt)) break;
                    gen.push_back(nxt);
                    nxt = eng.step(nxt, (int)ids.size() + k, false);
                }
            }
            double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            double pf_ms = std::chrono::duration<double, std::milli>(t0 - t_pf0).count();
            std::string text = tok.decode(gen);
            char meta[384];
            std::snprintf(meta, sizeof(meta), ",\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu},\"orochi_cached_tokens\":%zu,\"orochi_prefill_ms\":%.1f,\"orochi_tps\":%.2f,\"orochi_vram_gib\":%.3f}",
                          ids.size(), gen.size(), pf_start, pf_ms, (double)gen.size() / dt, eng.vram_used_gib);
            std::string resp = "{\"id\":\"chatcmpl-orochi\",\"object\":\"chat.completion\",\"model\":\"" + json_escape(model_name) +
                               "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(text) +
                               "\"},\"finish_reason\":\"stop\"}]" + meta;
            reply_http(200, resp);
            if (!text.empty()) {
                cached_msgs = msgs;
                cached_msgs.push_back({"assistant", text});
                cached_tok_ids = eng.kv_tok_ids;
            } else {
                cached_msgs.clear();
                cached_tok_ids.clear();
            }
            eng.promote_hot_experts(2);
            continue;
        }
        reply_http(404, "{\"error\":\"not found\"}");
    }
}


} // namespace orochi
