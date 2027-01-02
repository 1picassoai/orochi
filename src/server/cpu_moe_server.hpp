#pragma once
// cpu_moe_server.hpp — Pure-CPU Speculative Runner + POSIX HTTP / OpenAI / Anthropic / Mobile UI Server
// ZERO Vulkan / ZERO Metal dependencies. Powers `orochi-cpu` CLI & server mode.

#include "engine/cpu_memory_preflight.hpp"
#include "engine/cpu_moe_engine.hpp"
#include "engine/cpu_moe_speculative.hpp"
#include "engine/cpu_spec_drafter_factory.hpp"
#include "engine/cpu_vocab_shortlist.hpp"
#include "engine/cpu_slot_pool.hpp"
#include "server/cpu_code_verifier.hpp"
#include "server/http_common.hpp"
#include "server/orochi_cpu_ui.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace orochi::cpu_moe {

// ============================================================================
// Small Zero-Dependency JSON Helpers (building on server/http_common.hpp)
// ============================================================================
inline std::string cpu_json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            case '\b': o += "\\b";  break;
            case '\f': o += "\\f";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    o += buf;
                } else {
                    o.push_back((char)c);
                }
        }
    }
    return o;
}

inline bool cpu_json_get_string(const std::string& body, size_t obj_brace, const char* key, std::string& out) {
    size_t p = orochi::find_json_key_in_object(body, obj_brace, key);
    if (p == std::string::npos || p >= body.size() || body[p] != '"') return false;
    return orochi::parse_json_string_at(body, p, out);
}

inline bool cpu_json_get_bool(const std::string& body, size_t obj_brace, const char* key, bool& out) {
    size_t p = orochi::find_json_key_in_object(body, obj_brace, key);
    if (p == std::string::npos || p >= body.size()) return false;
    if (body.compare(p, 4, "true") == 0)  { out = true;  return true; }
    if (body.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

inline bool cpu_json_get_double(const std::string& body, size_t obj_brace, const char* key, double& out) {
    size_t p = orochi::find_json_key_in_object(body, obj_brace, key);
    if (p == std::string::npos || p >= body.size()) return false;
    char* end = nullptr;
    double v = std::strtod(body.c_str() + p, &end);
    if (!end || end == body.c_str() + p || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool cpu_json_get_int(const std::string& body, size_t obj_brace, const char* key, int& out) {
    double v = 0.0;
    if (!cpu_json_get_double(body, obj_brace, key, v)) return false;
    out = (int)v;
    return true;
}

// Extract text from either a JSON string or an array of content blocks ({"type":"text","text":"..."})
inline std::string cpu_json_extract_content(const std::string& body, size_t val_pos) {
    const size_t n = body.size();
    if (val_pos >= n) return "";
    if (body[val_pos] == '"') {
        std::string s;
        orochi::parse_json_string_at(body, val_pos, s);
        return s;
    }
    if (body[val_pos] != '[') return "";
    std::string acc;
    size_t i = val_pos + 1;
    while (i < n) {
        i = orochi::skip_json_ws(body, i);
        if (i >= n || body[i] == ']') break;
        if (body[i] == '{') {
            size_t end = orochi::skip_json_value(body, i);
            if (end == std::string::npos) break;
            std::string piece;
            if (cpu_json_get_string(body, i, "text", piece) ||
                cpu_json_get_string(body, i, "content", piece)) {
                if (!piece.empty()) {
                    if (!acc.empty()) acc.push_back('\n');
                    acc += piece;
                }
            }
            i = end;
        } else if (body[i] == '"') {
            std::string piece;
            size_t end = orochi::skip_json_string(body, i);
            if (end == std::string::npos) break;
            if (orochi::parse_json_string_at(body, i, piece) && !piece.empty()) {
                if (!acc.empty()) acc.push_back('\n');
                acc += piece;
            }
            i = end;
        } else {
            i = orochi::skip_json_value(body, i);
            if (i == std::string::npos) break;
        }
        i = orochi::skip_json_ws(body, i);
        if (i < n && body[i] == ',') ++i;
    }
    return acc;
}

inline std::vector<std::pair<std::string, std::string>> cpu_json_parse_messages(const std::string& body, size_t root) {
    std::vector<std::pair<std::string, std::string>> msgs;
    size_t mp = orochi::find_json_key_in_object(body, root, "messages");
    if (mp == std::string::npos || mp >= body.size() || body[mp] != '[') return msgs;
    const size_t n = body.size();
    size_t i = mp + 1;
    while (i < n) {
        i = orochi::skip_json_ws(body, i);
        if (i >= n || body[i] == ']') break;
        if (body[i] == '{') {
            size_t end = orochi::skip_json_value(body, i);
            if (end == std::string::npos) break;
            std::string role = "user";
            cpu_json_get_string(body, i, "role", role);
            size_t cp = orochi::find_json_key_in_object(body, i, "content");
            std::string content = (cp != std::string::npos) ? cpu_json_extract_content(body, cp) : "";
            msgs.push_back({std::move(role), std::move(content)});
            i = end;
        } else {
            i = orochi::skip_json_value(body, i);
            if (i == std::string::npos) break;
        }
        i = orochi::skip_json_ws(body, i);
        if (i < n && body[i] == ',') ++i;
    }
    return msgs;
}

inline std::vector<std::string> cpu_json_parse_stops(const std::string& body, size_t root, const char* key) {
    std::vector<std::string> stops;
    size_t p = orochi::find_json_key_in_object(body, root, key);
    if (p == std::string::npos || p >= body.size()) return stops;
    if (body[p] == '"') {
        std::string s;
        if (orochi::parse_json_string_at(body, p, s) && !s.empty()) stops.push_back(std::move(s));
        return stops;
    }
    if (body[p] != '[') return stops;
    const size_t n = body.size();
    size_t i = p + 1;
    while (i < n) {
        i = orochi::skip_json_ws(body, i);
        if (i >= n || body[i] == ']') break;
        if (body[i] == '"') {
            std::string s;
            size_t end = orochi::skip_json_string(body, i);
            if (end == std::string::npos) break;
            if (orochi::parse_json_string_at(body, i, s) && !s.empty()) stops.push_back(std::move(s));
            i = end;
        } else {
            i = orochi::skip_json_value(body, i);
            if (i == std::string::npos) break;
        }
        i = orochi::skip_json_ws(body, i);
        if (i < n && body[i] == ',') ++i;
    }
    return stops;
}

inline double cpu_process_rss_gib() {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &cnt) == KERN_SUCCESS) {
        return (double)info.resident_size / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(__linux__)
    std::ifstream ifs("/proc/self/statm");
    unsigned long size_p = 0, rss_p = 0;
    if (ifs >> size_p >> rss_p) {
        long ps = sysconf(_SC_PAGESIZE);
        if (ps > 0) return (double)rss_p * (double)ps / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
#else
    return 0.0;
#endif
}

// ============================================================================
// Registered Model Descriptor (for /api/models & /api/switch)
// ============================================================================
struct RegisteredModel {
    std::string name;
    std::string path;
    std::string draft_path;
    double size_gb = 0.0;
};

inline double file_or_shards_size_gb(const std::string& path) {
    return static_cast<double>(MemoryPreflightGuard::measure_artifact_bytes(path)) /
           (1024.0 * 1024.0 * 1024.0);
}

// ============================================================================
// Unified Speculative Session (Trunk MoE + Injected ISpecDrafter via Factory)
//   Both CLI (`generate()`) and HTTP (`CpuMoeHttpServer`) execute through the
//   exact same `CpuContinuousBatchScheduler` + `ISpecDrafter` path!
// ============================================================================
class CpuSpeculativeSession {
public:
    CpuMoeEngine target;
    ActiveVocabShortlist self_shortlist_;
    std::unique_ptr<ISpecDrafter> drafter;
    std::unique_ptr<ICodeVerifier> code_verifier;

    bool spec_enabled = true;
    int  draft_k = 5;
    int  n_threads = 8;
    int  max_ctx = 262144;
    int  max_slots = 4;
    bool repack_dense = false;
    CpuRuntimeConfig runtime_config{};

    std::string active_name;
    std::string active_path;
    std::string active_draft_path;

    // Live telemetry (read by CLI / tests without locking engine)
    std::atomic<double>   last_tps{0.0};
    std::atomic<double>   last_ttft_ms{0.0};
    std::atomic<double>   last_spec_avg{1.0};
    std::atomic<uint64_t> last_kv_hot_tokens{0};
    std::atomic<uint64_t> last_kv_cold_tokens{0};
    std::atomic<double>   last_kv_mb{0.0};
    std::atomic<double>   last_kv_comp_ratio{1.0};
    std::atomic<bool>     generating{false};
    std::atomic<bool>     cancel_flag{false};

    ~CpuSpeculativeSession() {
        stop_cli_scheduler();
    }

    void publish_kv_stats() {
        if (cli_scheduler_) {
            const auto& tel = cli_scheduler_->telemetry;
            last_kv_hot_tokens.store(tel.last_kv_hot_tokens.load(std::memory_order_relaxed), std::memory_order_relaxed);
            last_kv_cold_tokens.store(tel.last_kv_cold_tokens.load(std::memory_order_relaxed), std::memory_order_relaxed);
            last_kv_mb.store(tel.last_kv_mb.load(std::memory_order_relaxed), std::memory_order_relaxed);
            last_kv_comp_ratio.store(tel.last_kv_comp_ratio.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return;
        }
        if (!target.is_loaded()) {
            last_kv_hot_tokens.store(0, std::memory_order_relaxed);
            last_kv_cold_tokens.store(0, std::memory_order_relaxed);
            last_kv_mb.store(0.0, std::memory_order_relaxed);
            last_kv_comp_ratio.store(1.0, std::memory_order_relaxed);
            return;
        }
        KvTierStats st = target.kv_stats();
        uint64_t total_actual = st.actual_bytes;
        uint64_t total_fp16   = st.fp16_equiv_bytes;
        if (drafter) {
            KvTierStats dst = drafter->kv_stats();
            total_actual += dst.actual_bytes;
            total_fp16   += dst.fp16_equiv_bytes;
        }
        const double ratio = (total_actual > 0 && total_fp16 > 0)
                           ? ((double)total_fp16 / (double)total_actual) : 1.0;
        last_kv_hot_tokens.store(st.hot_tokens, std::memory_order_relaxed);
        last_kv_cold_tokens.store(st.cold_tokens, std::memory_order_relaxed);
        last_kv_mb.store((double)total_actual / (1024.0 * 1024.0), std::memory_order_relaxed);
        last_kv_comp_ratio.store(ratio, std::memory_order_relaxed);
    }

    std::string spec_mode_str() const {
        if (!spec_enabled) return "off";
        return drafter ? std::string(drafter->mode_name()) : std::string("ngram");
    }

    bool load_models(const std::string& model_path,
                     const std::string& draft_path = "",
                     const std::string& friendly_name = "") {
        stop_cli_scheduler();
        drafter.reset();
        target.set_aux_hidden_layers({});

        CpuRuntimeConfig load_cfg = runtime_config;
        load_cfg.n_threads    = n_threads;
        load_cfg.max_ctx      = max_ctx;
        load_cfg.draft_k      = draft_k;
        load_cfg.spec_enabled = spec_enabled;
        load_cfg.repack_4row  = load_cfg.repack_4row || repack_dense;

        if (!target.load(model_path, load_cfg)) {
            return false;
        }
        active_path = model_path;
        active_name = !friendly_name.empty() ? friendly_name : target.model_name();
        active_draft_path.clear();

        // Universal geometry-based speculative tuning for heavy sparse MoEs (E>=64, top_k>=4, I>=1024):
        // Avoids extra DDR5 expert activations from over-speculating K=4..8 unless explicitly overridden!
        const auto& mcfg = target.config();
        const int exp_ff = mcfg.n_ff_exp;
        if (CpuRuntimeConfig::is_heavy_sparse_moe(mcfg.n_expert, mcfg.n_expert_used, exp_ff)) {
            if (!load_cfg.draft_k_explicit && !load_cfg.spec_head_max_k_from_env) {
                draft_k = 2;
                load_cfg.draft_k = 2;
            }
            if (!load_cfg.spec_head_max_k_from_env) {
                load_cfg.spec_head_max_k = load_cfg.draft_k;
            }
            if (!load_cfg.draft_k_max_from_env && !load_cfg.draft_k_explicit) {
                load_cfg.spec_tuning.draft_k_max = load_cfg.draft_k;
            }
            if (!load_cfg.prefer_ngram_from_env) {
                load_cfg.spec_tuning.prefer_ngram_match_len = std::max(6, load_cfg.spec_tuning.prefer_ngram_match_len);
            }
            runtime_config.draft_k = load_cfg.draft_k;
            runtime_config.spec_head_max_k = load_cfg.spec_head_max_k;
            runtime_config.spec_tuning = load_cfg.spec_tuning;
        }

        self_shortlist_.build(target.tokenizer(), 32768, target.vocab_size());
        drafter = SpecDrafterFactory::create(target, &self_shortlist_, draft_path, load_cfg, &active_draft_path);
        last_spec_avg.store(1.0);
        publish_kv_stats();
        return true;
    }

    void reset_state() {
        if (cli_scheduler_) {
            cli_scheduler_->pause_and_drain(/*cancel_active=*/true);
            cli_scheduler_->slot_pool().reset_slots(/*include_in_use=*/true);
            if (drafter) drafter->reset();
            cli_scheduler_->resume();
        } else {
            if (target.is_loaded()) target.reset_state();
            if (drafter) drafter->reset();
        }
        last_spec_avg.store(1.0);
        publish_kv_stats();
    }

    std::string format_messages(const std::vector<std::pair<std::string, std::string>>& msgs,
                                bool enable_thinking = false) const {
        return target.format_messages(msgs, enable_thinking);
    }

    // Unified single-path execution through persistent 1-slot CpuContinuousBatchScheduler
    // (shares 100% identical prefill, MTP, EAGLE-3, External Draft, and multi-turn prefix reuse with HTTP!)
    GenerationResult generate(const std::string& formatted_prompt,
                              int max_tokens,
                              float temp,
                              float top_p,
                              int top_k,
                              const std::vector<std::string>& stop_seqs,
                              const std::function<bool(const std::string&, int)>& on_piece,
                              std::vector<int32_t>* out_token_ids = nullptr,
                              const std::function<bool(int, int)>& on_prefill_progress = nullptr) {
        GenerationResult res;
        if (!target.is_loaded() || max_tokens <= 0) return res;

        ensure_cli_scheduler();
        cancel_flag.store(false, std::memory_order_release);
        generating.store(true, std::memory_order_release);

        res = cli_scheduler_->run_request(
            formatted_prompt, max_tokens, temp, top_p, top_k, stop_seqs,
            on_piece, out_token_ids, on_prefill_progress,
            [this]() -> bool { return cancel_flag.load(std::memory_order_acquire); });

        last_ttft_ms.store(res.ttft_ms, std::memory_order_relaxed);
        last_tps.store(res.decode_tps, std::memory_order_relaxed);
        if (res.spec_stats.avg_tokens_per_step > 0.0) {
            last_spec_avg.store(res.spec_stats.avg_tokens_per_step, std::memory_order_relaxed);
        } else {
            last_spec_avg.store(1.0, std::memory_order_relaxed);
        }
        publish_kv_stats();
        generating.store(false, std::memory_order_release);
        return res;
    }

    void stop_cli_scheduler() {
        if (cli_scheduler_) {
            cli_scheduler_->stop();
            cli_scheduler_.reset();
        }
    }

    void set_code_verifier(std::unique_ptr<ICodeVerifier> v) {
        code_verifier = std::move(v);
    }

    ICodeVerifier* verifier() const {
        return code_verifier.get();
    }

    // Unified post-generation code verification + surgical auto-patch loop (reuses cli_scheduler_!)
    CodeVerifyResult verify_reply(const std::string& reply_text,
                                  const std::string& user_prompt,
                                  const orochi::PatchStatusFn& on_status = nullptr,
                                  int max_patches_override = -1) {
        CodeVerifyResult out;
        out.final_text = reply_text;
        if (!code_verifier || !code_verifier->is_enabled() || !target.is_loaded()) {
            return out;
        }
        ensure_cli_scheduler();

        std::string think_prefix, ans_only;
        split_think_prefix_cpu(reply_text, think_prefix, ans_only);

        CodeVerifyRequest vreq;
        vreq.reply_text          = ans_only;
        vreq.user_prompt         = user_prompt;
        vreq.max_patches         = (max_patches_override >= 0) ? max_patches_override : runtime_config.verify_max_patches;
        vreq.retry_temp          = runtime_config.verify_retry_temp;
        vreq.stateful_kv_history = true;
        vreq.cancel              = &cancel_flag;

        std::vector<std::pair<std::string, std::string>> verify_msgs;
        const std::string verify_sid = "cli#verify";
        auto gen_fn = [&](const std::string& patch_prompt, float override_temp, int max_patch_tok) -> std::string {
            if (cancel_flag.load(std::memory_order_acquire)) return "";
            verify_msgs.push_back({"user", patch_prompt});
            std::string pfmt = format_messages(verify_msgs, true);
            auto pres = cli_scheduler_->run_request(
                pfmt,
                std::max(64, std::min(8192, max_patch_tok + 1024)),
                std::max(0.6f, override_temp),
                0.95f,
                20,
                {},
                nullptr,
                nullptr,
                nullptr,
                [this]() -> bool { return cancel_flag.load(std::memory_order_acquire); },
                "",
                42,
                nullptr,
                verify_sid,
                /*exact_attention=*/true,
                /*max_think_tokens=*/384);
            if (pres.cancelled) return "";
            verify_msgs.push_back({"assistant", pres.text});
            std::string tp, ans;
            split_think_prefix_cpu(pres.text, tp, ans);
            return ans;
        };

        auto vres = code_verifier->verify_and_patch(vreq, gen_fn, on_status);
        if (vres.modified) {
            vres.final_text = think_prefix + vres.final_text;
        } else {
            vres.final_text = reply_text;
        }
        return vres;
    }

private:
    void ensure_cli_scheduler() {
        if (cli_scheduler_) return;
        cli_scheduler_ = std::make_unique<CpuContinuousBatchScheduler>();
        cli_scheduler_->set_runtime_config(runtime_config);
        cli_scheduler_->start(&target, drafter.get(), &spec_enabled, &draft_k, /*max_slots=*/1, &self_shortlist_);
    }

    std::unique_ptr<CpuContinuousBatchScheduler> cli_scheduler_;
};

// ============================================================================
// Pure-C++ POSIX HTTP Server for OROCHI-CPU (Mobile UI + OpenAI + Anthropic)
// Powered by True Continuous Batching (`CpuContinuousBatchScheduler`, default 4 slots)
// ============================================================================
class CpuMoeHttpServer {
public:
    CpuSpeculativeSession& session;
    std::vector<RegisteredModel> registry;
    CpuContinuousBatchScheduler scheduler;
    mutable std::shared_mutex model_rw_mu;
    std::mutex switch_mu_;
    std::atomic<bool> switching_{false};
    std::atomic<uint64_t> req_seq{0};

    struct AsyncChatJob {
        std::mutex mu;
        std::atomic<bool> cancel_req{false};
        std::string job_id;
        std::string req_id;
        std::string model_id;
        std::string content;
        std::string reasoning;
        int pf_done = 0;
        int pf_total = 0;
        std::atomic<int> pf_cached{0};
        int gen_tokens = 0;
        int first_burst_tokens = 0; // Tokens emitted in the initial <=10ms TTFT burst (e.g. first DFlash2 block)
        int reset_seq = 0;
        int verify_state = 0; // 0=idle, 1=running, 2=passed, 3=failed/partial
        std::string verify_status;
        std::string verify_json;
        bool done = false;
        bool cancelled = false;
        bool has_first_tok = false;
        std::chrono::steady_clock::time_point start_steady{};
        std::chrono::steady_clock::time_point first_tok_steady{};
        std::chrono::steady_clock::time_point last_tok_steady{};
        double ttft_ms = 0.0;
        double final_tps = 0.0;
        uint64_t created_ms = 0;
        uint64_t finished_ms = 0;
        std::string stats_json;
    };
    std::mutex jobs_mu_;
    std::unordered_map<std::string, std::shared_ptr<AsyncChatJob>> jobs_;
    std::unique_ptr<ICodeVerifier> owned_verifier_;
    ICodeVerifier* verifier_ = nullptr;

    CpuMoeHttpServer(CpuSpeculativeSession& sess,
                     std::vector<RegisteredModel> regs,
                     std::unique_ptr<ICodeVerifier> verifier = nullptr)
        : session(sess), registry(std::move(regs)), owned_verifier_(std::move(verifier)) {
        verifier_ = owned_verifier_ ? owned_verifier_.get() : session.verifier();
    }

    ~CpuMoeHttpServer() {
        scheduler.stop();
    }

    int serve(const std::string& host, int port) {
        session.stop_cli_scheduler();
        oro_sock_t srv = orochi::oro_bind_listen_socket(host, port);
        if (srv == ORO_INVALID_SOCK) {
            std::fprintf(stderr, "[OROCHI-CPU HTTP ERR] Failed to bind %s:%d\n", host.c_str(), port);
            return 1;
        }

        const int n_slots = std::clamp(session.max_slots, 1, CPU_MAX_SLOTS_HARD);
        scheduler.set_runtime_config(session.runtime_config);
        scheduler.start(&session.target, session.drafter.get(),
                        &session.spec_enabled, &session.draft_k, n_slots, &session.self_shortlist_);

        std::printf("\n====================================================================\n");
        std::printf("  OROCHI-CPU Server LIVE on http://%s:%d\n",
                    (host == "0.0.0.0" ? "127.0.0.1" : host.c_str()), port);
        std::printf("  Active Model : %s (%s)\n", session.active_name.c_str(), session.target.arch_name().c_str());
        std::printf("  Speculative  : %s (K=%d, solo fast-path)\n", session.spec_mode_str().c_str(), session.draft_k);
        std::printf("  Batch Slots  : %d concurrent slots (lazy allocation, continuous batching)\n", n_slots);
        std::printf("  KV Cache     : Lazy Paged Q4_0 Tiered (max_ctx=%d)\n", session.target.max_context());
        std::printf("  Code Verify  : %s (default=%s, max_patches=%d)\n",
                    (verifier_ && verifier_->is_enabled()) ? verifier_->strategy_name() : "disabled",
                    session.runtime_config.verify_code ? "ON" : "OFF",
                    session.runtime_config.verify_max_patches);
        std::printf("  Hardware     : %s | %d threads | 0.0 GB VRAM\n", cpu_isa_name(), session.n_threads);
        std::printf("  Endpoints    : GET /  | GET /health | GET /api/models | POST /api/switch\n");
        std::printf("                 POST /v1/chat/completions | POST /v1/messages\n");
        std::printf("                 POST /api/stop | POST /api/brain/reset\n");
        std::printf("====================================================================\n\n");
        std::fflush(stdout);

        for (;;) {
            oro_sock_t cli = ::accept(srv, nullptr, nullptr);
            if (cli == ORO_INVALID_SOCK) continue;
            int one = 1;
            setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
            std::thread([this, cli]() {
                handle_client(cli);
                ::oro_close_sock(cli);
            }).detach();
        }
        scheduler.stop();
        ::oro_close_sock(srv);
        return 0;
    }

private:
    static std::string cors_headers() {
        return "Access-Control-Allow-Origin: *\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";
    }

    static void send_response(oro_sock_t cli, const char* status, const char* content_type, const std::string& body) {
        std::string hdr = std::string("HTTP/1.1 ") + status + "\r\n" +
                          "Content-Type: " + content_type + "\r\n" +
                          "Cache-Control: no-store\r\n" +
                          cors_headers() +
                          "Content-Length: " + std::to_string(body.size()) + "\r\n" +
                          "Connection: close\r\n\r\n";
        orochi::send_all(cli, hdr.data(), hdr.size());
        if (!body.empty()) orochi::send_all(cli, body.data(), body.size());
    }

    static bool read_http_request(oro_sock_t cli, std::string& method, std::string& path, std::string& body) {
        std::string raw;
        raw.reserve(4096);
        char buf[4096];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && raw.size() < 65536) {
            auto n = ::recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            raw.append(buf, (size_t)n);
            hdr_end = raw.find("\r\n\r\n");
        }
        if (hdr_end == std::string::npos) return false;

        std::string hdr = raw.substr(0, hdr_end);
        size_t line_end = hdr.find("\r\n");
        std::string req_line = (line_end == std::string::npos) ? hdr : hdr.substr(0, line_end);
        size_t sp1 = req_line.find(' ');
        if (sp1 == std::string::npos) return false;
        size_t sp2 = req_line.find(' ', sp1 + 1);
        if (sp2 == std::string::npos) return false;
        method = req_line.substr(0, sp1);
        path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qm = path.find('?');
        if (qm != std::string::npos) path.resize(qm);

        // Parse Content-Length & Transfer-Encoding (case-insensitive)
        size_t content_len = 0;
        bool is_chunked = false;
        std::string hdr_lo = hdr;
        for (char& c : hdr_lo) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        size_t clp = hdr_lo.find("content-length:");
        if (clp != std::string::npos) {
            content_len = (size_t)std::strtoull(hdr_lo.c_str() + clp + 15, nullptr, 10);
        }
        if (hdr_lo.find("transfer-encoding:") != std::string::npos && hdr_lo.find("chunked") != std::string::npos) {
            is_chunked = true;
        }
        if (hdr_lo.find("expect:") != std::string::npos && hdr_lo.find("100-continue") != std::string::npos) {
            const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
            orochi::send_all(cli, cont, std::strlen(cont));
        }

        body = raw.substr(hdr_end + 4);
        if (is_chunked) {
            while (body.find("0\r\n\r\n") == std::string::npos && body.size() < (16ULL << 20)) {
                auto n = ::recv(cli, buf, sizeof(buf), 0);
                if (n <= 0) break;
                body.append(buf, (size_t)n);
            }
            body = orochi::decode_http_chunked_body(body);
        } else if (content_len > 0 && content_len <= (16ULL << 20)) {
            body.reserve(content_len);
            while (body.size() < content_len) {
                auto n = ::recv(cli, buf, sizeof(buf), 0);
                if (n <= 0) break;
                body.append(buf, (size_t)n);
            }
            if (body.size() > content_len) body.resize(content_len);
        }
        return true;
    }

    std::string build_health_json_unlocked() const {
        double ram_gib = cpu_process_rss_gib();
        const auto& tel = scheduler.telemetry;
        double tps     = tel.last_tps.load(std::memory_order_relaxed);
        double agg_tps = tel.aggregate_tps.load(std::memory_order_relaxed);
        double ttft    = tel.last_ttft_ms.load(std::memory_order_relaxed);
        double savg    = tel.last_spec_avg.load(std::memory_order_relaxed);
        uint64_t kv_hot  = tel.last_kv_hot_tokens.load(std::memory_order_relaxed);
        uint64_t kv_cold = tel.last_kv_cold_tokens.load(std::memory_order_relaxed);
        double kv_mb     = tel.last_kv_mb.load(std::memory_order_relaxed);
        double kv_comp   = tel.last_kv_comp_ratio.load(std::memory_order_relaxed);
        int slots_max    = tel.slots_max.load(std::memory_order_relaxed);
        int slots_active = tel.slots_active.load(std::memory_order_relaxed);
        int slots_alloc  = tel.slots_allocated.load(std::memory_order_relaxed);
        int slots_queued = tel.slots_queued.load(std::memory_order_relaxed);
        int actors_hot   = tel.actors_hot.load(std::memory_order_relaxed);
        int actors_warm  = tel.actors_warm.load(std::memory_order_relaxed);
        uint64_t act_pas = tel.actor_passivations.load(std::memory_order_relaxed);
        uint64_t act_rea = tel.actor_reactivations.load(std::memory_order_relaxed);
        uint64_t act_evi = tel.actor_evictions.load(std::memory_order_relaxed);
        uint64_t disc_tk = tel.discovered_tokens_held.load(std::memory_order_relaxed);
        const char* ev_pol = (tel.eviction_policy.load(std::memory_order_relaxed) == 1) ? "lru" : "fifo";
        int ctx_lim      = session.target.is_loaded() ? session.target.max_context() : session.max_ctx;
        bool gen = tel.generating.load(std::memory_order_relaxed);
        const bool cruise_en  = session.runtime_config.cruise_enabled;
        const bool cruise_act = cruise_en && (kv_hot > static_cast<uint64_t>(std::max(0, session.runtime_config.cruise_threshold_tokens)));
        std::ostringstream oss;
        oss << std::fixed
            << "{\"status\":\"ok\",\"ok\":true,\"ready\":" << (session.target.is_loaded() ? "true" : "false")
            << ",\"backend\":\"OROCHI-CPU\""
            << ",\"isa\":\"" << cpu_json_escape(cpu_isa_name()) << "\""
            << ",\"model\":\"" << cpu_json_escape(session.active_name) << "\""
            << ",\"active\":\"" << cpu_json_escape(session.active_name) << "\""
            << ",\"arch\":\"" << cpu_json_escape(session.target.arch_name()) << "\""
            << ",\"vram_gib\":0.0"
            << ",\"cores\":" << session.n_threads
            << std::setprecision(2)
            << ",\"ram_gib\":" << ram_gib
            << ",\"ram_gb\":" << ram_gib
            << ",\"slots_max\":" << slots_max
            << ",\"slots_active\":" << slots_active
            << ",\"slots_allocated\":" << slots_alloc
            << ",\"slots_queued\":" << slots_queued
            << ",\"actors_hot\":" << actors_hot
            << ",\"actors_warm\":" << actors_warm
            << ",\"actor_passivations\":" << static_cast<unsigned long long>(act_pas)
            << ",\"actor_reactivations\":" << static_cast<unsigned long long>(act_rea)
            << ",\"actor_evictions\":" << static_cast<unsigned long long>(act_evi)
            << ",\"discovered_tokens_held\":" << static_cast<unsigned long long>(disc_tk)
            << ",\"eviction_policy\":\"" << ev_pol << "\""
            << ",\"aggregate_tps\":" << agg_tps
            << ",\"ctx_limit\":" << ctx_lim
            << ",\"kv_hot_tokens\":" << static_cast<unsigned long long>(kv_hot)
            << ",\"kv_cold_tokens\":" << static_cast<unsigned long long>(kv_cold)
            << ",\"kv_mb\":" << kv_mb
            << ",\"kv_compression_ratio\":" << kv_comp
            << ",\"cruise_enabled\":" << (cruise_en ? "true" : "false")
            << ",\"cruise_active\":" << (cruise_act ? "true" : "false")
            << ",\"spec_mode\":\"" << cpu_json_escape(session.spec_mode_str()) << "\""
            << ",\"spec_avg\":" << savg
            << ",\"last_tps\":" << tps
            << ",\"tps\":" << tps
            << std::setprecision(1)
            << ",\"last_ttft_ms\":" << ttft
            << ",\"generating\":" << (gen ? "true" : "false")
            << ",\"verify_available\":" << ((verifier_ && verifier_->is_enabled()) ? "true" : "false")
            << ",\"verify_default\":" << (session.runtime_config.verify_code ? "true" : "false")
            << "}";
        return oss.str();
    }

    std::string build_orochi_stats_json(const std::string& model_id,
                                        const GenerationResult& res,
                                        bool include_token_counts,
                                        const std::string& verify_json = "") const {
        const auto& tel = scheduler.telemetry;
        const double ram_gib = cpu_process_rss_gib();
        const double savg = res.spec_stats.avg_tokens_per_step > 0.0 ? res.spec_stats.avg_tokens_per_step : 1.0;
        const int ctx_lim = session.target.is_loaded() ? session.target.max_context() : session.max_ctx;
        const uint64_t kv_hot = tel.last_kv_hot_tokens.load(std::memory_order_relaxed);
        const bool cruise_en  = session.runtime_config.cruise_enabled;
        const bool cruise_act = cruise_en && (kv_hot > static_cast<uint64_t>(std::max(0, session.runtime_config.cruise_threshold_tokens)));
        std::ostringstream oss;
        oss << std::fixed
            << "{\"backend\":\"OROCHI-CPU\""
            << ",\"model\":\"" << cpu_json_escape(model_id) << "\""
            << ",\"cores\":" << session.n_threads
            << std::setprecision(2)
            << ",\"ram_gib\":" << ram_gib
            << ",\"slots_max\":" << tel.slots_max.load(std::memory_order_relaxed)
            << ",\"slots_active\":" << tel.slots_active.load(std::memory_order_relaxed)
            << ",\"slot_id\":" << res.slot_id
            << ",\"aggregate_tps\":" << tel.aggregate_tps.load(std::memory_order_relaxed)
            << ",\"ctx_limit\":" << ctx_lim
            << ",\"kv_hot_tokens\":" << static_cast<unsigned long long>(kv_hot)
            << ",\"kv_cold_tokens\":" << static_cast<unsigned long long>(tel.last_kv_cold_tokens.load(std::memory_order_relaxed))
            << ",\"kv_mb\":" << tel.last_kv_mb.load(std::memory_order_relaxed)
            << ",\"kv_compression_ratio\":" << tel.last_kv_comp_ratio.load(std::memory_order_relaxed)
            << ",\"cruise_enabled\":" << (cruise_en ? "true" : "false")
            << ",\"cruise_active\":" << (cruise_act ? "true" : "false")
            << ",\"tps\":" << res.decode_tps
            << std::setprecision(1)
            << ",\"ttft_ms\":" << res.ttft_ms
            << std::setprecision(2)
            << ",\"prefill_tps\":" << res.prefill_tps
            << ",\"spec_mode\":\"" << cpu_json_escape(session.spec_mode_str()) << "\""
            << ",\"spec_avg\":" << savg
            << std::setprecision(4)
            << ",\"acceptance_rate\":" << res.spec_stats.acceptance_rate;
        if (include_token_counts) {
            oss << ",\"prompt_tokens\":" << res.prompt_tokens
                << ",\"cached_prompt_tokens\":" << res.cached_prompt_tokens
                << ",\"completion_tokens\":" << res.generated_tokens;
        }
        if (!verify_json.empty()) {
            oss << ",\"verify\":" << verify_json;
        }
        oss << "}";
        return oss.str();
    }

    void cancel_async_jobs(const std::string& req_id = "") {
        std::lock_guard<std::mutex> lk(jobs_mu_);
        for (auto& kv : jobs_) {
            if (!kv.second) continue;
            if (req_id.empty() || kv.second->req_id == req_id) {
                kv.second->cancel_req.store(true, std::memory_order_release);
            }
        }
    }

    CodeVerifyResult run_server_verify(
        const std::string& reply_text,
        const std::string& user_prompt,
        const std::string& req_id,
        uint64_t seq_num,
        int max_patches_override,
        const std::atomic<bool>* cancel_ptr,
        const std::function<bool()>& is_disconnected,
        const orochi::PatchStatusFn& on_status)
    {
        CodeVerifyResult out;
        out.final_text = reply_text;
        if (!verifier_ || !verifier_->is_enabled()) return out;

        std::string think_prefix, ans_only;
        split_think_prefix_cpu(reply_text, think_prefix, ans_only);

        std::atomic<bool> local_cancel{false};
        auto check_cancelled = [&]() -> bool {
            if (local_cancel.load(std::memory_order_acquire)) return true;
            if (cancel_ptr && cancel_ptr->load(std::memory_order_acquire)) {
                local_cancel.store(true, std::memory_order_release);
                return true;
            }
            if (switching_.load(std::memory_order_acquire)) {
                local_cancel.store(true, std::memory_order_release);
                return true;
            }
            if (is_disconnected && is_disconnected()) {
                local_cancel.store(true, std::memory_order_release);
                return true;
            }
            return false;
        };

        CodeVerifyRequest vreq;
        vreq.reply_text          = ans_only;
        vreq.user_prompt         = user_prompt;
        vreq.max_patches         = (max_patches_override >= 0) ? max_patches_override : session.runtime_config.verify_max_patches;
        vreq.retry_temp          = session.runtime_config.verify_retry_temp;
        vreq.stateful_kv_history = true;
        vreq.cancel              = cancel_ptr ? cancel_ptr : &local_cancel;

        int patch_turn = 0;
        std::vector<std::pair<std::string, std::string>> verify_msgs;
        const std::string verify_sid = (req_id.empty() ? ("v-" + std::to_string(seq_num)) : req_id) + "#verify";
        auto gen_fn = [&](const std::string& patch_prompt, float override_temp, int max_patch_tok) -> std::string {
            if (check_cancelled()) return "";
            ++patch_turn;
            verify_msgs.push_back({"user", patch_prompt});
            std::string pfmt = session.format_messages(verify_msgs, true);
            int patch_tok_cnt = 0;
            bool patch_in_think = true;
            auto on_patch_piece = [&](const std::string& piece, int /*tid*/) -> bool {
                if (check_cancelled()) return false;
                if (piece.find("</think>") != std::string::npos || piece == "<channel|>") patch_in_think = false;
                ++patch_tok_cnt;
                if (on_status && (patch_tok_cnt == 1 || (patch_tok_cnt % 24) == 0)) {
                    on_status(std::string(patch_in_think ? "Analyzing fix (attempt " : "Writing patch (attempt ") +
                              std::to_string(patch_turn) + " · " + std::to_string(patch_tok_cnt) + " tok)...");
                }
                return true;
            };
            auto on_patch_pf = [&](int done, int total) -> bool {
                if (check_cancelled()) return false;
                if (on_status && total > 0 && (done == total || (done % 256) == 0)) {
                    on_status("Reading code + errors (attempt " + std::to_string(patch_turn) +
                              " · " + std::to_string(done) + "/" + std::to_string(total) + " tok)...");
                }
                return true;
            };
            auto pres = scheduler.run_request(
                pfmt,
                std::max(64, std::min(8192, max_patch_tok + 1024)),
                std::max(0.6f, override_temp),
                0.95f,
                20,
                {},
                on_patch_piece,
                nullptr,
                on_patch_pf,
                check_cancelled,
                req_id,
                (uint32_t)(1000u + seq_num * 16u + (uint64_t)patch_turn),
                nullptr,
                verify_sid,
                /*exact_attention=*/true,
                /*max_think_tokens=*/384);
            if (pres.cancelled) {
                local_cancel.store(true, std::memory_order_release);
                return "";
            }
            std::printf("[OROCHI-CPU VERIFY-TURN] attempt=%d cached_kv=%d/%d tok gen=%d tok tps=%.1f ttft=%.0fms\n",
                        patch_turn, pres.cached_prompt_tokens, pres.prompt_tokens,
                        pres.generated_tokens, pres.decode_tps, pres.ttft_ms);
            std::fflush(stdout);
            verify_msgs.push_back({"assistant", pres.text});
            std::string tp, ans;
            split_think_prefix_cpu(pres.text, tp, ans);
            return ans;
        };

        auto vres = verifier_->verify_and_patch(vreq, gen_fn, on_status);
        if (vres.modified) {
            vres.final_text = think_prefix + vres.final_text;
        } else {
            vres.final_text = reply_text;
        }
        if (vres.stats.ran) {
            std::printf("[OROCHI-CPU VERIFY] engine=%s ok=%d compiled=%d attempts=%d patches=%d repeats=%d rollbacks=%d best=%d wall=%.0fms | %s\n",
                        vres.stats.engine.c_str(),
                        vres.stats.tests_ok ? 1 : 0,
                        vres.stats.compiled_ok ? 1 : 0,
                        vres.stats.compile_attempts,
                        vres.stats.patches_applied,
                        vres.stats.repeat_loops_caught,
                        vres.stats.rollbacks,
                        vres.stats.restored_best ? 1 : 0,
                        vres.stats.wall_ms,
                        vres.stats.badge.c_str());
            std::fflush(stdout);
        }
        return vres;
    }

    std::string build_health_json() {
        std::shared_lock<std::shared_mutex> rlk(model_rw_mu);
        return build_health_json_unlocked();
    }

    std::string build_api_models_json() {
        std::shared_lock<std::shared_mutex> rlk(model_rw_mu);
        double ram_gib = cpu_process_rss_gib();
        const auto& tel = scheduler.telemetry;
        std::ostringstream oss;
        oss << "{\"active\":\"" << cpu_json_escape(session.active_name)
            << "\",\"model\":\"" << cpu_json_escape(session.active_name)
            << "\",\"cores\":" << session.n_threads
            << ",\"ram_gib\":" << ram_gib
            << ",\"slots_max\":" << tel.slots_max.load(std::memory_order_relaxed)
            << ",\"slots_active\":" << tel.slots_active.load(std::memory_order_relaxed)
            << ",\"aggregate_tps\":" << tel.aggregate_tps.load(std::memory_order_relaxed)
            << ",\"spec_avg\":" << tel.last_spec_avg.load(std::memory_order_relaxed)
            << ",\"models\":[";
        for (size_t i = 0; i < registry.size(); ++i) {
            const auto& m = registry[i];
            if (i > 0) oss << ",";
            bool is_act = (m.name == session.active_name);
            oss << "{\"id\":\"" << cpu_json_escape(m.name)
                << "\",\"name\":\"" << cpu_json_escape(m.name)
                << "\",\"path\":\"" << cpu_json_escape(m.path)
                << "\",\"size_gb\":" << m.size_gb
                << ",\"active\":" << (is_act ? "true" : "false")
                << ",\"has_draft\":" << (!m.draft_path.empty() ? "true" : "false")
                << ",\"draft\":\"" << cpu_json_escape(m.draft_path) << "\"}";
        }
        oss << "]}";
        return oss.str();
    }

    std::string build_v1_models_json() {
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < registry.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "{\"id\":\"" << cpu_json_escape(registry[i].name)
                << "\",\"object\":\"model\",\"owned_by\":\"orochi-cpu\"}";
        }
        oss << "]}";
        return oss.str();
    }

    void handle_switch(oro_sock_t cli, const std::string& body) {
        size_t root = orochi::skip_json_ws(body, 0);
        std::string req_model;
        if (root >= body.size() || body[root] != '{' || !cpu_json_get_string(body, root, "model", req_model) || req_model.empty()) {
            send_response(cli, "400 Bad Request", "application/json", "{\"ok\":false,\"error\":\"Missing model field\"}");
            return;
        }
        const RegisteredModel* found = nullptr;
        for (const auto& m : registry) {
            if (m.name == req_model) { found = &m; break; }
        }
        if (!found) {
            send_response(cli, "404 Not Found", "application/json", "{\"ok\":false,\"error\":\"Model not registered\"}");
            return;
        }
        std::string health_resp;
        bool loaded_ok = false;
        {
            std::lock_guard<std::mutex> sw_lk(switch_mu_);
            switching_.store(true, std::memory_order_release);
            // Abort in-flight jobs WITHOUT pausing scheduler so readers release model_rw_mu promptly!
            cancel_async_jobs("");
            scheduler.cancel_request("", -1);
            {
                std::unique_lock<std::shared_mutex> wlk(model_rw_mu);
                scheduler.pause_and_drain(/*cancel_active=*/true);
                scheduler.set_drafter_paused(nullptr);
                scheduler.slot_pool().clear();
                loaded_ok = session.load_models(found->path, found->draft_path, found->name);
                if (loaded_ok) {
                    scheduler.set_drafter_paused(session.drafter.get());
                    scheduler.reinit_pool_paused(session.max_slots);
                    health_resp = build_health_json_unlocked();
                }
                scheduler.resume();
            }
            switching_.store(false, std::memory_order_release);
        }
        if (!loaded_ok) {
            send_response(cli, "500 Internal Server Error", "application/json", "{\"ok\":false,\"error\":\"Failed to load model\"}");
            return;
        }
        send_response(cli, "200 OK", "application/json", health_resp);
    }

    void handle_chat_start(oro_sock_t cli, const std::string& body) {
        size_t root = orochi::skip_json_ws(body, 0);
        if (root >= body.size() || body[root] != '{') {
            send_response(cli, "400 Bad Request", "application/json", "{\"ok\":false,\"error\":\"Invalid JSON\"}");
            return;
        }
        auto msgs = cpu_json_parse_messages(body, root);
        if (msgs.empty()) {
            send_response(cli, "400 Bad Request", "application/json", "{\"ok\":false,\"error\":\"Missing messages\"}");
            return;
        }
        int max_tokens = 16384;
        if (!cpu_json_get_int(body, root, "max_tokens", max_tokens)) {
            cpu_json_get_int(body, root, "max_completion_tokens", max_tokens);
        }
        max_tokens = std::max(1, std::min(32768, max_tokens));

        double temp_d = 0.0, top_p_d = 0.95;
        int top_k = 20;
        bool enable_thinking = false;
        int max_think_tokens = 0;
        bool want_verify = session.runtime_config.verify_code;
        if (orochi::find_json_key_in_object(body, root, "tools") != std::string::npos) {
            // Coding agents (Claude Code / Cline / OpenCode) run tests in the user's real repo via tool calls;
            // auto-bypass isolated single-reply sandbox unless caller explicitly passes `"verify": true`.
            want_verify = false;
        }
        int verify_max_patches = -1;
        std::string req_id, session_id;
        cpu_json_get_double(body, root, "temperature", temp_d);
        cpu_json_get_double(body, root, "top_p", top_p_d);
        cpu_json_get_int(body, root, "top_k", top_k);
        cpu_json_get_bool(body, root, "enable_thinking", enable_thinking);
        cpu_json_get_int(body, root, "max_think_tokens", max_think_tokens);
        if (enable_thinking && max_think_tokens <= 0) max_think_tokens = 1536;
        max_think_tokens = std::max(0, std::min(8192, max_think_tokens));
        cpu_json_get_bool(body, root, "verify", want_verify);
        cpu_json_get_int(body, root, "verify_max_patches", verify_max_patches);
        cpu_json_get_string(body, root, "request_id", req_id);
        cpu_json_get_string(body, root, "session_id", session_id);
        auto stops = cpu_json_parse_stops(body, root, "stop");
        std::string last_user = extract_last_user_prompt(msgs);

        uint64_t seq_num = req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        if (req_id.empty()) req_id = "req-" + std::to_string(seq_num);
        std::string job_id = "job-" + std::to_string((long long)std::time(nullptr)) + "-" + std::to_string(seq_num);

        std::string fprompt, model_id;
        {
            std::shared_lock<std::shared_mutex> rlk(model_rw_mu);
            if (switching_.load(std::memory_order_acquire) || !session.target.is_loaded()) {
                send_response(cli, "503 Service Unavailable", "application/json",
                              "{\"ok\":false,\"error\":\"Model switch in progress or model not loaded\"}");
                return;
            }
            fprompt = session.format_messages(msgs, enable_thinking);
            model_id = session.active_name;
        }

        auto job = std::make_shared<AsyncChatJob>();
        job->job_id = job_id;
        job->req_id = req_id;
        job->model_id = model_id;
        job->created_ms = cpu_now_ms();
        job->start_steady = std::chrono::steady_clock::now();

        {
            std::lock_guard<std::mutex> lk(jobs_mu_);
            const uint64_t now = job->created_ms;
            for (auto it = jobs_.begin(); it != jobs_.end(); ) {
                bool expired = false;
                {
                    std::lock_guard<std::mutex> jlk(it->second->mu);
                    if (it->second->done && it->second->finished_ms > 0 && now > it->second->finished_ms + 900000ULL) {
                        expired = true;
                    }
                }
                if (expired) it = jobs_.erase(it);
                else ++it;
            }
            jobs_[job_id] = job;
        }

        std::thread([this, job, fprompt = std::move(fprompt), last_user = std::move(last_user),
                     max_tokens, temp_d, top_p_d, top_k, stops = std::move(stops),
                     enable_thinking, max_think_tokens, want_verify, verify_max_patches, seq_num,
                     session_id = std::move(session_id)]() {
            std::shared_lock<std::shared_mutex> rlk(model_rw_mu);
            if (switching_.load(std::memory_order_acquire) || !session.target.is_loaded()) {
                std::lock_guard<std::mutex> jlk(job->mu);
                job->cancelled = true;
                job->done = true;
                job->finished_ms = cpu_now_ms();
                return;
            }
            bool in_think = enable_thinking;
            auto res = scheduler.run_request(
                fprompt, max_tokens, (float)temp_d, (float)top_p_d, top_k, stops,
                [&](const std::string& piece, int /*tid*/) -> bool {
                    if (piece == "<think>")    { in_think = true;  return true; }
                    if (piece.find("</think>") != std::string::npos) { in_think = false; return true; }
                    if (piece == "<channel|>") { in_think = false; return true; }
                    const auto tok_now = std::chrono::steady_clock::now();
                    std::lock_guard<std::mutex> jlk(job->mu);
                    if (in_think) job->reasoning += piece;
                    else          job->content += piece;
                    job->gen_tokens++;
                    if (!job->has_first_tok) {
                        job->has_first_tok = true;
                        job->first_tok_steady = tok_now;
                        job->first_burst_tokens = job->gen_tokens;
                        job->ttft_ms = std::chrono::duration<double, std::milli>(tok_now - job->start_steady).count();
                    } else if (std::chrono::duration<double, std::milli>(tok_now - job->first_tok_steady).count() <= 10.0) {
                        job->first_burst_tokens = job->gen_tokens;
                    }
                    job->last_tok_steady = tok_now;
                    return true;
                },
                nullptr,
                [&](int done, int total) -> bool {
                    std::lock_guard<std::mutex> jlk(job->mu);
                    job->pf_done = done;
                    job->pf_total = total;
                    return true;
                },
                [job]() -> bool { return job->cancel_req.load(std::memory_order_acquire); },
                job->req_id,
                (uint32_t)(42u + seq_num),
                nullptr,
                session_id,
                /*exact_attention=*/false,
                /*max_think_tokens=*/enable_thinking ? max_think_tokens : 0,
                &job->pf_cached);

            {
                std::lock_guard<std::mutex> jlk(job->mu);
                if (res.ttft_ms > 0.0) job->ttft_ms = res.ttft_ms;
                if (res.decode_tps > 0.0) job->final_tps = res.decode_tps;
            }

            std::string verify_json;
            if (!res.cancelled && !job->cancel_req.load(std::memory_order_acquire) &&
                want_verify && verifier_ && verifier_->is_enabled()) {
                std::string initial_content;
                {
                    std::lock_guard<std::mutex> jlk(job->mu);
                    initial_content = job->content;
                }
                auto on_status = [&](const std::string& status_msg) {
                    std::lock_guard<std::mutex> jlk(job->mu);
                    job->verify_state = 1;
                    job->verify_status = status_msg;
                };
                auto vres = run_server_verify(
                    initial_content, last_user, job->req_id, seq_num,
                    verify_max_patches, &job->cancel_req, nullptr, on_status);
                if (vres.stats.ran) {
                    verify_json = build_verify_summary_json(vres.stats, vres.modified);
                    std::lock_guard<std::mutex> jlk(job->mu);
                    if (vres.modified) {
                        job->content = vres.final_text;
                        job->reset_seq++;
                    }
                    job->verify_status = vres.stats.badge;
                    job->verify_state = (vres.stats.compiled_ok && vres.stats.tests_ok) ? 2 : 3;
                    job->verify_json = verify_json;
                } else {
                    std::lock_guard<std::mutex> jlk(job->mu);
                    job->verify_state = 0;
                    job->verify_status.clear();
                }
            }

            std::string stats_json = build_orochi_stats_json(job->model_id, res, true, verify_json);

            std::lock_guard<std::mutex> jlk(job->mu);
            job->stats_json = std::move(stats_json);
            job->cancelled = res.cancelled || job->cancel_req.load(std::memory_order_acquire);
            job->done = true;
            job->finished_ms = cpu_now_ms();
        }).detach();

        std::string resp = "{\"ok\":true,\"job_id\":\"" + cpu_json_escape(job_id) +
                           "\",\"request_id\":\"" + cpu_json_escape(req_id) + "\"}";
        send_response(cli, "200 OK", "application/json", resp);
    }

    void handle_chat_poll(oro_sock_t cli, const std::string& body) {
        size_t root = orochi::skip_json_ws(body, 0);
        std::string job_id;
        int c_off_i = 0, r_off_i = 0, rseq_i = 0;
        if (root >= body.size() || body[root] != '{' || !cpu_json_get_string(body, root, "job_id", job_id) || job_id.empty()) {
            send_response(cli, "400 Bad Request", "application/json", "{\"ok\":false,\"error\":\"Missing job_id\"}");
            return;
        }
        cpu_json_get_int(body, root, "c_off", c_off_i);
        cpu_json_get_int(body, root, "r_off", r_off_i);
        cpu_json_get_int(body, root, "rseq", rseq_i);
        size_t c_off = c_off_i > 0 ? (size_t)c_off_i : 0;
        size_t r_off = r_off_i > 0 ? (size_t)r_off_i : 0;

        std::shared_ptr<AsyncChatJob> job;
        {
            std::lock_guard<std::mutex> lk(jobs_mu_);
            auto it = jobs_.find(job_id);
            if (it != jobs_.end()) job = it->second;
        }
        if (!job) {
            send_response(cli, "404 Not Found", "application/json", "{\"ok\":false,\"error\":\"Job not found\"}");
            return;
        }

        std::string c_delta, r_delta, stats_json, verify_status, verify_json;
        size_t next_c = 0, next_r = 0;
        int pf_done = 0, pf_total = 0, pf_cached = 0, gen_tokens = 0, reset_seq = 0, verify_state = 0;
        double live_tps = 0.0, ttft_ms = 0.0;
        bool done = false, cancelled = false, need_reset = false;
        {
            const auto poll_now = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> jlk(job->mu);
            reset_seq = job->reset_seq;
            need_reset = (rseq_i != job->reset_seq);
            size_t eff_c_off = need_reset ? 0 : c_off;
            next_c = job->content.size();
            next_r = job->reasoning.size();
            if (eff_c_off < next_c) c_delta = job->content.substr(eff_c_off);
            if (r_off < next_r) r_delta = job->reasoning.substr(r_off);
            pf_done = job->pf_done;
            pf_total = job->pf_total;
            pf_cached = job->pf_cached.load(std::memory_order_acquire);
            gen_tokens = job->gen_tokens;
            verify_state = job->verify_state;
            verify_status = job->verify_status;
            done = job->done;
            cancelled = job->cancelled;
            ttft_ms = job->ttft_ms;
            if (job->final_tps > 0.0) {
                live_tps = job->final_tps;
            } else if (job->has_first_tok && job->gen_tokens > job->first_burst_tokens) {
                const auto end_tp = (done || verify_state > 0)
                                  ? job->last_tok_steady
                                  : ((std::chrono::duration<double>(poll_now - job->last_tok_steady).count() > 0.5)
                                     ? poll_now
                                     : job->last_tok_steady);
                const double dec_s = std::chrono::duration<double>(end_tp - job->first_tok_steady).count();
                const int dec_toks = job->gen_tokens - job->first_burst_tokens;
                if (dec_s >= 0.25 && dec_toks >= 2) {
                    live_tps = static_cast<double>(dec_toks) / dec_s;
                }
            }
            if (done) {
                stats_json = job->stats_json;
                verify_json = job->verify_json;
            }
        }

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "{\"ok\":true,\"done\":" << (done ? "true" : "false")
            << ",\"cancelled\":" << (cancelled ? "true" : "false")
            << ",\"reset\":" << (need_reset ? "true" : "false")
            << ",\"rseq\":" << reset_seq
            << ",\"pf_done\":" << pf_done
            << ",\"pf_total\":" << pf_total
            << ",\"pf_cached\":" << pf_cached
            << ",\"tokens\":" << gen_tokens
            << ",\"tps\":" << live_tps
            << ",\"ttft_ms\":" << ttft_ms
            << ",\"c_off\":" << next_c
            << ",\"r_off\":" << next_r
            << ",\"verify_state\":" << verify_state
            << ",\"verify_status\":\"" << cpu_json_escape(verify_status) << "\""
            << ",\"c\":\"" << cpu_json_escape(c_delta) << "\""
            << ",\"r\":\"" << cpu_json_escape(r_delta) << "\"";
        if (!verify_json.empty()) oss << ",\"verify\":" << verify_json;
        if (!stats_json.empty()) oss << ",\"orochi\":" << stats_json;
        oss << "}";
        send_response(cli, "200 OK", "application/json", oss.str());
    }

    void handle_chat_completions(oro_sock_t cli, const std::string& body) {
        size_t root = orochi::skip_json_ws(body, 0);
        if (root >= body.size() || body[root] != '{') {
            send_response(cli, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
            return;
        }
        auto msgs = cpu_json_parse_messages(body, root);
        if (msgs.empty()) {
            send_response(cli, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Missing messages\"}}");
            return;
        }
        int max_tokens = 16384;
        if (!cpu_json_get_int(body, root, "max_tokens", max_tokens)) {
            cpu_json_get_int(body, root, "max_completion_tokens", max_tokens);
        }
        max_tokens = std::max(1, std::min(32768, max_tokens));

        double temp_d = 0.0, top_p_d = 0.95;
        int top_k = 20;
        bool stream = false;
        bool enable_thinking = false;
        int max_think_tokens = 0;
        bool want_verify = session.runtime_config.verify_code;
        if (orochi::find_json_key_in_object(body, root, "tools") != std::string::npos) {
            // Coding agents (Claude Code / Cline / OpenCode) run tests in the user's real repo via tool calls;
            // auto-bypass isolated single-reply sandbox unless caller explicitly passes `"verify": true`.
            want_verify = false;
        }
        int verify_max_patches = -1;
        std::string req_id, session_id;
        cpu_json_get_double(body, root, "temperature", temp_d);
        cpu_json_get_double(body, root, "top_p", top_p_d);
        cpu_json_get_int(body, root, "top_k", top_k);
        cpu_json_get_bool(body, root, "stream", stream);
        cpu_json_get_bool(body, root, "enable_thinking", enable_thinking);
        cpu_json_get_int(body, root, "max_think_tokens", max_think_tokens);
        max_think_tokens = std::max(0, std::min(16384, max_think_tokens));
        cpu_json_get_bool(body, root, "verify", want_verify);
        cpu_json_get_int(body, root, "verify_max_patches", verify_max_patches);
        cpu_json_get_string(body, root, "request_id", req_id);
        cpu_json_get_string(body, root, "session_id", session_id);
        auto stops = cpu_json_parse_stops(body, root, "stop");
        std::string last_user = extract_last_user_prompt(msgs);

        uint64_t seq_num = req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        if (req_id.empty()) req_id = "req-" + std::to_string(seq_num);

        // Concurrent readers share model_rw_mu (ZERO cross-user blocking!)
        std::shared_lock<std::shared_mutex> rlk(model_rw_mu);
        if (switching_.load(std::memory_order_acquire) || !session.target.is_loaded()) {
            send_response(cli, "503 Service Unavailable", "application/json",
                          "{\"error\":{\"message\":\"Model switch in progress or model not loaded\"}}");
            return;
        }
        std::string fprompt = session.format_messages(msgs, enable_thinking);
        std::string model_id = session.active_name;
        long long created = (long long)std::time(nullptr);
        std::string cmpl_id = "chatcmpl-orochi-cpu-" + std::to_string(created) + "-" + std::to_string(seq_num);

        if (stream) {
            auto send_chunk = [&](const std::string& payload) -> bool {
                if (payload.empty()) return true;
                char len_hdr[32];
                int n = std::snprintf(len_hdr, sizeof(len_hdr), "%zx\r\n", payload.size());
                std::string framed;
                framed.reserve((size_t)n + payload.size() + 2);
                framed.append(len_hdr, (size_t)n);
                framed.append(payload);
                framed.append("\r\n", 2);
                return orochi::send_all(cli, framed.data(), framed.size());
            };

            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_headers() +
                "Connection: close\r\n\r\n";
            if (!orochi::send_all(cli, hdr.data(), hdr.size())) return;
            if (!send_chunk(": ok\n\n")) return;

            bool in_think = enable_thinking;

            auto send_delta = [&](const char* field, const std::string& text) -> bool {
                if (text.empty()) return true;
                std::string ev = "data: {\"id\":\"" + cmpl_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                 std::to_string(created) + ",\"model\":\"" + cpu_json_escape(model_id) +
                                 "\",\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" +
                                 cpu_json_escape(text) + "\"},\"finish_reason\":null}]}\n\n";
                return send_chunk(ev);
            };

            auto on_prefill = [&](int done, int total) -> bool {
                if (::oro_client_disconnected(cli)) return false;
                std::string ka = ": prefill " + std::to_string(done) + "/" + std::to_string(total) + "\n\n";
                return send_chunk(ka);
            };

            std::string streamed_content;
            auto res = scheduler.run_request(
                fprompt, max_tokens, (float)temp_d, (float)top_p_d, top_k, stops,
                [&](const std::string& piece, int /*tid*/) -> bool {
                    if (::oro_client_disconnected(cli)) return false;
                    if (piece == "<think>")    { in_think = true;  return true; }
                    if (piece.find("</think>") != std::string::npos) { in_think = false; return true; }
                    if (piece == "<channel|>") { in_think = false; return true; }
                    if (!in_think) streamed_content += piece;
                    return send_delta(in_think ? "reasoning_content" : "content", piece);
                },
                nullptr,
                on_prefill,
                [cli]() -> bool { return ::oro_client_disconnected(cli); },
                req_id,
                (uint32_t)(42u + seq_num),
                nullptr,
                session_id,
                /*exact_attention=*/false,
                /*max_think_tokens=*/enable_thinking ? max_think_tokens : 0);

            std::string verify_json;
            if (!res.cancelled && !::oro_client_disconnected(cli) &&
                want_verify && verifier_ && verifier_->is_enabled()) {
                auto on_status = [&](const std::string& status_msg) {
                    if (::oro_client_disconnected(cli)) return;
                    std::string vev = "event: orochi_verify\ndata: {\"status\":\"" +
                                      cpu_json_escape(status_msg) + "\"}\n\n";
                    send_chunk(vev);
                };
                auto vres = run_server_verify(
                    streamed_content, last_user, req_id, seq_num,
                    verify_max_patches, nullptr,
                    [cli]() -> bool { return ::oro_client_disconnected(cli); },
                    on_status);
                if (vres.stats.ran) {
                    verify_json = build_verify_summary_json(vres.stats, vres.modified);
                    if (vres.modified && !::oro_client_disconnected(cli)) {
                        std::string pev = "event: orochi_verify_patch\ndata: {\"final_content\":\"" +
                                          cpu_json_escape(vres.final_text) + "\",\"verify\":" + verify_json + "}\n\n";
                        send_chunk(pev);
                    }
                }
            }

            const char* finish_reason = (res.hit_eos || res.stopped_by_seq || res.cancelled) ? "stop" : "length";
            std::string stats_json = build_orochi_stats_json(model_id, res, true, verify_json);

            std::string final_ev =
                "data: {\"id\":\"" + cmpl_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + cpu_json_escape(model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}],"
                "\"usage\":{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
                ",\"completion_tokens\":" + std::to_string(res.generated_tokens) +
                ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.generated_tokens) + "},"
                "\"orochi_stats\":" + stats_json + ","
                "\"orochi\":" + stats_json +
                (verify_json.empty() ? std::string() : (",\"verify\":" + verify_json)) + ","
                "\"timings\":{\"predicted_per_second\":" + std::to_string(res.decode_tps) +
                ",\"prompt_ms\":" + std::to_string(res.ttft_ms) + "}}\n\n"
                "data: [DONE]\n\n";
            send_chunk(final_ev);
            const char* term = "0\r\n\r\n";
            orochi::send_all(cli, term, 5);
#ifndef _WIN32
            ::shutdown(cli, SHUT_WR);
#endif
        } else {
            auto res = scheduler.run_request(
                fprompt, max_tokens, (float)temp_d, (float)top_p_d, top_k, stops,
                nullptr, nullptr, nullptr,
                [cli]() -> bool { return ::oro_client_disconnected(cli); },
                req_id,
                (uint32_t)(42u + seq_num),
                nullptr,
                session_id,
                /*exact_attention=*/false,
                /*max_think_tokens=*/enable_thinking ? max_think_tokens : 0);
            std::string final_text = res.text;
            std::string verify_json;
            if (!res.cancelled && !::oro_client_disconnected(cli) &&
                want_verify && verifier_ && verifier_->is_enabled()) {
                auto vres = run_server_verify(
                    final_text, last_user, req_id, seq_num,
                    verify_max_patches, nullptr,
                    [cli]() -> bool { return ::oro_client_disconnected(cli); },
                    nullptr);
                if (vres.stats.ran) {
                    if (vres.modified) final_text = vres.final_text;
                    verify_json = build_verify_summary_json(vres.stats, vres.modified);
                }
            }
            const char* finish_reason = (res.hit_eos || res.stopped_by_seq || res.cancelled) ? "stop" : "length";
            std::string stats_json = build_orochi_stats_json(model_id, res, false, verify_json);

            std::string json =
                "{\"id\":\"" + cmpl_id + "\",\"object\":\"chat.completion\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + cpu_json_escape(model_id) +
                "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                cpu_json_escape(final_text) + "\"},\"finish_reason\":\"" + finish_reason + "\"}],"
                "\"usage\":{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
                ",\"completion_tokens\":" + std::to_string(res.generated_tokens) +
                ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.generated_tokens) + "},"
                "\"orochi_stats\":" + stats_json + ","
                "\"orochi\":" + stats_json +
                (verify_json.empty() ? std::string() : (",\"verify\":" + verify_json)) + "}";
            send_response(cli, "200 OK", "application/json", json);
        }
    }

    void handle_anthropic_messages(oro_sock_t cli, const std::string& body, bool count_only) {
        size_t root = orochi::skip_json_ws(body, 0);
        if (root >= body.size() || body[root] != '{') {
            send_response(cli, "400 Bad Request", "application/json",
                          "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Invalid JSON\"}}");
            return;
        }
        std::vector<std::pair<std::string, std::string>> msgs;
        size_t sp = orochi::find_json_key_in_object(body, root, "system");
        if (sp != std::string::npos) {
            std::string sys = cpu_json_extract_content(body, sp);
            if (!sys.empty()) msgs.push_back({"system", std::move(sys)});
        }
        auto parsed_msgs = cpu_json_parse_messages(body, root);
        for (auto& m : parsed_msgs) msgs.push_back(std::move(m));

        int max_tokens = 16384;
        cpu_json_get_int(body, root, "max_tokens", max_tokens);
        max_tokens = std::max(1, std::min(32768, max_tokens));

        double temp_d = 0.0, top_p_d = 0.95;
        int top_k = 20;
        bool stream = false;
        std::string req_id, session_id;
        cpu_json_get_double(body, root, "temperature", temp_d);
        cpu_json_get_double(body, root, "top_p", top_p_d);
        cpu_json_get_int(body, root, "top_k", top_k);
        cpu_json_get_bool(body, root, "stream", stream);
        cpu_json_get_string(body, root, "request_id", req_id);
        cpu_json_get_string(body, root, "session_id", session_id);
        auto stops = cpu_json_parse_stops(body, root, "stop_sequences");

        uint64_t seq_num = req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        if (req_id.empty()) req_id = "ant-" + std::to_string(seq_num);

        std::shared_lock<std::shared_mutex> rlk(model_rw_mu);
        if (switching_.load(std::memory_order_acquire) || !session.target.is_loaded()) {
            send_response(cli, "503 Service Unavailable", "application/json",
                          "{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Model switch in progress or model not loaded\"}}");
            return;
        }
        std::string fprompt = session.format_messages(msgs, false);

        if (count_only) {
            auto toks = session.target.tokenizer().encode(fprompt, session.target.tokenizer().should_add_bos());
            send_response(cli, "200 OK", "application/json",
                          "{\"input_tokens\":" + std::to_string(toks.size()) + "}");
            return;
        }

        std::string model_id = session.active_name;
        std::string msg_id = "msg_orochi_cpu_" + std::to_string((long long)std::time(nullptr)) + "_" + std::to_string(seq_num);

        if (stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_headers() +
                "Connection: close\r\n\r\n"
                ": ok\n\n";
            if (!orochi::send_all(cli, hdr.data(), hdr.size())) return;

            auto prompt_toks = session.target.tokenizer().encode(fprompt, session.target.tokenizer().should_add_bos());
            std::string ev_start =
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + msg_id +
                "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + cpu_json_escape(model_id) +
                "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
                std::to_string(prompt_toks.size()) + ",\"output_tokens\":0}}}\n\n"
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,"
                "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
            if (!orochi::send_all(cli, ev_start.data(), ev_start.size())) return;

            auto on_prefill = [&](int done, int total) -> bool {
                if (::oro_client_disconnected(cli)) return false;
                std::string ka = ": prefill " + std::to_string(done) + "/" + std::to_string(total) + "\n\n";
                return orochi::send_all(cli, ka.data(), ka.size());
            };

            auto res = scheduler.run_request(
                fprompt, max_tokens, (float)temp_d, (float)top_p_d, top_k, stops,
                [&](const std::string& piece, int /*tid*/) -> bool {
                    if (::oro_client_disconnected(cli)) return false;
                    if (piece.empty() || piece == "<think>" || piece == "</think>") return true;
                    std::string ev = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,"
                                     "\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
                                     cpu_json_escape(piece) + "\"}}\n\n";
                    return orochi::send_all(cli, ev.data(), ev.size());
                },
                nullptr,
                on_prefill,
                [cli]() -> bool { return ::oro_client_disconnected(cli); },
                req_id,
                (uint32_t)(42u + seq_num),
                nullptr,
                session_id);

            const char* stop_reason = (res.hit_eos || res.stopped_by_seq) ? "end_turn" : "max_tokens";
            std::string ev_end =
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                std::string(stop_reason) + "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" +
                std::to_string(res.generated_tokens) + "}}\n\n"
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
            orochi::send_all(cli, ev_end.data(), ev_end.size());
        } else {
            auto res = scheduler.run_request(
                fprompt, max_tokens, (float)temp_d, (float)top_p_d, top_k, stops,
                nullptr, nullptr, nullptr,
                [cli]() -> bool { return ::oro_client_disconnected(cli); },
                req_id,
                (uint32_t)(42u + seq_num),
                nullptr,
                session_id);
            const char* stop_reason = (res.hit_eos || res.stopped_by_seq) ? "end_turn" : "max_tokens";
            std::string json =
                "{\"id\":\"" + msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
                cpu_json_escape(model_id) + "\",\"content\":[{\"type\":\"text\",\"text\":\"" +
                cpu_json_escape(res.text) + "\"}],\"stop_reason\":\"" + stop_reason +
                "\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
                std::to_string(res.prompt_tokens) + ",\"output_tokens\":" +
                std::to_string(res.generated_tokens) + "}}";
            send_response(cli, "200 OK", "application/json", json);
        }
    }

    void handle_client(oro_sock_t cli) {
        std::string method, path, body;
        if (!read_http_request(cli, method, path, body)) return;

        if (method == "OPTIONS") {
            std::string r = "HTTP/1.1 204 No Content\r\n" + cors_headers() + "Connection: close\r\n\r\n";
            orochi::send_all(cli, r.data(), r.size());
            return;
        }
        if (method == "GET" && (path == "/" || path == "/index.html")) {
            send_response(cli, "200 OK", "text/html; charset=utf-8", OROCHI_CPU_UI_HTML);
            return;
        }
        if (method == "GET" && (path == "/health" || path == "/api/health")) {
            send_response(cli, "200 OK", "application/json", build_health_json());
            return;
        }
        if (method == "GET" && path == "/api/models") {
            send_response(cli, "200 OK", "application/json", build_api_models_json());
            return;
        }
        if (method == "GET" && path == "/api/sessions") {
            send_response(cli, "200 OK", "application/json", scheduler.sessions_json());
            return;
        }
        if (method == "POST" && path == "/api/sessions/policy") {
            std::string pol;
            size_t root = orochi::skip_json_ws(body, 0);
            if (root < body.size() && body[root] == '{') {
                cpu_json_get_string(body, root, "policy", pol);
            }
            SessionEvictionPolicy p = parse_session_eviction_policy(pol);
            scheduler.set_eviction_policy(p);
            send_response(cli, "200 OK", "application/json",
                          std::string("{\"ok\":true,\"policy\":\"") + session_eviction_policy_name(p) + "\"}");
            return;
        }
        if (method == "GET" && path == "/v1/models") {
            send_response(cli, "200 OK", "application/json", build_v1_models_json());
            return;
        }
        if (method == "POST" && path == "/api/stop") {
            std::string req_id;
            int slot_id = -1;
            size_t root = orochi::skip_json_ws(body, 0);
            if (root < body.size() && body[root] == '{') {
                cpu_json_get_string(body, root, "request_id", req_id);
                cpu_json_get_int(body, root, "slot_id", slot_id);
            }
            cancel_async_jobs(req_id);
            int stopped = scheduler.cancel_request(req_id, slot_id);
            send_response(cli, "200 OK", "application/json",
                          "{\"ok\":true,\"stopped\":true,\"cancelled\":" + std::to_string(stopped) + "}");
            return;
        }
        if (method == "POST" && path == "/api/brain/reset") {
            bool reset_all = false;
            size_t root = orochi::skip_json_ws(body, 0);
            if (root < body.size() && body[root] == '{') {
                cpu_json_get_bool(body, root, "all", reset_all);
            }
            if (reset_all) {
                std::lock_guard<std::mutex> sw_lk(switch_mu_);
                switching_.store(true, std::memory_order_release);
                cancel_async_jobs("");
                scheduler.cancel_request("", -1);
                {
                    std::unique_lock<std::shared_mutex> wlk(model_rw_mu);
                    scheduler.pause_and_drain(/*cancel_active=*/true);
                    scheduler.slot_pool().reset_slots(/*include_in_use=*/true);
                    if (session.drafter) session.drafter->reset();
                    scheduler.resume();
                }
                switching_.store(false, std::memory_order_release);
            } else {
                std::lock_guard<std::mutex> sw_lk(switch_mu_);
                scheduler.reset_idle_slots();
            }
            send_response(cli, "200 OK", "application/json", "{\"ok\":true,\"reset\":true}");
            return;
        }
        if (method == "POST" && path == "/api/switch") {
            handle_switch(cli, body);
            return;
        }
        if (method == "POST" && path == "/api/chat/start") {
            handle_chat_start(cli, body);
            return;
        }
        if (method == "POST" && path == "/api/chat/poll") {
            handle_chat_poll(cli, body);
            return;
        }
        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            handle_chat_completions(cli, body);
            return;
        }
        if (method == "POST" && path == "/v1/messages") {
            handle_anthropic_messages(cli, body, false);
            return;
        }
        if (method == "POST" && path == "/v1/messages/count_tokens") {
            handle_anthropic_messages(cli, body, true);
            return;
        }
        send_response(cli, "404 Not Found", "application/json", "{\"error\":\"Not found\"}");
    }
};

} // namespace orochi::cpu_moe
