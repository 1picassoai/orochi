// run_qwen4_exp.cpp — Isolated translation unit for Qwen/Qwen3.8-Flash-Next (180B Raw Official BF16, qwen4_exp_text)
// Pure C++17 + Vulkan 1.2 + Multi-Threaded AVX2/FMA CPU Cold Experts + Zero-RAM NVMe PLE
#include "cli_dispatch.hpp"
#include "embedded_spv.hpp"
#include "engine/tiered_common.hpp"
#include "qwen4_exp/qwen4_engine.hpp"
#include "server/tiered_http.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

static bool vault_file_exists(const std::string& p) {
    if (p.empty()) return false;
#ifdef _WIN32
    DWORD a = GetFileAttributesA(p.c_str());
    return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) == 0);
#else
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

static bool atomic_replace_file(const std::string& tmp_path, const std::string& dst_path) {
#ifdef _WIN32
    return MoveFileExA(tmp_path.c_str(), dst_path.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(tmp_path.c_str(), dst_path.c_str()) == 0;
#endif
}

static std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", c);
            out += b;
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

static bool read_vault_header_tokens(const std::string& path, uint32_t& out_tokens) {
    out_tokens = 0u;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    orochi::qwen4::Qwen4ExpEngine::OroKvVaultHeader hdr{};
    const bool ok = (std::fread(&hdr, 1, sizeof(hdr), f) == sizeof(hdr));
    std::fclose(f);
    if (!ok) return false;
    static constexpr char kMagic[8] = {'O', 'R', 'O', 'K', 'V', '4', '\x01', '\x00'};
    if (std::memcmp(hdr.magic, kMagic, 8) != 0 || hdr.version != 1u) return false;
    out_tokens = hdr.n_tokens;
    return true;
}

static bool save_kv_vault_atomic(orochi::qwen4::Qwen4ExpEngine& eng,
                                 const std::string& dst_path,
                                 VaultOpResult* out_res = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    VaultOpResult vr{};
    vr.path = dst_path;

    if (dst_path.empty()) {
        vr.error = "empty vault path";
        if (out_res) *out_res = vr;
        return false;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path parent = fs::path(dst_path).parent_path();
    if (!parent.empty()) {
        fs::create_directories(parent, ec);
    }

    const std::string tmp_path = dst_path + ".tmp";
    if (!eng.save_kv_vault(tmp_path)) {
        std::remove(tmp_path.c_str());
        vr.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        vr.error = "save_kv_vault failed (KV cache empty or write error)";
        if (out_res) *out_res = vr;
        return false;
    }

    uint32_t saved_toks = 0u;
    read_vault_header_tokens(tmp_path, saved_toks);
    uint64_t fbytes = fs::file_size(tmp_path, ec);
    if (ec) fbytes = 0u;

    if (!atomic_replace_file(tmp_path, dst_path)) {
        std::remove(tmp_path.c_str());
        vr.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        vr.error = "atomic rename failed for " + dst_path;
        std::fprintf(stderr, "[QWEN4 VAULT ERR] Failed atomic rename '%s' -> '%s'\n",
                     tmp_path.c_str(), dst_path.c_str());
        if (out_res) *out_res = vr;
        return false;
    }

    vr.ok     = true;
    vr.tokens = saved_toks;
    vr.bytes  = fbytes;
    vr.sec    = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_res) *out_res = vr;
    return true;
}

static bool load_kv_vault_checked(orochi::qwen4::Qwen4ExpEngine& eng,
                                  const std::string& src_path,
                                  VaultOpResult* out_res = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    VaultOpResult vr{};
    vr.path = src_path;

    if (src_path.empty()) {
        vr.error = "empty vault path";
        if (out_res) *out_res = vr;
        return false;
    }
    if (!vault_file_exists(src_path)) {
        vr.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        vr.error = "vault file not found: " + src_path;
        if (out_res) *out_res = vr;
        return false;
    }
    if (!eng.load_kv_vault(src_path)) {
        vr.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        vr.error = "failed to load vault (corrupt, format mismatch, or --ctx too small)";
        if (out_res) *out_res = vr;
        return false;
    }

    uint32_t loaded_toks = 0u;
    read_vault_header_tokens(src_path, loaded_toks);
    std::error_code ec;
    uint64_t fbytes = std::filesystem::file_size(src_path, ec);
    if (ec) fbytes = 0u;

    vr.ok     = true;
    vr.tokens = loaded_toks;
    vr.bytes  = fbytes;
    vr.sec    = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_res) *out_res = vr;
    return true;
}

static std::vector<int> parse_token_id_list(const std::string& spec) {
    std::vector<int> ids;
    const char* p = spec.c_str();
    while (*p) {
        while (*p && (*p == ',' || *p == ' ' || *p == '\t' || *p == '[' || *p == ']')) ++p;
        if (!*p) break;
        char* ep = nullptr;
        long v = std::strtol(p, &ep, 10);
        if (ep == p) break;
        ids.push_back((int)v);
        p = ep;
    }
    return ids;
}

static std::string escape_printable(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 32 || c == 127) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", c);
            out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

int run_qwen4_exp(const CliOptions& opt) {
    orochi::tiered::apply_ram_cap_mallopt();

    orochi::qwen4::Qwen4ExpEngine eng;
    int max_ctx = (opt.ctx > 0) ? opt.ctx : 16384;
    if (!eng.load(opt.spec, opt.threads, max_ctx)) {
        return 1;
    }
    if (opt.temp_set) {
        eng.samp_temp = opt.temp;
    }

    uint32_t live_cached_tokens = 0u;
    uint32_t last_saved_tokens  = 0u;
    std::string active_vault_path = opt.kv_vault_path;

    if (!opt.load_kv_path.empty()) {
        VaultOpResult vr{};
        if (!load_kv_vault_checked(eng, opt.load_kv_path, &vr)) {
            std::fprintf(stderr, "[QWEN4 ERR] Failed to load KV vault from '%s': %s\n",
                         opt.load_kv_path.c_str(), vr.error.c_str());
            return 1;
        }
        live_cached_tokens = vr.tokens;
        if (active_vault_path.empty()) active_vault_path = opt.load_kv_path;
        if (opt.load_kv_path == opt.kv_vault_path) last_saved_tokens = vr.tokens;
    } else if (!opt.kv_vault_path.empty()) {
        if (vault_file_exists(opt.kv_vault_path)) {
            std::error_code ec;
            uint64_t fsz = std::filesystem::file_size(opt.kv_vault_path, ec);
            if (!ec && fsz > 0u) {
                VaultOpResult vr{};
                if (!load_kv_vault_checked(eng, opt.kv_vault_path, &vr)) {
                    std::fprintf(stderr, "[QWEN4 ERR] Failed to restore --kv-vault '%s': %s\n",
                                 opt.kv_vault_path.c_str(), vr.error.c_str());
                    return 1;
                }
                live_cached_tokens = vr.tokens;
                last_saved_tokens  = vr.tokens;
            }
        } else {
            std::printf("[QWEN4 VAULT] New session vault armed at '%s' (auto-save enabled)\n",
                        opt.kv_vault_path.c_str());
            std::fflush(stdout);
        }
    }

    auto save_cli_vaults = [&]() -> bool {
        if (!opt.save_kv_path.empty()) {
            VaultOpResult vr{};
            if (!save_kv_vault_atomic(eng, opt.save_kv_path, &vr)) {
                std::fprintf(stderr, "[QWEN4 ERR] Failed to save KV vault to '%s': %s\n",
                             opt.save_kv_path.c_str(), vr.error.c_str());
                return false;
            }
        }
        if (!opt.kv_vault_path.empty() && opt.kv_vault_path != opt.save_kv_path) {
            VaultOpResult vr{};
            if (!save_kv_vault_atomic(eng, opt.kv_vault_path, &vr)) {
                std::fprintf(stderr, "[QWEN4 ERR] Failed to save --kv-vault to '%s': %s\n",
                             opt.kv_vault_path.c_str(), vr.error.c_str());
                return false;
            }
        }
        return true;
    };

    // Resolve CLI prompt from --prompt-file (avoids ARG_MAX for 32K..1M prompts) or --prompt
    std::string cli_prompt = opt.prompt;
    if (!opt.prompt_file.empty()) {
        std::ifstream pfs(opt.prompt_file, std::ios::binary);
        if (!pfs) {
            std::fprintf(stderr, "[QWEN4 ERR] Failed to open --prompt-file '%s'\n",
                         opt.prompt_file.c_str());
            return 1;
        }
        cli_prompt.assign((std::istreambuf_iterator<char>(pfs)), std::istreambuf_iterator<char>());
    }

    // Mode 1: Exact logit verification mode (--verify-tokens "1,2,3")
    if (!opt.verify_tokens.empty()) {
        std::vector<int> ids = parse_token_id_list(opt.verify_tokens);
        if (ids.empty()) {
            std::fprintf(stderr, "[QWEN4 ERR] --verify-tokens produced no valid integer IDs: '%s'\n",
                         opt.verify_tokens.c_str());
            return 1;
        }
        std::printf("[QWEN4 VERIFY] Evaluating %zu token IDs:", ids.size());
        for (int id : ids) std::printf(" %d", id);
        std::printf("\n");
        std::fflush(stdout);

        const float* logits = eng.eval_prompt_logits(ids);
        if (!logits) {
            std::fprintf(stderr, "[QWEN4 ERR] eval_prompt_logits returned null\n");
            return 1;
        }

        const int V = eng.cfg.vocab_size;
        std::vector<std::pair<float, int>> top;
        top.reserve(10);
        double sum_sq = 0.0;
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            sum_sq += (double)v * (double)v;
            if (top.size() < 10) {
                top.push_back({v, i});
                if (top.size() == 10) {
                    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                }
            } else if (v > top.back().first) {
                top.back() = {v, i};
                for (size_t j = top.size() - 1; j > 0 && top[j].first > top[j - 1].first; --j) {
                    std::swap(top[j], top[j - 1]);
                }
            }
        }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        std::printf("[QWEN4 VERIFY] Logits L2=%.6f | Top-10:\n", std::sqrt(sum_sq));
        for (size_t k = 0; k < top.size(); ++k) {
            std::string piece = escape_printable(eng.tok.decode_token(top[k].second));
            std::printf("  #%02zu  id=%-7d  logit=% .6f  tok=\"%s\"\n",
                        k + 1, top[k].second, top[k].first, piece.c_str());
        }
        std::fflush(stdout);
        return 0;
    }

    // Qwen chat template formatter matching official chat_template.jinja
    auto format_qwen4_msgs = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) -> std::string {
        std::string out;
        bool has_sys = false;
        for (const auto& m : msgs) {
            if (m.first == "system" && !m.second.empty()) {
                out += "<|im_start|>system\n" + m.second + "<|im_end|>\n";
                has_sys = true;
                break;
            }
        }
        if (!has_sys) {
            out += "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n";
        }
        bool had_user = false;
        for (const auto& m : msgs) {
            if (m.first == "system") continue;
            if (m.first == "user") {
                out += "<|im_start|>user\n" + m.second + "<|im_end|>\n";
                had_user = true;
            } else if (m.first == "assistant") {
                std::string clean_a = orochi::tiered::strip_think_blocks(m.second);
                // Preserve exact `<think>\n\n</think>\n\n` prefix from Turn 1 so multi-turn & .orokv vault resume hit 100% KV prefix cache!
                out += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + clean_a + "<|im_end|>\n";
            }
        }
        if (!had_user) {
            out += "<|im_start|>user\nHello!<|im_end|>\n";
        }
        out += thinking ? "<|im_start|>assistant\n<think>\n"
                        : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        return out;
    };

    // Mode 2: HTTP / OpenAI / Ollama / Web UI Server (--port or `serve`)
    if (opt.port > 0 || opt.is_serve_cmd) {
        const int listen_port = (opt.port > 0) ? opt.port : 8080;
        const auto rep = eng.vk.vram_report();
        const std::string mlabel = "Qwen3.8-Flash-Next (180B Raw BF16)";
        const std::string auto_save_path = opt.kv_vault_path;
        uint32_t auto_save_delta = 1024u;
        if (const char* env_d = std::getenv("OROCHI_VAULT_AUTOSAVE_DELTA")) {
            int v = std::atoi(env_d);
            auto_save_delta = (v > 0) ? (uint32_t)v : 0u;
        }

        std::mutex vault_mu;
        auto build_status_json = [&]() -> std::string {
            const auto r = eng.vk.vram_report();
            const bool s4_kv = eng.vk.kv_is_s4();
            std::string cur_vault;
            uint32_t cur_cached = 0u;
            uint32_t cur_saved  = 0u;
            {
                std::lock_guard<std::mutex> lk(vault_mu);
                cur_vault  = active_vault_path;
                cur_cached = live_cached_tokens;
                cur_saved  = last_saved_tokens;
            }
            char buf[1024];
            std::snprintf(buf, sizeof(buf),
                "{\"status\":\"ok\",\"ok\":true,\"version\":\"" OROCHI_VERSION "\",\"moloch\":\"0.1\",\"model\":\"%s\","
                "\"vram_gib\":%.2f,\"total_vram_gib\":%.2f,\"kv_cache_gib\":%.2f,"
                "\"max_ctx\":%d,\"s4_kv\":%s,\"kv_mode\":\"%s\","
                "\"cached_tokens\":%u,\"vault_saved_tokens\":%u,"
                "\"active_experts\":%d,\"hot_expert_slots\":%u,"
                "\"cuda_pct\":0,\"drop_thinking\":true,\"dp4a\":false,\"prefill_b\":%u,\"engram\":%s,\"vault_path\":\"",
                json_escape_str(mlabel).c_str(),
                r.total_used_gib, r.total_hw_gib, r.kv_cache_gib,
                eng.max_ctx_limit, s4_kv ? "true" : "false", s4_kv ? "s4_kv" : "bf16_kv",
                cur_cached, cur_saved,
                eng.cfg.num_experts_per_tok, r.hot_expert_slots,
                (unsigned)orochi::qwen4::Qwen4VkBackend::MAX_PREFILL_B,
                !eng.ple_layers.empty() ? "true" : "false");
            return std::string(buf) + json_escape_str(cur_vault) + "\"}";
        };

        TieredHttpAdapter hk;
        hk.host           = opt.host;
        hk.port           = listen_port;
        hk.mlabel         = mlabel;
        hk.chat_id        = "chatcmpl-qwen4";
        hk.health_json    = build_status_json();
        hk.vault_path     = !opt.kv_vault_path.empty()
                                ? opt.kv_vault_path
                                : (!opt.save_kv_path.empty() ? opt.save_kv_path : opt.load_kv_path);
        hk.size_bytes     = 360000000000ULL;
        hk.max_ctx        = eng.max_ctx_limit;
        hk.vram_gib       = rep.total_used_gib;
        hk.total_vram_gib = rep.total_hw_gib;
        hk.engram_active  = !eng.ple_layers.empty();
        hk.status_json    = build_status_json;
        hk.format_msgs    = format_qwen4_msgs;
        hk.set_temp       = [&](float t) { eng.samp_temp = t; };
        hk.reset_state    = [&]() {
            eng.reset_state();
            std::lock_guard<std::mutex> lk(vault_mu);
            live_cached_tokens = 0u;
        };
        hk.generate_stream = [&](const std::string& fp, int mt,
                                 std::function<bool(const std::string&, int, double)> on_p,
                                 std::function<bool(int, int)> on_pf,
                                 double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
            int local_ptok = 0;
            bool local_eos = false;
            std::string out = eng.generate_stream(fp, mt, std::move(on_p), std::move(on_pf),
                                                  pf_tps, dec_tps, gtok, &local_ptok, &local_eos);
            if (ptok) *ptok = local_ptok;
            if (heos) *heos = local_eos;
            if (local_ptok > 0) {
                int stepped_dec = local_eos ? gtok : std::max(0, gtok - 1);
                uint32_t est_cached = (uint32_t)std::min(eng.max_ctx_limit, local_ptok + stepped_dec);
                std::lock_guard<std::mutex> lk(vault_mu);
                live_cached_tokens = est_cached;
            }
            return out;
        };
        hk.vault_save = [&](const std::string& target_path) -> VaultOpResult {
            VaultOpResult vr{};
            if (save_kv_vault_atomic(eng, target_path, &vr)) {
                std::lock_guard<std::mutex> lk(vault_mu);
                live_cached_tokens = vr.tokens;
                if (active_vault_path.empty() || target_path == auto_save_path) {
                    active_vault_path = target_path;
                }
                if (target_path == auto_save_path || auto_save_path.empty()) {
                    last_saved_tokens = vr.tokens;
                }
            }
            return vr;
        };
        hk.vault_load = [&](const std::string& target_path) -> VaultOpResult {
            VaultOpResult vr{};
            if (load_kv_vault_checked(eng, target_path, &vr)) {
                std::lock_guard<std::mutex> lk(vault_mu);
                live_cached_tokens = vr.tokens;
                active_vault_path  = target_path;
                if (target_path == auto_save_path) {
                    last_saved_tokens = vr.tokens;
                }
            }
            return vr;
        };
        hk.maybe_auto_save_vault = [&]() {
            if (auto_save_path.empty() || auto_save_delta == 0u) return;
            uint32_t cur_cached = 0u;
            uint32_t cur_saved  = 0u;
            {
                std::lock_guard<std::mutex> lk(vault_mu);
                cur_cached = live_cached_tokens;
                cur_saved  = last_saved_tokens;
            }
            if (cur_cached == 0u) return;
            const uint32_t first_min = std::min<uint32_t>(256u, auto_save_delta);
            const bool should_save = (cur_saved == 0u)
                                         ? (cur_cached >= first_min)
                                         : (cur_cached >= cur_saved + auto_save_delta);
            if (!should_save) return;
            VaultOpResult vr{};
            if (save_kv_vault_atomic(eng, auto_save_path, &vr)) {
                std::lock_guard<std::mutex> lk(vault_mu);
                live_cached_tokens = vr.tokens;
                last_saved_tokens  = vr.tokens;
                active_vault_path  = auto_save_path;
            }
        };
        return serve_tiered_http(hk);
    }

    // Mode 3: Benchmark mode (`bench` or `--bench`)
    if (opt.is_bench_cmd) {
        std::string user_p = cli_prompt.empty()
                                 ? "Write a clear, concise explanation of how sparse mixture-of-experts models scale neural networks efficiently."
                                 : cli_prompt;
        int gen_n = (opt.max_tok > 0 && opt.max_tok < 32768) ? std::min(opt.max_tok, max_ctx) : 64;
        std::string fp = format_qwen4_msgs({{"user", user_p}}, false);
        double pf_tps = 0.0, dec_tps = 0.0;
        int gtok = 0, ptok = 0;
        eng.generate_stream(
            fp, gen_n,
            [](const std::string& s, int, double) {
                std::fwrite(s.data(), 1, s.size(), stdout);
                std::fflush(stdout);
                return true;
            },
            nullptr, pf_tps, dec_tps, gtok, &ptok);
        auto rep = eng.vk.vram_report();
        std::printf("\n[QWEN4 BENCH] prompt=%d tok (%.2f tok/s) | decode=%d tok (%.2f tok/s) | "
                    "VRAM=%.2f/%.2f GiB | HotExpertCache=%.1f%% (%u/%u slots)\n",
                    ptok, pf_tps, gtok, dec_tps, rep.total_used_gib, rep.total_hw_gib,
                    eng.vk.expert_cache().hit_rate() * 100.0,
                    eng.vk.expert_cache().used_slots(), eng.vk.expert_cache().capacity());
        std::fflush(stdout);
        if (!save_cli_vaults()) {
            return 1;
        }
        return 0;
    }

    // Mode 4: CLI single-prompt mode (--prompt or --prompt-file)
    if (!cli_prompt.empty()) {
        int gen_n = (opt.max_tok > 0) ? std::min(opt.max_tok, max_ctx) : 256;
        std::string fp = format_qwen4_msgs({{"user", cli_prompt}}, false);
        int reps = std::max(1, opt.dec_repeat);
        for (int rep = 0; rep < reps; ++rep) {
            if (reps > 1) std::printf("\n=== PASS %d/%d ===\n", rep + 1, reps);
            double pf_tps = 0.0, dec_tps = 0.0;
            int gtok = 0, ptok = 0;
            eng.generate_stream(
                fp, gen_n,
                [](const std::string& s, int, double) {
                    std::fwrite(s.data(), 1, s.size(), stdout);
                    std::fflush(stdout);
                    return true;
                },
                nullptr, pf_tps, dec_tps, gtok, &ptok);
            std::printf("\n");
            std::fflush(stdout);
        }
        if (!save_cli_vaults()) {
            return 1;
        }
        return 0;
    }

    std::printf("[QWEN4] Model loaded cleanly. Pass --prompt \"...\", --port 8080, --bench, or --verify-tokens \"1,2,3\".\n");
    return 0;
}

} // namespace orochi
