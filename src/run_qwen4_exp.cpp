// run_qwen4_exp.cpp — Isolated translation unit for Qwen/Qwen3.8-Flash-Next (180B Raw Official BF16, qwen4_exp_text)
// Pure C++17 + Vulkan 1.2 + Multi-Threaded AVX2/FMA CPU Cold Experts + Zero-RAM NVMe PLE
#include "cli_dispatch.hpp"
#include "embedded_spv.hpp"
#include "engine/tiered_common.hpp"
#include "qwen4_exp/qwen4_engine.hpp"
#include "server/tiered_http.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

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
                out += "<|im_start|>assistant\n" + orochi::tiered::strip_think_blocks(m.second) + "<|im_end|>\n";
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
        char hbuf[512];
        std::snprintf(hbuf, sizeof(hbuf),
            "{\"status\":\"ok\",\"version\":\"0.3.5\",\"moloch\":\"0.1\",\"model\":\"%s\","
            "\"vram_gib\":%.2f,\"max_ctx\":%d,\"active_experts\":%d,\"hot_expert_slots\":%u,"
            "\"cuda_pct\":0,\"drop_thinking\":true,\"dp4a\":false,\"prefill_b\":16}",
            mlabel.c_str(), rep.total_used_gib, eng.max_ctx_limit,
            eng.cfg.num_experts_per_tok, rep.hot_expert_slots);

        TieredHttpAdapter hk;
        hk.host           = opt.host;
        hk.port           = listen_port;
        hk.mlabel         = mlabel;
        hk.chat_id        = "chatcmpl-qwen4";
        hk.health_json    = hbuf;
        hk.size_bytes     = 360000000000ULL;
        hk.max_ctx        = eng.max_ctx_limit;
        hk.vram_gib       = rep.total_used_gib;
        hk.total_vram_gib = rep.total_hw_gib;
        hk.engram_active  = !eng.ple_layers.empty();
        hk.format_msgs    = format_qwen4_msgs;
        hk.set_temp       = [&](float t) { eng.samp_temp = t; };
        hk.reset_state    = [&]() { eng.reset_state(); };
        hk.generate_stream = [&](const std::string& fp, int mt,
                                 std::function<bool(const std::string&, int, double)> on_p,
                                 std::function<bool(int, int)> on_pf,
                                 double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
            return eng.generate_stream(fp, mt, std::move(on_p), std::move(on_pf),
                                       pf_tps, dec_tps, gtok, ptok, heos);
        };
        return serve_tiered_http(hk);
    }

    // Mode 3: Benchmark mode (`bench` or `--bench`)
    if (opt.is_bench_cmd) {
        std::string user_p = opt.prompt.empty()
                                 ? "Write a clear, concise explanation of how sparse mixture-of-experts models scale neural networks efficiently."
                                 : opt.prompt;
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
        return 0;
    }

    // Mode 4: CLI single-prompt mode (--prompt)
    if (!opt.prompt.empty()) {
        int gen_n = (opt.max_tok > 0) ? std::min(opt.max_tok, max_ctx) : 256;
        std::string fp = format_qwen4_msgs({{"user", opt.prompt}}, false);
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
        return 0;
    }

    std::printf("[QWEN4] Model loaded cleanly. Pass --prompt \"...\", --port 8080, --bench, or --verify-tokens \"1,2,3\".\n");
    return 0;
}

} // namespace orochi
