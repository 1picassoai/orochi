// run_metal.mm — Native Apple Silicon Metal CLI Entrypoint (probe, bench, run, serve)
#include "cli_dispatch.hpp"
#include "metal/metal_http.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

int run_probe_gpu() {
    return orochi_metal::MetalContext::probe_all_devices(false);
}

int run_probe_all_gpus() {
    return orochi_metal::MetalContext::probe_all_devices(true);
}

static std::string basename_of(const std::string& p) {
    size_t sl = p.find_last_of("/\\");
    return (sl != std::string::npos) ? p.substr(sl + 1) : p;
}

int run_metal(const CliOptions& opt) {
    @autoreleasepool {
        // Pre-bind HTTP listening socket BEFORE allocating 11+ GiB of GPU weights so a duplicate
        // `orochi serve` exits in 1ms instead of double-allocating RAM and ballooning macOS swap!
        int prebound_fd = -1;
        if (opt.is_serve_cmd || opt.port > 0) {
            int port = (opt.port > 0) ? opt.port : 8080;
            prebound_fd = orochi_metal::MetalHttpServer::bind_listen_socket(opt.host, port);
            if (prebound_fd < 0) {
                fprintf(stderr, "[OROCHI METAL] Port %d is already in use — aborting before model load.\n", port);
                return 1;
            }
        }

        const bool ctx_explicit = (opt.ctx > 0);
        int ctx_limit = ctx_explicit ? opt.ctx : 262144;
        int req_slots = std::clamp(opt.slots, 1, 32);
        int k_hot     = (opt.hot_neurons >= 0) ? opt.hot_neurons : 512;
        int warm_mode = (opt.warm_mode > 0) ? opt.warm_mode : 3;
        bool enable_spec = opt.spec_set ? opt.enable_spec : true;

        BpeTokenizer tok;
        orochi_metal::MetalEngine eng;
        uint64_t draft_reserve = opt.draft_path.empty() ? 0ULL : (1350ULL << 20);
        if (!eng.load(opt.spec, tok, ctx_limit, k_hot, warm_mode, opt.use_cache, draft_reserve, req_slots, ctx_explicit)) {
            if (prebound_fd >= 0) ::close(prebound_fd);
            return 1;
        }
        eng.default_cascade_pct = std::clamp(opt.cascade_pct, 10, 100);
        if (!opt.draft_path.empty()) {
            if (!eng.load_draft(opt.draft_path, opt.use_cache)) {
                if (prebound_fd >= 0) ::close(prebound_fd);
                return 1;
            }
        }

        // 1. SERVE mode (explicit `serve` OR `run --port N`)
        if (opt.is_serve_cmd || opt.port > 0) {
            int port = (opt.port > 0) ? opt.port : 8080;
            orochi_metal::MetalHttpServer srv(eng, tok, basename_of(opt.spec));
            return srv.serve(opt.host, port, prebound_fd);
        }

        // 2. BENCH mode: B=1 Raw Decode + B=8/B=16 Verify Peak + Real End-to-End Lossless Speculative Benchmark!
        if (opt.is_bench_cmd) {
            int n_tokens = (opt.max_tok > 0 && opt.max_tok < 32768) ? opt.max_tok : 96;
            printf("\n====================================================================\n");
            printf("  OROCHI-METAL M5 BENCHMARK (%s, %.2f GiB GPU)\n",
                   eng.mctx.gpu_name.c_str(), (double)eng.total_gpu_bytes() / 1073741824.0);
            printf("  Hot=%d (Q4) | Warm=S%d SoA | Attn(Q/G/O)=%s | MaxB=%d | %s",
                   eng.model.k_hot_used, eng.model.warm_mode_used,
                   eng.model.attn_big_fmt_used == 4 ? "Q4" : "S3", orochi_metal::METAL_MAX_B,
                   eng.mctx.has_metal4 ? "Metal 4.0 NA" : "Metal 3 Fallback");
            if (eng.model.down_is_transposed) {
                if (eng.default_cascade_pct < 100) printf(" | Cascade=%d%%", eng.default_cascade_pct);
                else printf(" | Dense 100%%");
            }
            if (eng.has_dflash) {
                printf(" | DFlash-2 (B=%d) + SAM", eng.effective_dflash_block_size());
            }
            printf("\n====================================================================\n");

            double b1_tps = 0.0;
            // (A) B=1 Raw Decode Benchmark (--no-spec)
            {
                eng.reset_state();
                std::vector<std::pair<std::string, std::string>> msgs = {
                    {"user", "Write a concise TypeScript RingBuffer<T> class with push, pop, and size."}
                };
                std::string prompt = format_chat_msgs(tok, eng.model.cfg, msgs, false);
                std::vector<int> ids = tok.encode(prompt);

                orochi_metal::GenOptions gopt;
                gopt.max_tokens = n_tokens;
                gopt.temp = 0.0f;
                gopt.repeat_penalty = 1.0f;
                gopt.enable_spec = false;
                gopt.cascade_pct = eng.default_cascade_pct;

                printf("\n[1/3] B=1 Raw Decode (%d tok, spec=OFF):\n", n_tokens);
                auto res = eng.generate_stream(ids, tok, gopt,
                    [](const std::string& piece, int, double, int) {
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                        std::fflush(stdout);
                    });
                b1_tps = res.dec_tps;
                double dt_dec = (res.dec_tps > 1e-6) ? ((double)res.gen_toks / res.dec_tps) : 1.0;
                double bw_gbs = ((double)eng.model.total_gpu_bytes * (double)res.gen_toks / std::max(1e-6, dt_dec)) / 1e9;
                printf("\n  -> B=1 Decode : %.2f tok/s (%.1f ms/tok | %.1f GB/s eff Metal BW)\n",
                       res.dec_tps, 1000.0 / std::max(1e-6, res.dec_tps), bw_gbs);
                printf("  -> Prefill    : %.1f tok/s (%d tokens)\n", res.pf_tps, res.prompt_toks);

                // (B) B=8 & B=16 Verify Peak Microbenchmark
                int dummy[orochi_metal::METAL_MAX_B];
                for (int i = 0; i < orochi_metal::METAL_MAX_B; ++i) dummy[i] = 10 * (i + 1);
                int dout[orochi_metal::METAL_MAX_B] = {};
                int pos = res.ctx_used;
                double ms_b1 = 1000.0 / std::max(1e-6, res.dec_tps);
                printf("\n[2/3] Batched Verify Peak (Single-Pass LM Head + %s GEMM):\n",
                       eng.mctx.has_metal4 ? "Metal 4 matmul2d" : "simdgroup_half8x8");
                for (int tb : {8, orochi_metal::METAL_MAX_B}) {
                    if (tb > orochi_metal::METAL_MAX_B) continue;
                    // Warmup 1 step
                    eng.forward_batch(dummy, tb, pos, false, dout, true);
                    auto tv0 = std::chrono::steady_clock::now();
                    constexpr int N_IT = 5;
                    for (int it = 0; it < N_IT; ++it) {
                        eng.forward_batch(dummy, tb, pos, false, dout, true);
                    }
                    double dt_vb = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count() / (double)N_IT;
                    double ms_vb = dt_vb * 1000.0;
                    printf("  -> B=%-2d Verify : %.1f ms/batch (%.2f tok/s peak | %.2fx B=1 latency)\n",
                           tb, ms_vb, (double)tb / std::max(1e-6, dt_vb),
                           ms_vb / std::max(1e-6, ms_b1));
                }
            }

            // (C1) When --draft is active: brand-new fresh prose + coding prompt (proves real DFlash-2 lossless speed on fresh text!)
            if (eng.has_dflash) {
                eng.reset_state();
                std::string fresh_prompt =
                    "Explain in 3 concise sentences why unified memory bandwidth bounds single-token LLM decode, "
                    "then write a clean Python LRUCache class with get and put methods.";
                std::vector<std::pair<std::string, std::string>> msgs = {{"user", fresh_prompt}};
                std::string prompt = format_chat_msgs(tok, eng.model.cfg, msgs, false);
                std::vector<int> ids = tok.encode(prompt);

                orochi_metal::GenOptions gopt;
                gopt.max_tokens = std::max(n_tokens, 160);
                gopt.temp = 0.0f;
                gopt.repeat_penalty = 1.0f;
                gopt.enable_spec = true;
                gopt.cascade_pct = eng.default_cascade_pct;

                printf("\n[3/3a] End-to-End DFlash-2 (B=%d) Fresh Prose/Coding Benchmark:\n",
                       eng.effective_dflash_block_size());
                auto res = eng.generate_stream(ids, tok, gopt,
                    [](const std::string& piece, int, double, int) {
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                        std::fflush(stdout);
                    });
                double sp = (b1_tps > 1e-6) ? (res.dec_tps / b1_tps) : 1.0;
                printf("\n  -> Fresh Text : %.2f tok/s (%.2fx vs B=1 | %d tok | draft_calls=%d, drafted=%d, accepted=%d [%.1f%%], avg_acc=%.2f)\n",
                       res.dec_tps, sp, res.gen_toks, res.spec.draft_calls, res.spec.draft_toks,
                       res.spec.accepted_toks, res.spec.accept_rate(), res.spec.avg_accept());
            }

            // (C2) Real End-to-End TypeScript Refactoring Benchmark (DFlash-2 + SAM or SAM B=16!)
            {
                eng.reset_state();
                std::string code_prompt =
                    "Refactor this TypeScript OrderBook class to add a `cancelOrder(orderId: string): boolean` method "
                    "and a `getBestBid(): OrderEntry | null` method, preserving all existing fields and types:\n"
                    "```ts\n"
                    "export interface OrderEntry {\n"
                    "  orderId: string;\n"
                    "  symbol: string;\n"
                    "  price: number;\n"
                    "  quantity: number;\n"
                    "  side: 'buy' | 'sell';\n"
                    "}\n"
                    "export class OrderBook {\n"
                    "  private bids: OrderEntry[] = [];\n"
                    "  private asks: OrderEntry[] = [];\n"
                    "  private byId: Map<string, OrderEntry> = new Map();\n"
                    "  addOrder(entry: OrderEntry): void {\n"
                    "    this.byId.set(entry.orderId, entry);\n"
                    "    if (entry.side === 'buy') {\n"
                    "      this.bids.push(entry);\n"
                    "      this.bids.sort((a, b) => b.price - a.price);\n"
                    "    } else {\n"
                    "      this.asks.push(entry);\n"
                    "      this.asks.sort((a, b) => a.price - b.price);\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                    "```\nReturn the complete updated class cleanly.";
                std::vector<std::pair<std::string, std::string>> msgs = {{"user", code_prompt}};
                std::string prompt = format_chat_msgs(tok, eng.model.cfg, msgs, false);
                std::vector<int> ids = tok.encode(prompt);

                orochi_metal::GenOptions gopt;
                gopt.max_tokens = std::max(n_tokens, 192);
                gopt.temp = 0.0f;
                gopt.repeat_penalty = 1.0f;
                gopt.enable_spec = true;
                gopt.cascade_pct = eng.default_cascade_pct;

                if (eng.has_dflash) {
                    printf("\n[3/3b] End-to-End DFlash-2 (B=%d) + SAM TypeScript Refactoring Benchmark:\n",
                           eng.effective_dflash_block_size());
                } else {
                    printf("\n[3/3] End-to-End O(1) SAM + B=%d Lossless Coding Benchmark:\n", orochi_metal::METAL_MAX_B);
                }
                auto res = eng.generate_stream(ids, tok, gopt,
                    [](const std::string& piece, int, double, int) {
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                        std::fflush(stdout);
                    });
                double sp = (b1_tps > 1e-6) ? (res.dec_tps / b1_tps) : 1.0;
                printf("\n  -> End-to-End : %.2f tok/s (%.2fx vs B=1 | %d tok | draft_calls=%d, drafted=%d, accepted=%d [%.1f%%], avg_acc=%.2f)\n",
                       res.dec_tps, sp, res.gen_toks, res.spec.draft_calls, res.spec.draft_toks,
                       res.spec.accepted_toks, res.spec.accept_rate(), res.spec.avg_accept());
            }
            printf("====================================================================\n");
            return 0;
        }

        // 3. Single-shot RUN mode (`--prompt "..."`)
        if (!opt.prompt.empty()) {
            std::vector<std::pair<std::string, std::string>> msgs = {{"user", opt.prompt}};
            std::string formatted = format_chat_msgs(tok, eng.model.cfg, msgs, false);
            std::vector<int> ids = tok.encode(formatted);

            orochi_metal::GenOptions gopt;
            gopt.max_tokens = (opt.max_tok > 0) ? opt.max_tok : 2048;
            gopt.temp = opt.temp_set ? opt.temp : 0.0f;
            gopt.enable_spec = enable_spec;
            gopt.cascade_pct = eng.default_cascade_pct;

            auto res = eng.generate_stream(ids, tok, gopt,
                [](const std::string& piece, int, double, int) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                });
            printf("\n\n[OROCHI METAL] pf=%d tok @ %.1f tok/s | gen=%d tok @ %.2f tok/s | spec=+%d (avg=%.2f) | conf_fb=%d (%.1f%%)\n",
                   res.prompt_toks, res.pf_tps, res.gen_toks, res.dec_tps,
                   res.spec.accepted_toks, res.spec.avg_accept(),
                   res.conf_fallbacks, res.gen_toks > 0 ? (100.0 * res.conf_fallbacks / res.gen_toks) : 0.0);
            return 0;
        }

        // 4. Interactive Multi-Turn REPL (with stateful KV-cache prefix reuse!)
        printf("\n=== OROCHI-Metal Interactive REPL (%s · %.2f GiB GPU · Spec=%s · Cascade=%d%%) ===\n",
               eng.mctx.gpu_name.c_str(), (double)eng.total_gpu_bytes() / 1073741824.0,
               !enable_spec ? "OFF" : (eng.has_dflash ? "DFlash-2 + SAM" : "SAM B=16"),
               eng.default_cascade_pct);
        printf("Type your message (or /reset, /quit):\n\n");
        std::vector<std::pair<std::string, std::string>> history;
        std::string line;
        while (true) {
            printf("> ");
            fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "/quit" || line == "/exit" || line == "exit" || line == "quit") break;
            if (line == "/reset") {
                history.clear();
                eng.reset_state();
                printf("[KV-Cache reset]\n\n");
                continue;
            }
            if (line.empty()) continue;

            history.push_back({"user", line});
            std::string formatted = format_chat_msgs(tok, eng.model.cfg, history, false);
            std::vector<int> ids = tok.encode(formatted);

            orochi_metal::GenOptions gopt;
            gopt.max_tokens = (opt.max_tok > 0) ? opt.max_tok : 2048;
            gopt.temp = opt.temp_set ? opt.temp : 0.0f;
            gopt.enable_spec = enable_spec;
            gopt.cascade_pct = eng.default_cascade_pct;

            auto res = eng.generate_stream(ids, tok, gopt,
                [](const std::string& piece, int, double, int) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                });
            history.push_back({"assistant", res.text});
            printf("\n\n[%.2f tok/s | pf=%.1f t/s (cached %d) | spec=+%d | ctx=%d/%d]\n\n",
                   res.dec_tps, res.pf_tps, res.kv_reused, res.spec.accepted_toks,
                   res.ctx_used, eng.max_ctx());
        }
        return 0;
    }
}

} // namespace orochi
