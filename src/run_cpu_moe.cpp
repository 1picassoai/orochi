// run_cpu_moe.cpp — Zero-Vulkan Pure-CPU Sparse-MoE CLI & HTTP Server (`orochi-cpu`)
// Standalone build (ZERO Vulkan SDK / ZERO Metal required):
//   Linux x86_64: g++ -O3 -std=c++17 -fno-rtti -mavx2 -mfma -mf16c -DOROCHI_CPU_STANDALONE -Isrc src/run_cpu_moe.cpp -pthread -o build/orochi-cpu
//   macOS ARM64:  clang++ -O3 -std=c++17 -fno-rtti -DOROCHI_CPU_STANDALONE -Isrc src/run_cpu_moe.cpp -pthread -o build/orochi-cpu

#include "cli_dispatch.hpp"
#include "engine/cpu_auto_tuner.hpp"
#include "engine/cpu_hardware_probe.hpp"
#include "engine/cpu_memory_preflight.hpp"
#include "engine/cpu_model_bridge.hpp"
#include "server/cpu_moe_server.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace orochi {

struct CpuCliConfig {
    std::string model_path;
    std::string draft_path;
    std::string models_dir;
    std::vector<std::string> alt_models; // "name=path[::draft_path]"
    std::string prompt;
    std::string host = "0.0.0.0";
    int port = 0;
    int max_tokens = 256;
    int max_ctx = 262144;
    int max_slots = 4;
    bool max_slots_set = false;
    int n_threads = 0;
    bool auto_tune = true;
    int draft_k = 5;
    bool draft_k_set = false;
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 20;
    bool spec_enabled = true;
    bool repack_dense = false;
    bool raw_prompt = false;
    bool verify_code = false;
    bool verify_set = false;
    bool verify_disabled = false;
    int  verify_max_patches = -1;
    bool cruise_enabled = true;
    bool cruise_set = false;
    int  cruise_threshold_tokens = 0; // 0 = use env/default (8192)
    std::string pack_policy; // "", "smart", "balanced", "aggressive", "high_prec", "none"
};

static std::vector<cpu_moe::RegisteredModel> build_model_registry(
    const CpuCliConfig& cfg, const std::string& active_name) {
    namespace fs = std::filesystem;
    std::vector<cpu_moe::RegisteredModel> regs;

    auto add_unique = [&](const std::string& name, const std::string& path, const std::string& draft) {
        if (name.empty() || path.empty()) return;
        for (auto& r : regs) {
            if (r.name == name) {
                if (!draft.empty()) r.draft_path = draft;
                return;
            }
        }
        cpu_moe::RegisteredModel rm;
        rm.name = name;
        rm.path = path;
        rm.draft_path = draft;
        rm.size_gb = cpu_moe::file_or_shards_size_gb(path);
        regs.push_back(std::move(rm));
    };

    // 1. Active primary model first
    if (!cfg.model_path.empty()) {
        add_unique(active_name, cfg.model_path, cfg.draft_path);
    }

    // 2. Explicit --alt-model <name=path[::draft_path]> entries
    for (const auto& spec : cfg.alt_models) {
        size_t eq = spec.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        std::string name = spec.substr(0, eq);
        std::string rest = spec.substr(eq + 1);
        std::string path = rest;
        std::string draft;
        size_t sep = rest.find("::");
        if (sep != std::string::npos) {
            path  = rest.substr(0, sep);
            draft = rest.substr(sep + 2);
        }
        add_unique(name, path, draft);
    }

    // 3. Optional --models-dir scan (top-level .gguf and 1-level subdirs)
    if (!cfg.models_dir.empty()) {
        std::error_code ec;
        auto scan_entry = [&](const fs::path& p) {
            if (!fs::is_regular_file(p, ec)) return;
            std::string fn = p.filename().string();
            if (fn.size() <= 5 || fn.substr(fn.size() - 5) != ".gguf") return;
            // Skip secondary split shards (-00002-of-...)
            auto ofp = fn.rfind("-of-");
            if (ofp != std::string::npos && ofp >= 6 && fn[ofp - 6] == '-') {
                int idx = std::atoi(fn.substr(ofp - 5, 5).c_str());
                if (idx > 1) return;
            }
            std::string stem = p.stem().string();
            add_unique(stem, p.string(), "");
        };
        if (fs::is_directory(cfg.models_dir, ec)) {
            for (const auto& e : fs::directory_iterator(cfg.models_dir, ec)) {
                if (e.is_regular_file(ec)) {
                    scan_entry(e.path());
                } else if (e.is_directory(ec)) {
                    for (const auto& sub : fs::directory_iterator(e.path(), ec)) {
                        scan_entry(sub.path());
                    }
                }
            }
        }
    }
    return regs;
}

static int run_cpu_moe_impl(const CpuCliConfig& cfg) {
    using namespace orochi::cpu_moe;

    std::string primary_path = cfg.model_path;
    std::string primary_draft = cfg.draft_path;
    std::string primary_name;

    // Allow launching with only --alt-model if no positional -m was passed
    if (primary_path.empty() && !cfg.alt_models.empty()) {
        const auto& spec = cfg.alt_models[0];
        size_t eq = spec.find('=');
        if (eq != std::string::npos) {
            primary_name = spec.substr(0, eq);
            std::string rest = spec.substr(eq + 1);
            size_t sep = rest.find("::");
            if (sep != std::string::npos) {
                primary_path  = rest.substr(0, sep);
                primary_draft = rest.substr(sep + 2);
            } else {
                primary_path = rest;
            }
        }
    }

    if (primary_path.empty()) {
        std::fprintf(stderr, "[OROCHI-CPU ERR] No model path specified.\n");
        return 1;
    }

    CpuRuntimeConfig rt = CpuRuntimeConfig::from_env();
    int resolved_threads = cfg.n_threads;
    int resolved_draft_k = cfg.draft_k;

    // Pre-flight Hardware <-> Model Bridge assessment (L3-bypassed DRAM probe + GGUF header inspection)
    const HardwareProfile hw = probe_hardware(primary_path, true);
    const ModelProfile mp = inspect_gguf_model_profile(primary_path);
    if (mp.valid) {
        const BridgeReport rep = evaluate_hardware_model_bridge(hw, mp, 20.0);
        std::fputs(rep.summary_banner().c_str(), stdout);
        std::fflush(stdout);
        if (resolved_threads <= 0 && cfg.auto_tune) {
            resolved_threads = rep.recommended_threads;
        } else if (resolved_threads <= 0) {
            resolved_threads = std::max(1, std::min(8, hw.effective_cores));
        }
    } else if (resolved_threads <= 0 && cfg.auto_tune) {
        resolved_threads = (hw.best_bw_threads > 0)
            ? hw.best_bw_threads
            : CpuAutoTuner::run().selected_threads;
    } else if (resolved_threads <= 0) {
        resolved_threads = std::max(1, std::min(8, hw.effective_cores));
    }
    rt.n_threads    = std::max(1, resolved_threads);
    rt.max_ctx      = std::max(64, std::min(1048576, cfg.max_ctx > 0 ? cfg.max_ctx : 262144));
    const int resolved_slots = cfg.max_slots_set ? cfg.max_slots : (rt.max_slots_from_env ? rt.max_slots : cfg.max_slots);
    rt.max_slots    = std::clamp(resolved_slots > 0 ? resolved_slots : 4, 1, CPU_MAX_SLOTS_HARD);
    rt.spec_enabled     = cfg.spec_enabled;
    rt.draft_k          = std::max(1, std::min(8, resolved_draft_k));
    rt.draft_k_explicit = cfg.draft_k_set;
    if (cfg.repack_dense) rt.repack_4row = true;
    // Default to `none` (100% untouched full-precision GGUF Q8_0/Q6_K dense Attention, DeltaNet,
    // SharedMLP, and lm_head — zero coding-quality loss on multi-constraint tasks).
    // Override explicitly with `--pack none|balanced|aggressive|high_prec` or `OROCHI_CPU_PACK=...`.
    if (!cfg.pack_policy.empty()) {
        rt.pack_policy = parse_pack_policy(cfg.pack_policy.c_str(), CpuPackPolicy::NONE);
    }
    if (cfg.verify_set) {
        rt.verify_code     = cfg.verify_code;
        rt.verify_disabled = cfg.verify_disabled;
    }
    if (cfg.verify_max_patches >= 0) {
        rt.verify_max_patches = std::clamp(cfg.verify_max_patches, 0, 8);
    }
    if (cfg.cruise_set) {
        rt.cruise_enabled = cfg.cruise_enabled;
    }
    if (cfg.cruise_threshold_tokens > 0) {
        rt.cruise_threshold_tokens = std::clamp(cfg.cruise_threshold_tokens, 128, 262144);
    }

    CpuSpeculativeSession session;
    session.runtime_config = rt;
    session.n_threads      = rt.n_threads;
    session.max_ctx        = rt.max_ctx;
    session.max_slots      = rt.max_slots;
    session.spec_enabled   = rt.spec_enabled;
    session.draft_k        = rt.draft_k;
    session.repack_dense   = rt.repack_4row;
    session.set_code_verifier(create_code_verifier(rt));

    // Resolve OROCHI_SPEC_HEAD_PATH / OROCHI_MTP_PATH ONCE for the primary model only
    // (so /api/switch to an --alt-model with empty draft_path never inherits a stale env draft!)
    if (primary_draft.empty() && !rt.spec_head_path.empty()) {
        primary_draft = rt.spec_head_path;
    }
    MemoryPreflightGuard::check_and_warn(primary_path, primary_draft);

    if (!session.load_models(primary_path, primary_draft, primary_name)) {
        std::fprintf(stderr, "[OROCHI-CPU ERR] Failed to load %s\n", primary_path.c_str());
        return 1;
    }

    // Server mode (--port <N>)
    if (cfg.port > 0) {
        CpuCliConfig reg_cfg = cfg;
        reg_cfg.model_path = primary_path;
        reg_cfg.draft_path = primary_draft;
        auto registry = build_model_registry(reg_cfg, session.active_name);
        CpuMoeHttpServer server(session, std::move(registry), create_code_verifier(rt));
        return server.serve(cfg.host, cfg.port);
    }

    // CLI single-prompt run / benchmark mode
    std::string prompt = cfg.prompt.empty()
        ? "Write a clean Python function to compute the nth Fibonacci number."
        : cfg.prompt;
    std::string formatted = prompt;
    if (!cfg.raw_prompt) {
        formatted = session.format_messages({{"user", prompt}}, false);
    }

    std::printf("\n--- Prompt ---\n%s\n--- Output ---\n", prompt.c_str());
    std::fflush(stdout);

    auto res = session.generate(
        formatted, cfg.max_tokens > 0 ? cfg.max_tokens : 256,
        cfg.temp, cfg.top_p, cfg.top_k, {},
        [](const std::string& piece, int /*tok_id*/) -> bool {
            std::fputs(piece.c_str(), stdout);
            std::fflush(stdout);
            return true;
        });

    if (rt.verify_code && session.verifier() && session.verifier()->is_enabled()) {
        std::printf("\n\n--- Compiler Sandbox Verify ---\n");
        std::fflush(stdout);
        auto vres = session.verify_reply(
            res.text, prompt,
            [](const std::string& status_msg) {
                std::printf("[OROCHI-CPU VERIFY] %s\n", status_msg.c_str());
                std::fflush(stdout);
            });
        if (vres.stats.ran) {
            if (vres.modified) {
                std::printf("\n--- Verified & Patched Output ---\n%s\n", vres.final_text.c_str());
            }
            std::printf("[OROCHI-CPU VERIFY] %s | attempts=%d patches=%d rollbacks=%d wall=%.0fms\n",
                        vres.stats.badge.c_str(),
                        vres.stats.compile_attempts,
                        vres.stats.patches_applied,
                        vres.stats.rollbacks,
                        vres.stats.wall_ms);
            std::fflush(stdout);
        }
    }

    if (cfg.spec_enabled) {
        std::printf("\n\n[OROCHI-CPU BENCH] Generated %d tokens | Prefill: %.2f tok/s (TTFT %.1f ms) | Decode: %.2f tok/s | "
                    "Spec(%s, K=%d): acc=%.1f%% (%llu/%llu) avg=%.2f tok/step (draft=%.0fms verify=%.0fms) | ISA: %s | Threads: %d\n",
                    res.generated_tokens, res.prefill_tps, res.ttft_ms, res.decode_tps,
                    session.spec_mode_str().c_str(), session.draft_k,
                    res.spec_stats.acceptance_rate * 100.0,
                    (unsigned long long)res.spec_stats.total_accepted,
                    (unsigned long long)res.spec_stats.total_drafted,
                    res.spec_stats.avg_tokens_per_step > 0.0 ? res.spec_stats.avg_tokens_per_step : 1.0,
                    res.spec_stats.total_draft_ms, res.spec_stats.total_verify_ms,
                    cpu_isa_name(), session.n_threads);
    } else {
        std::printf("\n\n[OROCHI-CPU BENCH] Generated %d tokens | Prefill: %.2f tok/s (TTFT %.1f ms) | Decode: %.2f tok/s | "
                    "Spec: OFF | ISA: %s | Threads: %d\n",
                    res.generated_tokens, res.prefill_tps, res.ttft_ms, res.decode_tps,
                    cpu_isa_name(), session.n_threads);
    }
    return 0;
}

int run_cpu_moe(const CliOptions& opt) {
    CpuCliConfig cfg;
    cfg.model_path = opt.spec;
    cfg.draft_path = opt.draft_path;
    cfg.models_dir = opt.models_dir;
    cfg.host       = opt.host.empty() ? "0.0.0.0" : opt.host;
    cfg.port       = opt.port > 0 ? opt.port : (opt.is_serve_cmd ? 8080 : 0);
    cfg.prompt     = opt.prompt;
    if (cfg.prompt.empty() && !opt.prompt_file.empty()) {
        std::ifstream ifs(opt.prompt_file);
        if (ifs) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            cfg.prompt = oss.str();
        }
    }
    cfg.max_tokens    = (opt.max_tok > 0 && opt.max_tok < 32768) ? opt.max_tok : 256;
    cfg.max_ctx       = (opt.ctx > 0) ? std::min(1048576, opt.ctx) : 262144;
    cfg.max_slots     = opt.slots_set ? std::clamp(opt.slots, 1, 16) : 4;
    cfg.max_slots_set = opt.slots_set;
    cfg.n_threads     = (opt.threads > 0) ? opt.threads : 0;
    cfg.auto_tune     = (cfg.n_threads <= 0);
    cfg.temp          = opt.temp_set ? opt.temp : 0.0f;
    cfg.spec_enabled  = opt.spec_set ? opt.enable_spec : true;
    return run_cpu_moe_impl(cfg);
}

} // namespace orochi

#ifdef OROCHI_CPU_STANDALONE
static void print_usage(const char* prog) {
    std::printf("OROCHI-CPU v" OROCHI_VERSION " (Zero-Vulkan Pure-CPU Sparse-MoE Engine · %s)\n",
                orochi::cpu_moe::cpu_isa_name());
    std::printf("Supports: Qwen4-35B-A3B (qwen4exp), Qwen2/3/3.5/3.6 (MoE & Dense), Gemma 2/3/4, GLM-4/4.5, Llama, Mistral/Mixtral, & Generic GGUFs\n\n");
    std::printf("Usage:\n");
    std::printf("  %s probe [<model.gguf>] [--target-tps 20]\n", prog);
    std::printf("  %s [run|bench] <model.gguf> [--prompt \"...\"] [--max-tokens 64] [--ctx 262144] [--threads auto|<N>] [--auto-tune|--no-auto-tune]\n", prog);
    std::printf("      [--spec | --no-spec] [--draft|--dflash <dflash.gguf|mtp.gguf|mtp.omtp|draft.gguf>] [--draft-k 4] [--pack none|smart|balanced|aggressive|high_prec]\n");
    std::printf("      [--compile true|false | --no-compile | --verify true|false] [--verify-max-patches 0] [--cruise | --no-cruise] [--cruise-tokens 8192] [--temp 0.0] [--raw]\n");
    std::printf("  %s serve <model.gguf> --port 8080 [--host 0.0.0.0] [--slots 4] [--ctx 262144..1048576] [--threads auto|<N>] [--pack none|smart|balanced|aggressive|high_prec]\n", prog);
    std::printf("      [--compile true|false | --no-compile | --verify true|false] [--verify-max-patches 0] [--cruise | --no-cruise] [--cruise-tokens 8192] [--draft <mtp.gguf|mtp.omtp|draft.gguf>] [--models-dir <dir>]\n");
    std::printf("      [--alt-model \"Name=/path/model.gguf[::/path/mtp_or_draft.gguf]\"]\n");
}

static int run_probe_cmd(const std::string& model_path, double target_tps) {
    using namespace orochi::cpu_moe;
    const double floor_tps = (target_tps > 0.0) ? target_tps : 20.0;
    if (model_path.empty()) {
        const HardwareProfile hw = probe_hardware("", true);
        std::printf("+----------------------------------------------------------------------+\n");
        std::printf("|  OROCHI-CPU HARDWARE PROFILE                                         |\n");
        std::printf("+----------------------------------------------------------------------+\n");
        std::printf("  Hardware : %s (%s)\n", hw.cpu_brand.c_str(), hw.isa_name.c_str());
        std::printf("  Topology : %d eff cores (%d phys / %d logical, %d NUMA, L3 %.0f MiB)\n",
                    hw.effective_cores, hw.physical_cores, hw.logical_threads,
                    hw.numa_nodes, hw.l3_cache_mib);
        std::printf("  Memory   : %.1f GiB avail / %.1f GiB total | True DRAM BW: %.1f GB/s @ %dT\n",
                    hw.avail_ram_gib, hw.total_ram_gib,
                    hw.true_dram_bw_gbs, hw.best_bw_threads);
        std::printf("  Compute  : ~%.0f GFLOP/s est | Probe time: %.0f ms\n",
                    hw.peak_gflops_est, hw.probe_elapsed_ms);
        std::printf("+----------------------------------------------------------------------+\n");
        std::fflush(stdout);
        return 0;
    }

    const HardwareProfile hw = probe_hardware(model_path, true);
    const ModelProfile mp = inspect_gguf_model_profile(model_path);
    if (!mp.valid) {
        std::fprintf(stderr, "[OROCHI-CPU PROBE ERR] %s\n", mp.error.c_str());
        return 1;
    }
    const BridgeReport rep = evaluate_hardware_model_bridge(hw, mp, floor_tps);
    std::fputs(rep.summary_banner().c_str(), stdout);
    std::fflush(stdout);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { print_usage(argv[0]); return 0; }

    orochi::CpuCliConfig cfg;
    cfg.max_tokens = 64;
    cfg.n_threads  = 0;
    bool want_serve = false;
    bool want_probe = false;
    double target_tps = 20.0;

    int i = 1;
    if (i < argc) {
        std::string cmd = argv[i];
        if (cmd == "probe") {
            want_probe = true;
            ++i;
            if (i < argc && argv[i][0] != '-') cfg.model_path = argv[i++];
        } else if (cmd == "run" || cmd == "bench") {
            ++i;
            if (i < argc && argv[i][0] != '-') cfg.model_path = argv[i++];
        } else if (cmd == "serve") {
            want_serve = true;
            ++i;
            if (i < argc && argv[i][0] != '-') cfg.model_path = argv[i++];
        } else if (argv[i][0] != '-') {
            cfg.model_path = argv[i++];
        }
    }

    for (; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--target-tps" && i + 1 < argc) target_tps = std::strtod(argv[++i], nullptr);
        else if (a.rfind("--target-tps=", 0) == 0) target_tps = std::strtod(a.c_str() + 13, nullptr);
        else if ((a == "-m" || a == "--model") && i + 1 < argc) cfg.model_path = argv[++i];
        else if ((a == "--draft" || a == "--dflash") && i + 1 < argc) cfg.draft_path = argv[++i];
        else if ((a == "--draft-k" || a == "--spec-k") && i + 1 < argc) { cfg.draft_k = std::atoi(argv[++i]); cfg.draft_k_set = true; }
        else if (a == "--auto-tune") { cfg.auto_tune = true; cfg.n_threads = 0; }
        else if (a == "--no-auto-tune") { cfg.auto_tune = false; }
        else if (a == "--spec") cfg.spec_enabled = true;
        else if (a == "--no-spec") cfg.spec_enabled = false;
        else if (a == "--verify" || a == "--compile") {
            bool en = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string v = argv[i + 1];
                for (char& ch : v) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
                if (v == "true" || v == "1" || v == "on" || v == "yes") { en = true; ++i; }
                else if (v == "false" || v == "0" || v == "off" || v == "no") { en = false; ++i; }
            }
            cfg.verify_code = en; cfg.verify_disabled = !en; cfg.verify_set = true;
        }
        else if (a.rfind("--verify=", 0) == 0 || a.rfind("--compile=", 0) == 0) {
            const size_t eq = a.find('=');
            bool en = orochi::cpu_moe::CpuRuntimeConfig::parse_bool_str(a.c_str() + eq + 1, false);
            cfg.verify_code = en; cfg.verify_disabled = !en; cfg.verify_set = true;
        }
        else if (a == "--no-verify" || a == "--no-compile") { cfg.verify_code = false; cfg.verify_disabled = true; cfg.verify_set = true; }
        else if (a == "--verify-max-patches" && i + 1 < argc) cfg.verify_max_patches = std::clamp(std::atoi(argv[++i]), 0, 8);
        else if (a == "--cruise") { cfg.cruise_enabled = true; cfg.cruise_set = true; }
        else if (a == "--no-cruise") { cfg.cruise_enabled = false; cfg.cruise_set = true; }
        else if (a == "--cruise-tokens" && i + 1 < argc) cfg.cruise_threshold_tokens = std::atoi(argv[++i]);
        else if (a == "--repack") cfg.repack_dense = true;
        else if (a == "--pack" && i + 1 < argc) cfg.pack_policy = argv[++i];
        else if (a == "--port" && i + 1 < argc) cfg.port = std::atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) cfg.host = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) cfg.models_dir = argv[++i];
        else if (a == "--alt-model" && i + 1 < argc) cfg.alt_models.push_back(argv[++i]);
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) cfg.prompt = argv[++i];
        else if ((a == "-n" || a == "--max-tokens" || a == "--tokens") && i + 1 < argc) cfg.max_tokens = std::atoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) cfg.max_ctx = std::atoi(argv[++i]);
        else if ((a == "--slots" || a == "--parallel" || a == "-np") && i + 1 < argc) {
            cfg.max_slots = std::clamp(std::atoi(argv[++i]), 1, 16);
            cfg.max_slots_set = true;
        }
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) {
            std::string val = argv[++i];
            if (val == "auto" || val == "0") {
                cfg.n_threads = 0;
                cfg.auto_tune = true;
            } else {
                cfg.n_threads = std::atoi(val.c_str());
                cfg.auto_tune = (cfg.n_threads <= 0);
            }
        }
        else if (a == "--temp" && i + 1 < argc) cfg.temp = std::strtof(argv[++i], nullptr);
        else if (a == "--top-p" && i + 1 < argc) cfg.top_p = std::strtof(argv[++i], nullptr);
        else if (a == "--top-k" && i + 1 < argc) cfg.top_k = std::atoi(argv[++i]);
        else if (a == "--raw") cfg.raw_prompt = true;
    }

    if (want_probe) {
        return run_probe_cmd(cfg.model_path, target_tps);
    }
    if (want_serve && cfg.port <= 0) cfg.port = 8080;
    if (cfg.model_path.empty() && cfg.alt_models.empty()) { print_usage(argv[0]); return 1; }
    return orochi::run_cpu_moe_impl(cfg);
}
#endif
