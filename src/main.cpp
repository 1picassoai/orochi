// main.cpp — OROCHI Native v0.3.7 Single-Binary CLI Entrypoint & Lightweight Dispatcher
// Modular Translation Units (build/obj/*.o):
//   src/main.cpp                - CLI parsing + GGUF shard arch sniffer (zero Vulkan/engine headers)
//   src/server/tiered_http.cpp  - Unified HTTP/Web UI/SSE server + single OROCHI_CHAT_UI_HTML copy
//   src/run_dsv41.cpp           - DeepSeek-V4.1-Flash-1214 (763B) Pure Vulkan 1.2 + AVX-512 engine
//   src/run_qwen35.cpp          - Qwen3.5-397B-A17B Pure Vulkan 1.2 + AVX-512 engine
//   src/run_dense.cpp           - DenseVulkanEngine + Persistent Repo Brains (.orokv) + Ollama API
//   build/embedded_spv.cpp      - Single copy of all SPIR-V compute shaders (extern const)
#include "cli_dispatch.hpp"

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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace orochi;

static bool file_exists(const std::string& p) {
#ifdef _WIN32
    DWORD a = GetFileAttributesA(p.c_str());
    return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) == 0);
#else
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

static std::vector<std::string> discover_gguf_shards(const std::string& path) {
    namespace fs = std::filesystem;
    std::vector<std::string> res;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        for (const auto& e : fs::directory_iterator(path, ec)) {
            if (!e.is_regular_file(ec)) continue;
            std::string fn = e.path().filename().string();
            if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf" &&
                fn.find("Engram") == std::string::npos && fn.find("engram") == std::string::npos &&
                fn.find("dspark") == std::string::npos) {
                res.push_back(e.path().string());
            }
        }
        std::sort(res.begin(), res.end());
        return res;
    }
    auto p = path.rfind("-of-");
    if (p != std::string::npos && p >= 6 && path[p - 6] == '-') {
        std::string prefix = path.substr(0, p - 5);
        std::string suffix = path.substr(p);
        int total = std::atoi(path.substr(p + 4, 5).c_str());
        for (int i = 1; i <= total; ++i) {
            char buf[16]; std::snprintf(buf, sizeof(buf), "%05d", i);
            std::string cand = prefix + buf + suffix;
            if (fs::exists(cand, ec)) res.push_back(cand);
        }
        if (!res.empty()) return res;
    }
    res.push_back(path);
    return res;
}

static void print_usage(const char* prog) {
#ifdef OROCHI_METAL
    std::printf("OROCHI Native v" OROCHI_VERSION " (Apple Silicon Metal 4 · Strict Q3+/Q4 SoA S3_G128 · O(1) SAM B=16 Spec · OpenAI/Anthropic API)\n");
    std::printf("Usage:\n");
    std::printf("  %s probe [--all]\n", prog);
    std::printf("  %s bench <model.gguf> [--hot 512] [--warm 3|23|2] [--cascade 20|dense] [--tokens 96] [--ctx 16384] [--no-cache]\n", prog);
    std::printf("  %s run   <model.gguf> [--prompt \"...\"] [--max-tokens 2048] [--ctx 16384] [--temp 0.0] [--spec|--no-spec] [--cascade 20|dense]\n", prog);
    std::printf("  %s serve <model.gguf> [--port 8080] [--host 0.0.0.0] [--slots 1] [--hot 512] [--warm 3|23|2] [--cascade 20|dense] [--ctx 16384]\n", prog);
    std::printf("  %s -m <model.gguf> --port 8080 [-c 16384] [--slots 1]\n", prog);
#else
    std::printf("OROCHI Native v" OROCHI_VERSION " (Pure C++17 + Vulkan 1.2 · Qwen3.8 180B 1M Context + .orokv Vault · Dual-Hemisphere ONI DRIFT · OpenAI + Ollama API)\n");
    std::printf("Usage:\n");
    std::printf("  %s probe [--all]\n", prog);
    std::printf("  %s run|serve <model.gguf|dir> --gpus 0,1,2,3|all [--tp|--pp] [--prompt \"...\"] [--port 8080] [--ctx 8192]\n", prog);
    std::printf("  %s pack <model.gguf|hf-repo|local-dir> <repo-dir-or-file> -o <repo.orokv> [--ctx 65536] [--max-tokens 60000]\n", prog);
    std::printf("  %s run <model.gguf|hf-repo|local-dir> --brain <repo.orokv> --port 8080 [--host 0.0.0.0] [--ctx 65536] [--vram-reserve <GiB>]\n", prog);
    std::printf("  %s run <model.gguf|hf-repo|local-dir> --prompt \"...\" [--brain <repo.orokv>] [--kv-vault <session.orokv>] [--max-tokens 512] [--ctx 16384] [--temp 0.0] [--vram-reserve <GiB>]\n", prog);
    std::printf("  %s serve <model.gguf|hf-repo|local-dir> --port 8080 [--slots 1..32] [--ctx 1048576] [--kv-vault <session.orokv>] [--models-dir <dir>] [--brains-dir <dir>] [--vram-reserve <GiB>]\n", prog);
    std::printf("  %s -m <model.gguf> --port 8080 [-c 32768] [--slots 1..32] [--vram-reserve <GiB>]    (llama-server compatible flags)\n", prog);
    std::printf("  %s decide <hf-repo-or-local-dir> --request '<json-or-@file>' [--repeat 1]\n", prog);
    std::printf("  %s drift --left <m1> --right <m2> [--split 0.5] [--left-gpu N] [--right-gpu N] [--left-vram-gb X] [--right-vram-gb Y] [--vram-reserve <GiB>] [--mode full|fast|left|right] [--rounds 3] [--ctx 16384] [--port 8080] [--prompt \"...\"]\n", prog);
    std::printf("Options:\n");
    std::printf("  --slots <1..32>        Concurrent user slots for true continuous batching (aliases: --parallel, -np; env: OROCHI_SLOTS)\n");
    std::printf("  --vram-reserve <GiB>   Reserve VRAM headroom for OS/WDDM/other apps (decimal GiB, e.g. 1.2; env: OROCHI_VRAM_RESERVE_GB)\n");
#endif
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#elif defined(__linux__)
    struct stat nv_st{};
    if (!std::getenv("VK_ICD_FILENAMES") && stat("/dev/nvidiactl", &nv_st) == 0 && file_exists("/etc/vulkan/icd.d/nvidia_icd.json")) {
        setenv("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json", 0);
    }
#endif

    if (argc >= 2 && (std::string(argv[1]) == "probe" || std::string(argv[1]) == "--probe")) {
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--all" || std::string(argv[i]) == "-a") {
                return run_probe_all_gpus();
            }
        }
        return run_probe_gpu();
    }
    if (argc >= 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        print_usage(argv[0]);
        return 0;
    }
    if (argc >= 2 && (std::string(argv[1]) == "-v" || std::string(argv[1]) == "--version")) {
        std::printf("OROCHI v" OROCHI_VERSION "\n");
        return 0;
    }
#ifndef OROCHI_METAL
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpus") == 0 || std::strcmp(argv[i], "--tp") == 0 || std::strcmp(argv[i], "--pp") == 0) {
            return run_mgpu_cli(argc, argv);
        }
    }
#endif

    CliOptions opt;
    opt.prog = argv[0];

    int hw_threads = std::max(1, (int)std::thread::hardware_concurrency());
#ifdef __linux__
    if (FILE* cf = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {
        long long q = 0, p = 0;
        if (std::fscanf(cf, "%lld %lld", &q, &p) == 2 && q > 0 && p > 0) {
            int cg = std::max(1, (int)(q / p));
            if (cg < hw_threads) hw_threads = cg;
        }
        std::fclose(cf);
    } else if (FILE* fq = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
        long long q = 0, p = 100000;
        if (std::fscanf(fq, "%lld", &q) == 1 && q > 0) {
            if (FILE* fp = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
                long long pv = 0;
                if (std::fscanf(fp, "%lld", &pv) == 1 && pv > 0) p = pv;
                std::fclose(fp);
            }
            int cg = std::max(1, (int)(q / p));
            if (cg < hw_threads) hw_threads = cg;
        }
        std::fclose(fq);
    }
#endif
    opt.threads = std::min(16, hw_threads);

    int arg_i = 1;
    if (argc >= 2) {
        std::string cmd = argv[1];
        if (cmd == "run" || cmd == "serve" || cmd == "bench") {
            if (cmd == "serve") opt.is_serve_cmd = true;
            if (cmd == "bench") opt.is_bench_cmd = true;
            arg_i = 2;
            if (arg_i < argc && argv[arg_i][0] != '-') opt.spec = argv[arg_i++];
        } else if (cmd == "pack") {
            opt.is_pack_cmd = true;
            arg_i = 2;
            if (arg_i < argc && argv[arg_i][0] != '-') opt.spec = argv[arg_i++];
            if (arg_i < argc && argv[arg_i][0] != '-') opt.pack_source = argv[arg_i++];
        } else if (cmd == "decide") {
            opt.is_decide_cmd = true;
            arg_i = 2;
            if (arg_i < argc && argv[arg_i][0] != '-') opt.spec = argv[arg_i++];
        } else if (cmd == "drift") {
            opt.is_drift_cmd = true;
            arg_i = 2;
        }
    }

    for (int i = arg_i; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) opt.spec = argv[++i];
        else if ((a == "-o" || a == "--output") && i + 1 < argc) opt.pack_out = argv[++i];
        else if (a == "--source" && i + 1 < argc) opt.pack_source = argv[++i];
        else if (a == "--brain" && i + 1 < argc) opt.brain_path = argv[++i];
        else if (a == "--brains-dir" && i + 1 < argc) opt.brains_dir = argv[++i];
        else if ((a == "--prompt" || a == "-p") && i + 1 < argc) opt.prompt = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) opt.prompt_file = argv[++i];
        else if (a == "--kv-vault" && i + 1 < argc) opt.kv_vault_path = argv[++i];
        else if (a == "--save-kv" && i + 1 < argc) opt.save_kv_path = argv[++i];
        else if (a == "--load-kv" && i + 1 < argc) opt.load_kv_path = argv[++i];
        else if (a == "--request" && i + 1 < argc) opt.dec_req = argv[++i];
        else if (a == "--repeat" && i + 1 < argc) opt.dec_repeat = std::max(1, std::atoi(argv[++i]));
        else if (a == "--port" && i + 1 < argc) opt.port = std::atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) opt.host = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) opt.models_dir = argv[++i];
        else if ((a == "--ctx" || a == "-c" || a == "--ctx-size" || a == "--max-ctx") && i + 1 < argc) opt.ctx = std::atoi(argv[++i]);
        else if ((a == "--slots" || a == "--parallel" || a == "-np") && i + 1 < argc) {
            opt.slots = std::clamp(std::atoi(argv[++i]), 1, 32);
            opt.slots_set = true;
        }
        else if ((a == "--max-tokens" || a == "--tokens" || a == "-n" || a == "--n-predict") && i + 1 < argc) {
            int v = std::atoi(argv[++i]);
            if (opt.is_pack_cmd) opt.pack_max_toks = v;
            else                 opt.max_tok = v;
        }
        else if (a == "--hot" && i + 1 < argc) opt.hot_neurons = std::atoi(argv[++i]);
        else if (a == "--warm" && i + 1 < argc) opt.warm_mode = std::atoi(argv[++i]);
        else if (a == "--cascade" && i + 1 < argc) {
            std::string cv = argv[++i];
            if (cv == "dense" || cv == "off" || cv == "none" || cv == "false") opt.cascade_pct = 100;
            else opt.cascade_pct = std::clamp(std::atoi(cv.c_str()), 10, 100);
        }
        else if (a == "--no-cascade" || a == "--dense") opt.cascade_pct = 100;
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) opt.threads = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) { opt.temp = std::strtof(argv[++i], nullptr); opt.temp_set = true; }
        else if (a == "--spec") { opt.enable_spec = true; opt.spec_set = true; }
        else if (a == "--no-spec") { opt.enable_spec = false; opt.spec_set = true; }
        else if (a == "--no-cache") opt.use_cache = false;
        else if (a == "--ple" && i + 1 < argc) opt.ple_path = argv[++i];
        else if (a == "--no-engram") opt.ple_path = "none";
        else if ((a == "--draft" || a == "--dflash") && i + 1 < argc) opt.draft_path = argv[++i];
        else if (a == "--student" && i + 1 < argc) opt.student_path = argv[++i];
        else if (a == "--student-ctx" && i + 1 < argc) opt.student_ctx = std::max(2048, std::atoi(argv[++i]));
        else if (a == "--ouro" && i + 1 < argc) opt.ouro_path = argv[++i];
        else if (a == "--ling" && i + 1 < argc) opt.ling_path = argv[++i];
        else if (a == "--exit-threshold" && i + 1 < argc) opt.exit_threshold = std::clamp(std::strtof(argv[++i], nullptr), 0.1f, 1.0f);
        else if (a == "--bench") opt.is_bench_cmd = true;
        else if (a == "--cpu") opt.force_cpu = true;
        else if (a == "--verify-tokens" && i + 1 < argc) opt.verify_tokens = argv[++i];
        else if (a == "--selftest") opt.run_selftest = true;
        else if (a == "--left" && i + 1 < argc) opt.left_spec = argv[++i];
        else if (a == "--right" && i + 1 < argc) opt.right_spec = argv[++i];
        else if (a == "--split" && i + 1 < argc) opt.drift_split = std::clamp(std::strtof(argv[++i], nullptr), 0.1f, 0.9f);
        else if (a == "--left-gpu" && i + 1 < argc) opt.left_gpu = std::atoi(argv[++i]);
        else if (a == "--right-gpu" && i + 1 < argc) opt.right_gpu = std::atoi(argv[++i]);
        else if (a == "--left-vram-gb" && i + 1 < argc) opt.left_vram_gb = std::max(0.0, std::strtod(argv[++i], nullptr));
        else if (a == "--right-vram-gb" && i + 1 < argc) opt.right_vram_gb = std::max(0.0, std::strtod(argv[++i], nullptr));
        else if (a == "--vram-reserve" && i + 1 < argc) {
            double vr = std::strtod(argv[++i], nullptr);
            opt.vram_reserve_gb = (std::isfinite(vr) && vr > 0.0) ? vr : 0.0;
        }
        else if (a == "--mode" && i + 1 < argc) opt.drift_mode = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) opt.drift_rounds = std::clamp(std::atoi(argv[++i]), 0, 10);
    }
    if (opt.draft_path.empty()) {
        if (const char* de = std::getenv("OROCHI_DRAFT_MODEL")) {
            if (*de) opt.draft_path = de;
        }
    }
    if (opt.student_path.empty()) {
        if (const char* se = std::getenv("OROCHI_STUDENT_MODEL")) {
            if (*se) opt.student_path = se;
        }
    }
    if (!opt.slots_set) {
        if (const char* sl_env = std::getenv("OROCHI_SLOTS")) {
            if (*sl_env) opt.slots = std::clamp(std::atoi(sl_env), 1, 32);
        }
    }

#ifdef OROCHI_METAL
    if (opt.spec.empty()) {
        print_usage(argv[0]);
        return 0;
    }
    if (opt.force_cpu) return run_cpu_moe(opt);
    {
        auto ds_shards = discover_gguf_shards(opt.spec);
        if (!ds_shards.empty()) {
            FILE* f = std::fopen(ds_shards[0].c_str(), "rb");
            if (f) {
                char buf[4096];
                size_t n = std::fread(buf, 1, sizeof(buf), f);
                std::fclose(f);
                if (n > 24 && std::memcmp(buf, "GGUF", 4) == 0) {
                    std::string hdr(buf, n);
                    if (hdr.find("qwen4exp") != std::string::npos) {
                        return run_cpu_moe(opt);
                    }
                }
            }
        }
    }
    return run_metal(opt);
#else
    if (opt.is_drift_cmd || (!opt.left_spec.empty() && !opt.right_spec.empty())) {
        return run_drift(opt);
    }

    if (!opt.ouro_path.empty() || !opt.ling_path.empty()) {
        return run_ouro_ling(opt);
    }

    if (opt.spec.empty()) {
        print_usage(argv[0]);
        return 0;
    }
    if (opt.force_cpu) return run_cpu_moe(opt);

    // Native Qwen/Qwen3.8-Flash-Next (180B raw official BF16, qwen4_exp_text) Dispatch
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::is_directory(opt.spec, ec)) {
            std::string cfg_path = opt.spec;
            if (!cfg_path.empty() && cfg_path.back() != '/' && cfg_path.back() != '\\') cfg_path.push_back('/');
            cfg_path += "config.json";
            if (file_exists(cfg_path)) {
                FILE* cf = std::fopen(cfg_path.c_str(), "rb");
                if (cf) {
                    std::string cfg_buf(65536, '\0');
                    size_t n = std::fread(&cfg_buf[0], 1, cfg_buf.size(), cf);
                    std::fclose(cf);
                    cfg_buf.resize(n);
                    if (cfg_buf.find("qwen4_exp") != std::string::npos) {
                        return run_qwen4_exp(opt);
                    }
                }
            }
        }
    }

    // Native DeepSeek-V4.1-Flash-1214 (763B), Muse-Spark-Open (816B, muse-spark), GLM-5.3-Flash (321B, glm5-next), GLM-5 (744B, glm-dsa), Qwen3.5-397B-A17B (397B), & Ling-3.0-Flash (bailingmoe3) Dispatch
    {
        auto ds_shards = discover_gguf_shards(opt.spec);
        bool is_dsv41 = false;
        bool is_glm53 = false;
        bool is_muse816 = false;
        bool is_glm5 = false;
        bool is_kimi1t = false;
        bool is_qwen35_tiered = false;
        bool is_ling3 = false;
        bool is_qwen4_exp_gguf = false;
        if (!ds_shards.empty()) {
            FILE* f = std::fopen(ds_shards[0].c_str(), "rb");
            if (f) {
                char buf[4096];
                size_t n = std::fread(buf, 1, sizeof(buf), f);
                std::fclose(f);
                if (n > 24 && std::memcmp(buf, "GGUF", 4) == 0) {
                    std::string hdr(buf, n);
                    if (hdr.find("qwen4exp") != std::string::npos) is_qwen4_exp_gguf = true;
                    else if (hdr.find("deepseek41") != std::string::npos) is_dsv41 = true;
                    else if (hdr.find("muse-spark") != std::string::npos) is_muse816 = true;
                    else if (hdr.find("glm5-next") != std::string::npos) is_glm53 = true;
                    else if (hdr.find("glm-dsa") != std::string::npos) is_glm5 = true;
                    else if (hdr.find("deepseek2") != std::string::npos) is_kimi1t = true;
                    else if (hdr.find("bailingmoe3") != std::string::npos) is_ling3 = true;
                    else if (hdr.find("qwen35moe") != std::string::npos) {
                        uint64_t total_b = 0;
                        for (const auto& sp : ds_shards) {
                            std::error_code ec;
                            total_b += std::filesystem::file_size(sp, ec);
                        }
                        if (total_b > 40ULL * 1024ULL * 1024ULL * 1024ULL) is_qwen35_tiered = true;
                    }
                }
            }
        }
        if (is_qwen4_exp_gguf) return run_cpu_moe(opt);
        if (is_ling3) {
            opt.ling_path = opt.spec;
            return run_ouro_ling(opt);
        }
        if (is_qwen35_tiered) return run_qwen35(opt);
        if (is_kimi1t) return run_kimi1t(opt);
        if (is_muse816) return run_muse816(opt);
        if (is_glm53) return run_glm53(opt);
        if (is_glm5) return run_glm5(opt);
        if (is_dsv41) return run_dsv41(opt);
    }

    return run_dense(opt);
#endif
}
