// main.cpp — OROCHI Native v0.3.0 Single-Binary CLI Entrypoint
// Modular layout:
//   src/vk_dense_engine.hpp + src/engine/*   - Pure Vulkan 1.2 + DP4A + Zero-Tax --spec + Dual-Brain engine
//   src/server/chat_format.hpp               - Chat template formatting & JSON message parser
//   src/server/ollama_api.hpp                - Native Ollama /api/*, llama-server /props, & model discovery
//   src/server/http_server.hpp               - OpenAI + Ollama + Hot-Switch HTTP/SSE server & Web UI
//   src/safetensors_jit.hpp + src/gguf_jit.hpp - Zero-copy JIT safetensors & GGUF loaders
//   src/bpe_tokenizer.hpp                    - Native C++ BPE tokenizer
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <sys/stat.h>
#endif

#include "server/http_server.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace orochi;

static bool dir_exists(const std::string& p) {
#ifdef _WIN32
    DWORD a = GetFileAttributesA(p.c_str());
    return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) != 0);
#else
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

static bool file_exists(const std::string& p) {
#ifdef _WIN32
    DWORD a = GetFileAttributesA(p.c_str());
    return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) == 0);
#else
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

static std::string ensure_hf_meta(const std::string& spec, std::string& out_hf_repo) {
    if (dir_exists(spec)) { out_hf_repo.clear(); return spec; }
    out_hf_repo = spec;
    std::string slug = spec;
    for (char& c : slug) if (c == '/' || c == '\\') c = '_';
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
    if (!home || !*home) home = std::getenv("LOCALAPPDATA");
    std::string cache_dir = std::string(home && *home ? home : ".") + "/.cache/orochi/models/" + slug;
#else
    const char* home = std::getenv("HOME");
    std::string cache_dir = std::string(home ? home : "/tmp") + "/.cache/orochi/models/" + slug;
#endif
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    if (ec) {
        fprintf(stderr, "[OROCHI ERR] Cannot create cache dir %s: %s\n", cache_dir.c_str(), ec.message().c_str());
        std::exit(1);
    }

    auto dl = [&](const std::string& fn, bool required) -> bool {
        (void)required;
        std::string dst = cache_dir + "/" + fn;
        if (file_exists(dst)) return true;
        std::string url = "https://huggingface.co/" + spec + "/resolve/main/" + fn;
        printf("[OROCHI HF] Fetching metadata %s/%s ...\n", spec.c_str(), fn.c_str());
        fflush(stdout);
#ifdef _WIN32
        std::string part = dst + ".part";
        std::string cmd = "curl.exe -fsSL \"" + url + "\" -o \"" + part + "\" 2>NUL";
        if (std::system(cmd.c_str()) != 0) { std::remove(part.c_str()); return false; }
        return MoveFileExA(part.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
        std::string cmd = "curl -fsSL \"" + url + "\" -o \"" + dst + ".part\" && mv \"" + dst + ".part\" \"" + dst + "\" 2>/dev/null";
        return std::system(cmd.c_str()) == 0;
#endif
    };

    if (!dl("config.json", true) || !dl("tokenizer.json", true)) {
        fprintf(stderr, "[OROCHI ERR] Failed downloading config.json or tokenizer.json from huggingface.co/%s\n", spec.c_str());
        std::exit(1);
    }
    dl("generation_config.json", false);
    dl("tokenizer_config.json", false);
    dl("model.safetensors.index.json", false);
    dl("decision.json", false);
    dl("decision_template.jinja", false);
    return cache_dir;
}

static void print_usage(const char* prog) {
    printf("OROCHI Native v0.3.0 (Pure C++17 + Vulkan 1.2 · Persistent Repo Brains (.orokv) · DP4A B=64 Prefill · OpenAI + Ollama API)\n");
    printf("Usage:\n");
    printf("  %s probe\n", prog);
    printf("  %s pack <model.gguf|hf-repo|local-dir> <repo-dir-or-file> -o <repo.orokv> [--ctx 65536] [--max-tokens 60000]\n", prog);
    printf("  %s run <model.gguf|hf-repo|local-dir> --brain <repo.orokv> --port 8080 [--host 0.0.0.0] [--ctx 65536]\n", prog);
    printf("  %s run <model.gguf|hf-repo|local-dir> --prompt \"...\" [--brain <repo.orokv>] [--max-tokens 512] [--ctx 16384] [--temp 0.0]\n", prog);
    printf("  %s run <model.gguf|hf-repo|local-dir> --port 8080 [--models-dir <dir>] [--brains-dir <dir>] [--ctx 32768]\n", prog);
    printf("  %s -m <model.gguf> --port 8080 [-c 32768]    (llama-server compatible flags)\n", prog);
    printf("  %s decide <hf-repo-or-local-dir> --request '<json-or-@file>' [--repeat 1]\n", prog);
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#else
    if (!std::getenv("VK_ICD_FILENAMES") && file_exists("/etc/vulkan/icd.d/nvidia_icd.json")) {
        setenv("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json", 0);
    }
#endif

    if (argc >= 2 && (std::string(argv[1]) == "probe" || std::string(argv[1]) == "--probe")) {
        DenseVulkanEngine eng;
        return eng.probe_gpu(true) ? 0 : 1;
    }
    if (argc >= 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        print_usage(argv[0]);
        return 0;
    }

    bool is_decide_cmd = false;
    bool is_pack_cmd = false;
    std::string spec, prompt, dec_req, models_dir, host = "0.0.0.0";
    std::string pack_source, pack_out, brain_path, brains_dir;
    int port = 0, ctx = 0, max_tok = 32768, dec_repeat = 1;
    int pack_max_toks = 0;
    int hw_threads = std::max(1, (int)std::thread::hardware_concurrency());
#ifndef _WIN32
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
    int threads = std::min(16, hw_threads);
    float temp = 0.0f;
    bool use_cache = true;
    bool enable_spec = false;

    int arg_i = 1;
    if (argc >= 2) {
        std::string cmd = argv[1];
        if (cmd == "run" || cmd == "serve") {
            arg_i = 2;
            if (arg_i < argc && argv[arg_i][0] != '-') spec = argv[arg_i++];
        } else if (cmd == "pack") {
            is_pack_cmd = true;
            arg_i = 2;
            if (arg_i < argc && argv[arg_i][0] != '-') spec = argv[arg_i++];
            if (arg_i < argc && argv[arg_i][0] != '-') pack_source = argv[arg_i++];
        } else if (cmd == "decide") {
            is_decide_cmd = true;
            arg_i = 2;
            if (arg_i < argc && argv[arg_i][0] != '-') spec = argv[arg_i++];
        }
    }

    for (int i = arg_i; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) spec = argv[++i];
        else if ((a == "-o" || a == "--output") && i + 1 < argc) pack_out = argv[++i];
        else if (a == "--source" && i + 1 < argc) pack_source = argv[++i];
        else if (a == "--brain" && i + 1 < argc) brain_path = argv[++i];
        else if (a == "--brains-dir" && i + 1 < argc) brains_dir = argv[++i];
        else if ((a == "--prompt" || a == "-p") && i + 1 < argc) prompt = argv[++i];
        else if (a == "--request" && i + 1 < argc) dec_req = argv[++i];
        else if (a == "--repeat" && i + 1 < argc) dec_repeat = std::max(1, std::atoi(argv[++i]));
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
        else if ((a == "--ctx" || a == "-c" || a == "--ctx-size") && i + 1 < argc) ctx = std::atoi(argv[++i]);
        else if ((a == "--max-tokens" || a == "-n" || a == "--n-predict") && i + 1 < argc) {
            int v = std::atoi(argv[++i]);
            if (is_pack_cmd) pack_max_toks = v;
            else             max_tok = v;
        }
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::strtof(argv[++i], nullptr);
        else if (a == "--spec") enable_spec = true;
        else if (a == "--no-spec") enable_spec = false;
        else if (a == "--no-cache") use_cache = false;
    }

    if (spec.empty()) {
        print_usage(argv[0]);
        return 0;
    }
    if (is_pack_cmd && pack_source.empty()) {
        fprintf(stderr, "[OROCHI ERR] Usage: %s pack <model.gguf> <repo-dir-or-file> -o <out.orokv> [--ctx 65536]\n", argv[0]);
        return 1;
    }
    if (is_pack_cmd && ctx <= 0) ctx = 65536;
    if (!brain_path.empty() && ctx <= 0) {
        OroKvHeader bhdr{};
        if (read_orokv_header_quick(brain_path, bhdr)) {
            int need = (int)bhdr.n_tokens + 8192;
            ctx = std::max(65536, ((need + 4095) / 4096) * 4096);
        }
    }

    std::string hf_repo;
    std::string model_dir;
    BpeTokenizer tok;
    if (gguf::is_gguf_spec(spec)) {
        model_dir = spec;
        if (!gguf::load_tokenizer_from_gguf(spec, tok)) return 1;
    } else {
        model_dir = ensure_hf_meta(spec, hf_repo);
        if (!tok.load(model_dir)) return 1;
    }

    DenseVulkanEngine eng;
    eng.enable_ngram_spec = enable_spec;
    if (!eng.load_model(model_dir, hf_repo, ctx, threads, use_cache)) return 1;
    pin_core_lm_tokens(eng, tok);

    if (is_pack_cmd) {
        uint32_t budget = (pack_max_toks > 0)
            ? (uint32_t)std::min(pack_max_toks, eng.max_ctx - 1024)
            : (uint32_t)std::max(1024, eng.max_ctx - 4096);
        auto t_scan0 = std::chrono::steady_clock::now();
        PackedRepoResult packed = scan_repo_for_brain(pack_source, tok, budget);
        if (packed.files.empty()) {
            fprintf(stderr, "[OROCHI PACK ERR] No packable text/code files found in %s\n", pack_source.c_str());
            return 1;
        }
        if (pack_out.empty()) pack_out = packed.repo_name + ".orokv";

        std::string sys_prefix = format_brain_system_prefix(tok, eng.model.cfg, packed.system_text);
        std::vector<int> ids = tok.encode(sys_prefix);
        if ((int)ids.size() >= eng.max_ctx - 512) {
            fprintf(stderr, "[OROCHI PACK ERR] Encoded repo (%zu tok) exceeds max_ctx (%d) headroom. Pass --ctx %zu or lower --max-tokens.\n",
                    ids.size(), eng.max_ctx, ids.size() + 4096);
            return 1;
        }
        double scan_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_scan0).count();
        printf("[OROCHI PACK] Scanned %s -> %zu files (%.1f KiB · %zu tok · skipped %d · over-budget %d) in %.2fs\n",
               pack_source.c_str(), packed.files.size(), (double)packed.total_bytes / 1024.0,
               ids.size(), packed.skipped_files, packed.truncated_files, scan_sec);
        printf("[OROCHI PACK] Prefilling %zu tokens into 4-bit S4 KV (DP4A=%s B=%d)...\n",
               ids.size(), eng.has_dp4a ? "ON" : "OFF", eng.prefill_batch_size());
        fflush(stdout);

        eng.reset();
        auto t_pf0 = std::chrono::steady_clock::now();
        const int BMAX = eng.prefill_batch_size();
        const int N = (int)ids.size();
        int last_log = 0;
        if (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe) {
            for (int off = 0; off < N; off += BMAX) {
                int bc = std::min(BMAX, N - off);
                if (eng.model.cfg.is_moe) eng.prefill_moe_batch(ids.data() + off, bc, off);
                else                      eng.verify_batch(ids.data() + off, bc, off, true, nullptr);
                int done = off + bc;
                if (done - last_log >= 2048 || done == N) {
                    double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                    printf("\r[OROCHI PACK] Prefill: %d / %d tok (%.1f%% · %.1f tok/s · %.1fs)   ",
                           done, N, 100.0 * (double)done / (double)N, (double)done / dt, dt);
                    fflush(stdout);
                    last_log = done;
                }
            }
        } else {
            for (int i = 0; i < N; ++i) {
                eng.step(ids[i], i, true);
                if ((i + 1) - last_log >= 512 || i + 1 == N) {
                    double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                    printf("\r[OROCHI PACK] Prefill: %d / %d tok (%.1f%% · %.1f tok/s · %.1fs)   ",
                           i + 1, N, 100.0 * (double)(i + 1) / (double)N, (double)(i + 1) / dt, dt);
                    fflush(stdout);
                    last_log = i + 1;
                }
            }
        }
        printf("\n");
        std::string manifest = build_brain_manifest_json(
            packed.repo_name, display_name_for_spec(spec), (uint32_t)ids.size(), packed.files, packed.total_bytes);
        std::string b_err;
        if (!eng.save_brain(pack_out, manifest, b_err)) {
            fprintf(stderr, "[OROCHI PACK ERR] %s\n", b_err.c_str());
            return 1;
        }
        return 0;
    }

    if (!brain_path.empty()) {
        std::string b_err;
        if (!eng.load_brain(brain_path, b_err)) {
            fprintf(stderr, "[OROCHI BRAIN ERR] %s\n", b_err.c_str());
            return 1;
        }
    }

    if (is_decide_cmd) {
        if (dec_req.empty()) {
            dec_req = "{\"state\":\"Since 09:12 every checkout on our store returns a 500 error. Customers can't pay.\",\"questions\":{\"urgent\":{\"type\":\"noul\",\"instructions\":\"Is this ticket urgent?\"}}}";
        } else if (!dec_req.empty() && dec_req[0] == '@') {
            dec_req = ModelConfig::read_file_str(dec_req.substr(1));
        }
        int code = 200;
        std::string resp;
        for (int r = 0; r < dec_repeat; ++r) {
            resp = execute_decision_json(eng, tok, spec, dec_req, code);
        }
        printf("%s\n", resp.c_str());
        fflush(stdout);
        return (code == 200) ? 0 : 1;
    }

    if (const char* evp = std::getenv("OROCHI_EVAL_FILE")) {
        FILE* ef = std::fopen(evp, "rb");
        if (ef) {
            std::fseek(ef, 0, SEEK_END); size_t sz = (size_t)std::ftell(ef); std::fseek(ef, 0, SEEK_SET);
            std::string txt(sz, '\0'); size_t nr = std::fread(&txt[0], 1, sz, ef); std::fclose(ef); txt.resize(nr);
            std::vector<int> ids = tok.encode(txt);
            int n_eval = std::min<int>((int)ids.size() - 1, 140);
            int start_eval = std::max(1, n_eval - 48);
            eng.reset();
            auto t0 = std::chrono::steady_clock::now();
            double nll_sum = 0.0; int n_cnt = 0;
            std::string top1_csv;
            bool ev_rec = (std::getenv("OROCHI_EVAL_RECYCLE") != nullptr);
            if (ev_rec) eng.begin_prompt_probe();
            int ev_stride = std::max(1, start_eval / 8);
            for (int i = 0; i < n_eval; ++i) {
                if (i < start_eval) {
                    if (ev_rec && (i % ev_stride == 0) && eng.prompt_hm_toks < 8) {
                        eng.probe_prompt_hm = true; eng.step(ids[i], i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                    } else {
                        eng.step(ids[i], i, true);
                    }
                } else {
                    if (ev_rec && i == start_eval) eng.maybe_recycle_from_probe(0.05f);
                    auto [nll, best_v] = eng.eval_step_nll(ids[i], i, ids[i + 1]);
                    nll_sum += nll; n_cnt++;
                    if (!top1_csv.empty()) top1_csv += ",";
                    top1_csv += std::to_string(best_v);
                }
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double avg_nll = nll_sum / std::max(1, n_cnt);
            printf("[EVAL PPL] n=%d | NLL=%.4f | PPL=%.4f | wall=%.2fs\n", n_cnt, avg_nll, std::exp(avg_nll), dt);
            printf("[EVAL TOP1] %s\n", top1_csv.c_str());
            fflush(stdout);
            return 0;
        }
    }

    if (port > 0) {
        ServerConfig scfg;
        scfg.port = port;
        scfg.host = host;
        scfg.initial_spec = model_dir;
        scfg.model_name = display_name_for_spec(spec);
        scfg.models_dir = models_dir;
        scfg.brain_path = brain_path;
        scfg.brains_dir = brains_dir;
        scfg.default_ctx = ctx;
        scfg.threads = threads;
        scfg.use_cache = use_cache;
        run_http_server(eng, tok, scfg);
        return 0;
    }

    if (prompt.empty()) prompt = "Write a clean TypeScript class RingBuffer<T> with push and pop.";
    eng.samp_temp = temp;
    std::vector<int> ids;
    size_t pf_start = 0;
    if (eng.has_brain()) {
        ids = eng.brain_base_tok_ids;
        std::string fup = format_brain_followup(tok, eng.model.cfg, {{"user", prompt}}, false);
        std::vector<int> f_ids = tok.encode(fup);
        ids.insert(ids.end(), f_ids.begin(), f_ids.end());
        pf_start = eng.match_prefix(ids);
        if (pf_start == 0) { eng.restore_brain(); pf_start = eng.brain_base_tok_ids.size(); }
    } else {
        eng.reset();
        std::string chat = format_chat(tok, eng.model.cfg, prompt);
        ids = tok.encode(chat);
    }

    auto tp0 = std::chrono::steady_clock::now();
    int nxt = 0;
    if (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe) {
        const int BMAX = eng.prefill_batch_size();
        int n_pf = (int)ids.size() - 1;
        for (int off = (int)pf_start; off < n_pf; off += BMAX) {
            int bc = std::min(BMAX, n_pf - off);
            if (eng.model.cfg.is_moe) eng.prefill_moe_batch(ids.data() + off, bc, off);
            else                      eng.verify_batch(ids.data() + off, bc, off, true, nullptr);
        }
        if (eng.dual_brain_active && eng.spec_k > 0) {
            int last_id = ids.back();
            eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
        } else {
            nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
        }
    } else {
        for (size_t i = pf_start; i + 1 < ids.size(); ++i) eng.step(ids[i], (int)i, true);
        nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
    }
    double dt_pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

    auto td0 = std::chrono::steady_clock::now();
    int n_gen = 0;
    if (eng.spec_enabled()) {
        std::vector<int> emitted;
        int pos_cur = (int)ids.size();
        bool stop_hit = false;
        while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && !stop_hit) {
            if (is_eos(eng.model.cfg, nxt)) break;
            std::string piece = tok.decode_token(nxt);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            n_gen++;
            if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2) break;
            eng.step_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
            pos_cur += (int)emitted.size();
            for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                int t_em = emitted[ei];
                if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                std::string ep = tok.decode_token(t_em);
                std::fwrite(ep.data(), 1, ep.size(), stdout);
                std::fflush(stdout);
                n_gen++;
                if (n_gen >= max_tok) { stop_hit = true; break; }
            }
            nxt = emitted.back();
        }
    } else {
        for (int k = 0; k < max_tok && (int)(ids.size() + k) < eng.max_ctx - 1; ++k) {
            if (is_eos(eng.model.cfg, nxt)) break;
            std::string piece = tok.decode_token(nxt);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            n_gen++;
            nxt = eng.step(nxt, (int)ids.size() + k, false);
        }
    }
    double dt_dec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count());
    size_t pf_new = (ids.size() > pf_start) ? (ids.size() - pf_start) : 1;
    printf("\n\n[OROCHI BENCH] %s: %.2fs | Prefill: %zu new (+%zu cached) in %.2fs (%.1f tok/s · DP4A=%s B=%d) | Decode: %d tok in %.2fs = %.2f tok/s (%.2f ms/tok) | VRAM: %.2f GiB | 0%% CUDA | 0%% Python\n",
           eng.model.loaded_from_cache ? "Cache Boot" : "JIT Compress",
           eng.model.jit_compress_sec, pf_new, pf_start, dt_pf, (double)pf_new / std::max(1e-6, dt_pf),
           eng.has_dp4a ? "ON" : "OFF", eng.prefill_batch_size(),
           n_gen, dt_dec, (double)n_gen / dt_dec, 1000.0 * dt_dec / std::max(1, n_gen),
           eng.vram_used_gib);
    return 0;
}
