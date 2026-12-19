// main.cpp — OROCHI Native Single-Binary CLI Entrypoint
// Modular layout:
//   src/vk_dense_engine.hpp + src/engine/*   - Pure Vulkan 1.2 + Dual-Brain inference engine
//   src/server/chat_format.hpp               - Chat template formatting & JSON message parser
//   src/server/http_server.hpp               - OpenAI SSE server, prefix cache, Web UI
//   src/safetensors_jit.hpp                  - Zero-copy JIT safetensors loader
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


int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#else
    if (!std::getenv("VK_ICD_FILENAMES") && file_exists("/etc/vulkan/icd.d/nvidia_icd.json")) {
        setenv("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json", 0);
    }
#endif

    if (argc >= 2 && std::string(argv[1]) == "probe") {
        DenseVulkanEngine eng;
        return eng.probe_gpu(true) ? 0 : 1;
    }

    if (argc < 3 || (std::string(argv[1]) != "run" && std::string(argv[1]) != "decide")) {
        printf("OROCHI Native v0.2.3 (Pure C++17 + Vulkan 1.2 · Open Source AGPL-3.0 · 0%% CUDA · 0%% Python)\n");
        printf("Usage:\n");
        printf("  %s probe\n", argv[0]);
        printf("  %s run <model.gguf|hf-repo|local-dir> --prompt \"...\" [--max-tokens 256] [--temp 0.0]\n", argv[0]);
        printf("  %s run <model.gguf|hf-repo|local-dir> --port 8080 [--ctx 6144]\n", argv[0]);
        printf("  %s decide <hf-repo-or-local-dir> --request '<json-or-@file>' [--repeat 1]\n", argv[0]);
        return 0;
    }

    bool is_decide_cmd = (std::string(argv[1]) == "decide");
    std::string spec = argv[2];
    std::string prompt, dec_req;
    int port = 0, ctx = 0, max_tok = 32768, dec_repeat = 1;
    int threads = std::min(8, std::max(1, (int)std::thread::hardware_concurrency()));
    float temp = 0.0f;
    bool use_cache = true;

    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--request" && i + 1 < argc) dec_req = argv[++i];
        else if (a == "--repeat" && i + 1 < argc) dec_repeat = std::max(1, std::atoi(argv[++i]));
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx = std::atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tok = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::strtof(argv[++i], nullptr);
        else if (a == "--no-cache") use_cache = false;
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
    if (!eng.load_model(model_dir, hf_repo, ctx, threads, use_cache)) return 1;
    for (const char* eos_tok : {"<turn|>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "<|eot|>", "<|end_of_text|>"}) {
        if (int eid = tok.token_to_id(eos_tok); eid >= 0) {
            if (!is_eos(eng.model.cfg, eid)) eng.model.cfg.eos_token_ids.push_back(eid);
        }
    }
    // Model-agnostic core syntax/ASCII/whitespace/control token pinning for Stage-2 exact BF16 LM rerank
    {
        std::vector<uint8_t> seen((size_t)std::max(1, eng.model.cfg.vocab_size), 0);
        auto add_pin = [&](int id) {
            if (id >= 0 && id < eng.model.cfg.vocab_size && !seen[id]) { seen[id] = 1; eng.lm_pinned_ids.push_back(id); }
        };
        auto pin_str = [&](const std::string& s) {
            auto ids = tok.encode(s);
            for (int id : ids) add_pin(id);
            add_pin(tok.token_to_id(s));
        };
        for (int c = 32; c < 127; ++c) {
            std::string s(1, (char)c);
            pin_str(s);
            if (c != 32) pin_str(std::string(" ") + s);
        }
        for (const char* ws : {"\n", "\n\n", "\t", "\r\n", "  ", "    ", "        ", "()", "{}", "[]", "=>", "==", "===", "!==", "&&", "||", "->"}) {
            pin_str(ws);
        }
        // Always pin chat/reasoning control tokens so Stage-1 sparse LM head NEVER misses turn/thought transitions!
        for (const char* ctl : {"<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|end_of_text|>", "</think>", "<think>", "<channel|>", "<|channel>"}) {
            add_pin(tok.token_to_id(ctl));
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
        std::string disp_name = spec;
        if (disp_name.find("/models/") != std::string::npos) {
            disp_name = disp_name.substr(disp_name.rfind("/models/") + 8);
            bool is_gguf_file = (disp_name.size() > 5 && disp_name.substr(disp_name.size() - 5) == ".gguf");
            if (!is_gguf_file) {
                size_t us = disp_name.find('_');
                if (us != std::string::npos) disp_name[us] = '/';
            }
        }
        run_http_server(eng, tok, port, disp_name);
        return 0;
    }

    if (prompt.empty()) prompt = "Write a clean TypeScript class RingBuffer<T> with push and pop.";
    eng.reset();
    eng.samp_temp = temp;
    std::string chat = format_chat(tok, eng.model.cfg, prompt);
    std::vector<int> ids = tok.encode(chat);

    auto tp0 = std::chrono::steady_clock::now();
    int nxt = 0;
    if ((eng.dual_brain_active && eng.spec_k > 0) || eng.all_gpu_batch_active) {
        int BMAX = orochi::DenseVulkanEngine::MAX_SPEC_B;
        int n_pf = (int)ids.size() - 1;
        int dummy[orochi::DenseVulkanEngine::MAX_SPEC_B];
        for (int off = 0; off < n_pf; off += BMAX) {
            int bc = std::min(BMAX, n_pf - off);
            eng.verify_batch(ids.data() + off, bc, off, true, dummy);
        }
        int last_id = ids.back();
        eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
    } else {
        for (size_t i = 0; i + 1 < ids.size(); ++i) eng.step(ids[i], (int)i, true);
        nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
    }
    double dt_pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

    auto td0 = std::chrono::steady_clock::now();
    int n_gen = 0;
    if (eng.dual_brain_active && eng.spec_k > 0) {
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
    printf("\n\n[OROCHI BENCH] %s: %.2fs | Prefill: %zu tok @ %.1f tok/s | Decode: %d tok in %.2fs = %.2f tok/s (%.2f ms/tok) | VRAM: %.2f GiB | 0%% CUDA | 0%% Python\n",
           eng.model.loaded_from_cache ? "Cache Boot" : "JIT Compress",
           eng.model.jit_compress_sec, ids.size(), (double)ids.size() / std::max(1e-6, dt_pf),
           n_gen, dt_dec, (double)n_gen / dt_dec, 1000.0 * dt_dec / std::max(1, n_gen), eng.vram_used_gib);
    return 0;
}
