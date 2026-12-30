// run_dense.cpp — Isolated translation unit for DenseVulkanEngine + Repo Brains (.orokv) + OpenAI/Ollama HTTP Server
#include "cli_dispatch.hpp"
#include "engine/vk_probe.hpp"
#include "server/http_server.hpp"

#ifndef _WIN32
#include <sys/stat.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace orochi {

static bool dense_dir_exists(const std::string& p) {
#ifdef _WIN32
    DWORD a = GetFileAttributesA(p.c_str());
    return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) != 0);
#else
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

static bool dense_file_exists(const std::string& p) {
#ifdef _WIN32
    DWORD a = GetFileAttributesA(p.c_str());
    return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) == 0);
#else
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

static std::string ensure_hf_meta(const std::string& spec, std::string& out_hf_repo) {
    if (dense_dir_exists(spec)) { out_hf_repo.clear(); return spec; }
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
        std::fprintf(stderr, "[OROCHI ERR] Cannot create cache dir %s: %s\n", cache_dir.c_str(), ec.message().c_str());
        std::exit(1);
    }

    auto dl = [&](const std::string& fn, bool required) -> bool {
        (void)required;
        std::string dst = cache_dir + "/" + fn;
        if (dense_file_exists(dst)) return true;
        std::string url = "https://huggingface.co/" + spec + "/resolve/main/" + fn;
        std::printf("[OROCHI HF] Fetching metadata %s/%s ...\n", spec.c_str(), fn.c_str());
        std::fflush(stdout);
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
        std::fprintf(stderr, "[OROCHI ERR] Failed downloading config.json or tokenizer.json from huggingface.co/%s\n", spec.c_str());
        std::exit(1);
    }
    dl("generation_config.json", false);
    dl("tokenizer_config.json", false);
    dl("model.safetensors.index.json", false);
    dl("decision.json", false);
    dl("decision_template.jinja", false);
    return cache_dir;
}

int run_probe_gpu() {
    DenseVulkanEngine eng;
    return eng.probe_gpu(true) ? 0 : 1;
}

int run_probe_all_gpus() {
    auto gpus = probe_all_vulkan_gpus(true);
    return gpus.empty() ? 1 : 0;
}

int run_dense(const CliOptions& opt) {
    if (opt.is_pack_cmd && opt.pack_source.empty()) {
        std::fprintf(stderr, "[OROCHI ERR] Usage: %s pack <model.gguf> <repo-dir-or-file> -o <out.orokv> [--ctx 65536]\n", opt.prog.c_str());
        return 1;
    }
    int ctx = opt.ctx;
    if (opt.is_pack_cmd && ctx <= 0) ctx = 65536;
    if (!opt.brain_path.empty() && ctx <= 0) {
        OroKvHeader bhdr{};
        if (read_orokv_header_quick(opt.brain_path, bhdr)) {
            int need = (int)bhdr.n_tokens + 8192;
            ctx = std::max(65536, ((need + 4095) / 4096) * 4096);
        }
    }

    int serve_port = (opt.port > 0) ? opt.port : (opt.is_serve_cmd ? 8080 : 0);
    oro_sock_t prebound_fd = ORO_INVALID_SOCK;
    EarlyReadinessGate readiness_gate;
    if (serve_port > 0) {
        prebound_fd = oro_bind_listen_socket(opt.host, serve_port);
        if (prebound_fd == ORO_INVALID_SOCK) {
            std::fprintf(stderr, "[OROCHI ERR] Cannot bind %s:%d — aborting before model load.\n", opt.host.c_str(), serve_port);
            return 1;
        }
        readiness_gate.start(prebound_fd, display_name_for_spec(opt.spec));
        std::printf("[OROCHI READY-GATE] Listening on http://%s:%d (GET /health -> 503 while model loads)\n",
                    (opt.host == "0.0.0.0") ? "127.0.0.1" : opt.host.c_str(), serve_port);
        std::fflush(stdout);
    }

    auto cleanup_prebound = [&]() {
        readiness_gate.stop();
        if (prebound_fd != ORO_INVALID_SOCK) {
            oro_close_sock(prebound_fd);
            prebound_fd = ORO_INVALID_SOCK;
        }
    };

    std::string hf_repo;
    std::string model_dir;
    BpeTokenizer tok;
    if (gguf::is_gguf_spec(opt.spec)) {
        model_dir = opt.spec;
        if (!gguf::load_tokenizer_from_gguf(opt.spec, tok)) { cleanup_prebound(); return 1; }
    } else {
        model_dir = ensure_hf_meta(opt.spec, hf_repo);
        if (!tok.load(model_dir)) { cleanup_prebound(); return 1; }
    }

    DenseVulkanEngine eng;
    eng.requested_slots = std::clamp(opt.slots, 1, MAX_BATCH_SLOTS);
    eng.enable_ngram_spec = opt.enable_spec;
    {
        double vram_res_gb = resolve_vram_reserve_gb(opt.vram_reserve_gb);
        if (vram_res_gb > 0.0) {
            eng.vram_reserve_bytes = (uint64_t)(vram_res_gb * 1073741824.0);
        }
    }
    if (!eng.load_model(model_dir, hf_repo, ctx, opt.threads, opt.use_cache)) { cleanup_prebound(); return 1; }
    pin_core_lm_tokens(eng, tok);

    if (opt.is_pack_cmd) {
        uint32_t budget = (opt.pack_max_toks > 0)
            ? (uint32_t)std::min(opt.pack_max_toks, eng.max_ctx - 1024)
            : (uint32_t)std::max(1024, eng.max_ctx - 4096);
        auto t_scan0 = std::chrono::steady_clock::now();
        PackedRepoResult packed = scan_repo_for_brain(opt.pack_source, tok, budget);
        if (packed.files.empty()) {
            std::fprintf(stderr, "[OROCHI PACK ERR] No packable text/code files found in %s\n", opt.pack_source.c_str());
            return 1;
        }
        std::string pack_out = opt.pack_out.empty() ? (packed.repo_name + ".orokv") : opt.pack_out;

        std::string sys_prefix = format_brain_system_prefix(tok, eng.model.cfg, packed.system_text);
        std::vector<int> ids = tok.encode(sys_prefix);
        if ((int)ids.size() >= eng.max_ctx - 512) {
            std::fprintf(stderr, "[OROCHI PACK ERR] Encoded repo (%zu tok) exceeds max_ctx (%d) headroom. Pass --ctx %zu or lower --max-tokens.\n",
                         ids.size(), eng.max_ctx, ids.size() + 4096);
            return 1;
        }
        double scan_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_scan0).count();
        std::printf("[OROCHI PACK] Scanned %s -> %zu files (%.1f KiB · %zu tok · skipped %d · over-budget %d) in %.2fs\n",
                    opt.pack_source.c_str(), packed.files.size(), (double)packed.total_bytes / 1024.0,
                    ids.size(), packed.skipped_files, packed.truncated_files, scan_sec);
        std::printf("[OROCHI PACK] Prefilling %zu tokens into 4-bit S4 KV (DP4A=%s B=%d)...\n",
                    ids.size(), eng.has_dp4a ? "ON" : "OFF", eng.prefill_batch_size());
        std::fflush(stdout);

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
                    std::printf("\r[OROCHI PACK] Prefill: %d / %d tok (%.1f%% · %.1f tok/s · %.1fs)   ",
                                done, N, 100.0 * (double)done / (double)N, (double)done / dt, dt);
                    std::fflush(stdout);
                    last_log = done;
                }
            }
        } else {
            for (int i = 0; i < N; ++i) {
                eng.step(ids[i], i, true);
                if ((i + 1) - last_log >= 512 || i + 1 == N) {
                    double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                    std::printf("\r[OROCHI PACK] Prefill: %d / %d tok (%.1f%% · %.1f tok/s · %.1fs)   ",
                                i + 1, N, 100.0 * (double)(i + 1) / (double)N, (double)(i + 1) / dt, dt);
                    std::fflush(stdout);
                    last_log = i + 1;
                }
            }
        }
        std::printf("\n");
        std::string manifest = build_brain_manifest_json(
            packed.repo_name, display_name_for_spec(opt.spec), (uint32_t)ids.size(), packed.files, packed.total_bytes);
        std::string b_err;
        if (!eng.save_brain(pack_out, manifest, b_err)) {
            std::fprintf(stderr, "[OROCHI PACK ERR] %s\n", b_err.c_str());
            return 1;
        }
        return 0;
    }

    if (!opt.brain_path.empty()) {
        std::string b_err;
        if (!eng.load_brain(opt.brain_path, b_err)) {
            std::fprintf(stderr, "[OROCHI BRAIN ERR] %s\n", b_err.c_str());
            return 1;
        }
    }

    if (opt.is_decide_cmd) {
        std::string dec_req = opt.dec_req;
        if (dec_req.empty()) {
            dec_req = "{\"state\":\"Since 09:12 every checkout on our store returns a 500 error. Customers can't pay.\",\"questions\":{\"urgent\":{\"type\":\"noul\",\"instructions\":\"Is this ticket urgent?\"}}}";
        } else if (!dec_req.empty() && dec_req[0] == '@') {
            dec_req = ModelConfig::read_file_str(dec_req.substr(1));
        }
        int code = 200;
        std::string resp;
        for (int r = 0; r < opt.dec_repeat; ++r) {
            resp = execute_decision_json(eng, tok, opt.spec, dec_req, code);
        }
        std::printf("%s\n", resp.c_str());
        std::fflush(stdout);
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
            std::printf("[EVAL PPL] n=%d | NLL=%.4f | PPL=%.4f | wall=%.2fs\n", n_cnt, avg_nll, std::exp(avg_nll), dt);
            std::printf("[EVAL TOP1] %s\n", top1_csv.c_str());
            std::fflush(stdout);
            return 0;
        }
    }

    if (serve_port > 0) {
        readiness_gate.stop();
        ServerConfig scfg;
        scfg.port = serve_port;
        scfg.host = opt.host;
        scfg.initial_spec = model_dir;
        scfg.model_name = display_name_for_spec(opt.spec);
        scfg.models_dir = opt.models_dir;
        scfg.brain_path = opt.brain_path;
        scfg.brains_dir = opt.brains_dir;
        scfg.default_ctx = ctx;
        scfg.threads = opt.threads;
        scfg.use_cache = opt.use_cache;
        scfg.slots = eng.active_num_slots();
        scfg.prebound_fd = prebound_fd;
        run_http_server(eng, tok, scfg);
        return 0;
    }

    std::string prompt = opt.prompt.empty() ? "Write a clean TypeScript class RingBuffer<T> with push and pop." : opt.prompt;
    eng.samp_temp = opt.temp;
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
        while (n_gen < opt.max_tok && pos_cur < eng.max_ctx - 1 && !stop_hit) {
            if (is_eos(eng.model.cfg, nxt)) break;
            std::string piece = tok.decode_token(nxt);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            n_gen++;
            if (n_gen >= opt.max_tok || pos_cur >= eng.max_ctx - 2) break;
            eng.step_speculative(nxt, pos_cur, opt.max_tok - n_gen + 1, emitted);
            pos_cur += (int)emitted.size();
            for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                int t_em = emitted[ei];
                if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                std::string ep = tok.decode_token(t_em);
                std::fwrite(ep.data(), 1, ep.size(), stdout);
                std::fflush(stdout);
                n_gen++;
                if (n_gen >= opt.max_tok) { stop_hit = true; break; }
            }
            nxt = emitted.back();
        }
    } else {
        for (int k = 0; k < opt.max_tok && (int)(ids.size() + k) < eng.max_ctx - 1; ++k) {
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
    std::printf("\n\n[OROCHI BENCH] %s: %.2fs | Prefill: %zu new (+%zu cached) in %.2fs (%.1f tok/s · DP4A=%s B=%d) | Decode: %d tok in %.2fs = %.2f tok/s (%.2f ms/tok) | VRAM: %.2f GiB | 0%% CUDA | 0%% Python\n",
                eng.model.loaded_from_cache ? "Cache Boot" : "JIT Compress",
                eng.model.jit_compress_sec, pf_new, pf_start, dt_pf, (double)pf_new / std::max(1e-6, dt_pf),
                eng.has_dp4a ? "ON" : "OFF", eng.prefill_batch_size(),
                n_gen, dt_dec, (double)n_gen / dt_dec, 1000.0 * dt_dec / std::max(1, n_gen),
                eng.vram_used_gib);
    return 0;
}

class DenseStudentEngine final : public StudentEngine {
public:
    DenseVulkanEngine eng;
    BpeTokenizer tok;
    std::string mlabel;

    bool init(const std::string& gguf_path, int ctx, int threads, bool use_cache) {
        if (!gguf::is_gguf_spec(gguf_path)) {
            std::fprintf(stderr, "[MOLOCH STUDENT ERR] Student model must be a local .gguf file: %s\n", gguf_path.c_str());
            return false;
        }
        if (!gguf::load_tokenizer_from_gguf(gguf_path, tok)) return false;
        eng.enable_ngram_spec = false;
        if (!eng.load_model(gguf_path, "", ctx, threads, use_cache)) return false;
        pin_core_lm_tokens(eng, tok);
        // Official Qwen3 non-thinking anti-enumeration sampling defaults (prevents repetitive field/identifier drift)
        eng.samp_pres_pen = 0.8f;
        eng.samp_top_p    = 0.85f;
        eng.samp_top_k    = 20;
        mlabel = display_name_for_spec(gguf_path);
        std::printf("[MOLOCH TinyBrain] Student ready: %s (ctx=%d · VRAM=%.2f GiB · DP4A=%s B=%d)\n",
                    mlabel.c_str(), eng.max_ctx, eng.vram_used_gib,
                    eng.has_dp4a ? "ON" : "OFF", eng.prefill_batch_size());
        std::fflush(stdout);
        return true;
    }

    std::string label() const override { return mlabel; }
    double vram_gib() const override { return eng.vram_used_gib; }
    int max_ctx() const override { return eng.max_ctx; }
    void set_temp(float t) override { eng.samp_temp = t; }
    void reset_state() override { eng.reset(); }

    std::string format_msgs(const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) override {
        return format_chat_msgs(tok, eng.model.cfg, msgs, thinking);
    }

    std::string generate_stream(
        const std::string& fprompt, int max_tok,
        std::function<bool(const std::string&, int, double)> on_piece,
        std::function<bool(int, int)> on_pf,
        double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* hit_eos) override {
        pf_tps = 0.0; dec_tps = 0.0; gtok = 0;
        if (ptok) *ptok = 0;
        if (hit_eos) *hit_eos = false;

        std::vector<int> ids = tok.encode(fprompt);
        if (ids.empty()) return {};
        const int limit = std::max(512, eng.max_ctx - 128);
        if ((int)ids.size() >= limit) {
            ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (limit - 256)));
        }
        const int n_ids = (int)ids.size();
        if (ptok) *ptok = n_ids;

        eng.reset();
        auto tp0 = std::chrono::steady_clock::now();
        bool cancelled = false;
        int nxt = 0;
        if (on_pf && !on_pf(0, n_ids)) return {};

        if (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe) {
            const int BMAX = std::max(1, eng.prefill_batch_size());
            const int n_pf = n_ids - 1;
            for (int off = 0; off < n_pf; off += BMAX) {
                int bc = std::min(BMAX, n_pf - off);
                if (eng.model.cfg.is_moe) eng.prefill_moe_batch(ids.data() + off, bc, off);
                else                      eng.verify_batch(ids.data() + off, bc, off, true, nullptr);
                if (on_pf && !on_pf(off + bc, n_ids)) { cancelled = true; break; }
            }
            if (!cancelled) {
                nxt = eng.step(ids.back(), n_ids - 1, false);
                if (on_pf) on_pf(n_ids, n_ids);
            }
        } else {
            for (int i = 0; i + 1 < n_ids; ++i) {
                eng.step(ids[i], i, true);
                if (((i + 1) & 15) == 0 && on_pf && !on_pf(i + 1, n_ids)) { cancelled = true; break; }
            }
            if (!cancelled) {
                nxt = eng.step(ids.back(), n_ids - 1, false);
                if (on_pf) on_pf(n_ids, n_ids);
            }
        }
        if (cancelled) return {};
        double dt_pf = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count());
        pf_tps = (double)n_ids / dt_pf;

        const int gen_lim = std::max(16, std::min(max_tok, std::max(16, eng.max_ctx - n_ids - 4)));
        std::string out;
        out.reserve(4096);
        auto td0 = std::chrono::steady_clock::now();
        for (int k = 0; k < gen_lim; ++k) {
            if (is_eos(eng.model.cfg, nxt)) {
                if (hit_eos) *hit_eos = true;
                break;
            }
            std::string piece = tok.decode_token(nxt);
            out += piece;
            gtok = k + 1;
            double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count());
            dec_tps = (double)gtok / dt;
            if (on_piece && !on_piece(piece, gtok, dec_tps)) break;
            if (k + 1 >= gen_lim) break;
            nxt = eng.step(nxt, n_ids + k, false);
        }
        double dt_all = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count());
        dec_tps = (double)gtok / dt_all;
        return out;
    }
};

std::unique_ptr<StudentEngine> create_student_engine(const std::string& gguf_path, int ctx, int threads, bool use_cache) {
    auto s = std::make_unique<DenseStudentEngine>();
    if (!s->init(gguf_path, ctx, threads, use_cache)) return nullptr;
    return s;
}

} // namespace orochi
