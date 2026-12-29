#pragma once
// drift_engine.hpp — ONI Drift Pure C++17 + Pure Vulkan 1.2 Two-Hemisphere Runtime
// Co-resident Dual-Room engine: Left Hemisphere (Reasoning Architect) + Right Hemisphere (Specialist Coder)
// connected via the typed Neural Drift Pipe + Sandboxed Compiler Verification + 3-Guard Anti-Regression.

#include "drift_protocol.hpp"
#include "../server/chat_format.hpp"
#include "../server/compiler_sandbox.hpp"
#include "../server/ollama_api.hpp"
#include "../vk_dense_engine.hpp"

#ifndef _WIN32
#include <sys/stat.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi::drift {

struct DriftLoadConfig {
    std::string left_spec;             // Local BF16 safetensors dir, HF repo ("org/model"), or GGUF path
    std::string right_spec;            // Local BF16 safetensors dir, HF repo ("org/model"), or GGUF path
    int left_gpu = -1;                 // -1 = auto discrete GPU; >= 0 = explicit Vulkan physical device index
    int right_gpu = -1;                // -1 = auto discrete GPU; >= 0 = explicit Vulkan physical device index
    int ctx = 16384;                   // Default context length for both rooms (16K fits comfortably on shared 16 GB GPU)
    int left_ctx = 0;                  // Optional per-room Left ctx override (0 = use ctx)
    int right_ctx = 0;                 // Optional per-room Right ctx override (0 = use ctx)
    int threads = 8;
    bool use_cache = true;
    double split_ratio = 0.5;          // Left share of usable VRAM when left_gpu == right_gpu (default 0.5 / 0.5)
    double left_vram_gb = 0.0;         // Optional explicit Left VRAM cap in GiB (0 = auto-compute safe budget)
    double right_vram_gb = 0.0;        // Optional explicit Right VRAM cap in GiB (0 = auto-compute safe budget)
    double vram_reserve_gb = 0.0;      // Optional VRAM headroom reserve in GiB (0 = env OROCHI_VRAM_RESERVE_GB / default)
    uint64_t left_vram_cap_bytes = 0;  // Optional explicit Left VRAM cap in bytes (0 = use left_vram_gb / auto)
    uint64_t right_vram_cap_bytes = 0; // Optional explicit Right VRAM cap in bytes (0 = use right_vram_gb / auto)
    bool enable_ngram_spec = false;
};

struct HemiGenStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int gen_tokens = 0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    double wall_ms = 0.0;
    bool hit_eos = false;
    bool hit_loop_guard = false;
    bool cancelled = false;
};

class OniDriftEngine {
public:
    DenseVulkanEngine left_eng;
    DenseVulkanEngine right_eng;
    BpeTokenizer left_tok;
    BpeTokenizer right_tok;

    std::string left_label_;
    std::string right_label_;
    std::string left_resolved_dir;
    std::string right_resolved_dir;

    double left_vram_gib_ = 0.0;
    double right_vram_gib_ = 0.0;
    double hw_vram_gib_ = 0.0;
    int left_gpu_index = 0;
    int right_gpu_index = 0;
    bool shared_gpu = true;
    bool loaded = false;

    const std::string& left_label() const { return left_label_; }
    const std::string& right_label() const { return right_label_; }
    double left_vram_gib() const { return left_vram_gib_; }
    double right_vram_gib() const { return right_vram_gib_; }
    double total_vram_gib() const { return left_vram_gib_ + right_vram_gib_; }
    double hw_vram_gib() const { return hw_vram_gib_; }
    int max_ctx() const {
        if (!loaded) return 16384;
        return std::min(left_eng.max_ctx, right_eng.max_ctx);
    }

    void reset_all() {
        if (loaded) {
            left_eng.reset();
            right_eng.reset();
        }
    }

    bool load(const DriftLoadConfig& cfg) {
        if (cfg.left_spec.empty() || cfg.right_spec.empty()) {
            std::fprintf(stderr, "[ONI DRIFT ERR] Both left_spec and right_spec must be specified.\n");
            return false;
        }

        // Unload any prior rooms cleanly
        if (loaded) {
            left_eng.unload_model();
            right_eng.unload_model();
            loaded = false;
        }

        // Probe available Vulkan physical devices ONCE before budgeting
        auto gpus = probe_all_vulkan_gpus(false);
        if (gpus.empty()) {
            std::fprintf(stderr, "[ONI DRIFT ERR] No Vulkan 1.2 physical devices found.\n");
            return false;
        }

        auto pick_default_gpu = [&]() -> int {
            for (const auto& g : gpus) {
                if (g.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return static_cast<int>(g.index);
            }
            return 0;
        };

        const int def_gpu = pick_default_gpu();
        left_gpu_index  = (cfg.left_gpu >= 0 && static_cast<size_t>(cfg.left_gpu) < gpus.size())  ? cfg.left_gpu  : def_gpu;
        right_gpu_index = (cfg.right_gpu >= 0 && static_cast<size_t>(cfg.right_gpu) < gpus.size()) ? cfg.right_gpu : def_gpu;
        shared_gpu = (left_gpu_index == right_gpu_index);

        constexpr uint64_t kGiB = 1073741824ULL;
        const uint64_t left_hw  = gpus[static_cast<size_t>(left_gpu_index)].vram_bytes;
        const uint64_t right_hw = gpus[static_cast<size_t>(right_gpu_index)].vram_bytes;

        const uint64_t left_override = (cfg.left_vram_cap_bytes > 0)
            ? cfg.left_vram_cap_bytes
            : ((cfg.left_vram_gb > 0.0) ? static_cast<uint64_t>(cfg.left_vram_gb * static_cast<double>(kGiB)) : 0ULL);
        const uint64_t right_override = (cfg.right_vram_cap_bytes > 0)
            ? cfg.right_vram_cap_bytes
            : ((cfg.right_vram_gb > 0.0) ? static_cast<uint64_t>(cfg.right_vram_gb * static_cast<double>(kGiB)) : 0ULL);

        uint64_t left_cap = 0;
        uint64_t right_cap = 0;
        const double eff_reserve_gb = resolve_vram_reserve_gb(cfg.vram_reserve_gb);
        const uint64_t user_reserve_bytes = (eff_reserve_gb > 0.0)
            ? static_cast<uint64_t>(eff_reserve_gb * static_cast<double>(kGiB))
            : 0ULL;

        if (shared_gpu) {
            hw_vram_gib_ = static_cast<double>(left_hw) / static_cast<double>(kGiB);
            const uint64_t reserve = static_cast<uint64_t>(1.6 * static_cast<double>(kGiB));
            uint64_t usable = (left_hw > reserve) ? (left_hw - reserve) : ((left_hw * 3ULL) / 4ULL);
            // Keep 16 GB class cards strictly <= 15.2 GiB nvidia-smi by capping combined planned room budget at 14.5 GiB
            if (left_hw >= 15ULL * kGiB && left_hw <= 17ULL * kGiB) {
                usable = std::min<uint64_t>(usable, static_cast<uint64_t>(14.5 * static_cast<double>(kGiB)));
            }
            if (user_reserve_bytes > 0ULL) {
                usable = apply_vram_reserve_bytes(usable, user_reserve_bytes, 1024ULL * 1048576ULL);
                std::printf("[OROCHI VRAM] Applying --vram-reserve %.2f GiB -> usable ceiling %.2f GiB (shared ONI DRIFT GPU)\n",
                            eff_reserve_gb, static_cast<double>(usable) / static_cast<double>(kGiB));
                std::fflush(stdout);
            }
            const double sr = std::max(0.25, std::min(0.75, cfg.split_ratio));
            left_cap  = (left_override > 0)  ? left_override  : static_cast<uint64_t>(static_cast<double>(usable) * sr);
            right_cap = (right_override > 0) ? right_override : static_cast<uint64_t>(static_cast<double>(usable) * (1.0 - sr));
        } else {
            // Multi-GPU company rig: each hemisphere gets its own GPU's full safe VRAM budget
            hw_vram_gib_ = static_cast<double>(left_hw + right_hw) / static_cast<double>(kGiB);
            const uint64_t per_gpu_reserve = static_cast<uint64_t>(0.8 * static_cast<double>(kGiB));
            uint64_t l_safe = (left_hw > per_gpu_reserve)  ? (left_hw - per_gpu_reserve)  : ((left_hw * 7ULL) / 8ULL);
            uint64_t r_safe = (right_hw > per_gpu_reserve) ? (right_hw - per_gpu_reserve) : ((right_hw * 7ULL) / 8ULL);
            if (user_reserve_bytes > 0ULL) {
                l_safe = apply_vram_reserve_bytes(l_safe, user_reserve_bytes);
                r_safe = apply_vram_reserve_bytes(r_safe, user_reserve_bytes);
                std::printf("[OROCHI VRAM] Applying --vram-reserve %.2f GiB -> usable ceiling L=%.2f GiB, R=%.2f GiB\n",
                            eff_reserve_gb,
                            static_cast<double>(l_safe) / static_cast<double>(kGiB),
                            static_cast<double>(r_safe) / static_cast<double>(kGiB));
                std::fflush(stdout);
            }
            left_cap  = (left_override > 0)  ? left_override  : l_safe;
            right_cap = (right_override > 0) ? right_override : r_safe;
        }

        const int lctx = (cfg.left_ctx > 0)  ? cfg.left_ctx  : (cfg.ctx > 0 ? cfg.ctx : 16384);
        const int rctx = (cfg.right_ctx > 0) ? cfg.right_ctx : (cfg.ctx > 0 ? cfg.ctx : 16384);

        // Load Left Hemisphere room
        std::string left_hf_repo;
        left_resolved_dir = resolve_model_spec(cfg.left_spec, left_hf_repo);
        if (left_resolved_dir.empty()) return false;
        if (!load_tokenizer_for_spec(left_resolved_dir, left_tok)) {
            std::fprintf(stderr, "[ONI DRIFT ERR] Failed loading Left tokenizer from %s\n", left_resolved_dir.c_str());
            return false;
        }
        left_eng.preferred_gpu_index = left_gpu_index;
        left_eng.explicit_vram_cap_bytes = left_cap;
        left_eng.enable_ngram_spec = cfg.enable_ngram_spec;
        if (!left_eng.load_model(left_resolved_dir, left_hf_repo, lctx, cfg.threads, cfg.use_cache)) {
            std::fprintf(stderr, "[ONI DRIFT ERR] Failed loading Left model %s\n", cfg.left_spec.c_str());
            return false;
        }
        pin_core_lm_tokens(left_eng, left_tok);

        // Load Right Hemisphere room
        std::string right_hf_repo;
        right_resolved_dir = resolve_model_spec(cfg.right_spec, right_hf_repo);
        if (right_resolved_dir.empty()) {
            left_eng.unload_model();
            return false;
        }
        if (!load_tokenizer_for_spec(right_resolved_dir, right_tok)) {
            std::fprintf(stderr, "[ONI DRIFT ERR] Failed loading Right tokenizer from %s\n", right_resolved_dir.c_str());
            left_eng.unload_model();
            return false;
        }
        right_eng.preferred_gpu_index = right_gpu_index;
        right_eng.explicit_vram_cap_bytes = right_cap;
        right_eng.enable_ngram_spec = cfg.enable_ngram_spec;
        if (!right_eng.load_model(right_resolved_dir, right_hf_repo, rctx, cfg.threads, cfg.use_cache)) {
            std::fprintf(stderr, "[ONI DRIFT ERR] Failed loading Right model %s\n", cfg.right_spec.c_str());
            left_eng.unload_model();
            return false;
        }
        pin_core_lm_tokens(right_eng, right_tok);

        left_label_     = display_name_for_spec(cfg.left_spec);
        right_label_    = display_name_for_spec(cfg.right_spec);
        left_vram_gib_  = left_eng.vram_used_gib;
        right_vram_gib_ = right_eng.vram_used_gib;
        loaded = true;

        std::printf("[ONI DRIFT] Left: %s (%.2f GiB · GPU %d) | Right: %s (%.2f GiB · GPU %d) | Total: %.2f / %.2f GiB\n",
                    left_label_.c_str(), left_vram_gib_, left_gpu_index,
                    right_label_.c_str(), right_vram_gib_, right_gpu_index,
                    left_vram_gib_ + right_vram_gib_, hw_vram_gib_);
        std::fflush(stdout);
        return true;
    }

    // Shared streaming generator for either Left (is_left=true) or Right (is_left=false).
    // Uses KV prefix reuse (match_prefix / kv_tok_ids), batched prefill (verify_batch),
    // exact EOS + repetition/loop guards, per-token cancel_req polling, and exact pf_tps / dec_tps timing.
    std::string run_hemisphere(
        bool is_left,
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_think,
        int max_tokens,
        float temperature,
        std::atomic<bool>* cancel_req,
        const std::function<void(const std::string& text_so_far, double cur_tps)>& on_delta = nullptr,
        HemiGenStats* out_stats = nullptr,
        int think_cap_override = 0) {
        HemiGenStats stats{};
        auto t_wall0 = std::chrono::steady_clock::now();

        DenseVulkanEngine& eng = is_left ? left_eng : right_eng;
        BpeTokenizer& tok      = is_left ? left_tok : right_tok;

        auto is_cancelled = [&]() -> bool {
            if (cancel_req && cancel_req->load(std::memory_order_relaxed)) {
                eng.cancel_requested.store(true, std::memory_order_relaxed);
                return true;
            }
            return false;
        };

        std::string formatted = format_chat_msgs(tok, eng.model.cfg, msgs, enable_think);
        std::vector<int> ids = tok.encode(formatted);
        if (ids.empty()) {
            if (out_stats) *out_stats = stats;
            return {};
        }

        // Safely bound prompt length inside room's max_ctx
        const int max_prompt = std::max(512, eng.max_ctx - 128);
        if (static_cast<int>(ids.size()) > max_prompt) {
            const int drop = static_cast<int>(ids.size()) - max_prompt;
            ids.erase(ids.begin(), ids.begin() + drop);
        }

        const int n_ids = static_cast<int>(ids.size());
        stats.prompt_tokens = n_ids;

        // Sampling parameters
        eng.samp_temp     = std::max(0.0f, temperature);
        eng.samp_top_k    = 20;
        eng.samp_top_p    = 0.90f;
        eng.samp_min_p    = 0.05f;
        eng.samp_rep_pen  = 1.0f;
        eng.samp_pres_pen = (temperature > 0.0f) ? 0.35f : 0.0f;
        eng.cancel_requested.store(false, std::memory_order_relaxed);

        // KV prefix reuse via kv_tok_ids
        size_t pf_start = eng.match_prefix(ids);
        if (pf_start >= ids.size()) pf_start = ids.size() - 1;
        if (pf_start == 0) {
            eng.reset();
        }
        stats.cached_tokens = static_cast<int>(pf_start);

        // Batched prefill
        auto tp0 = std::chrono::steady_clock::now();
        int nxt = 0;
        bool cancelled = false;
        const int n_pf_end = n_ids - 1;

        if (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe) {
            const int BMAX = std::max(1, eng.prefill_batch_size());
            for (int off = static_cast<int>(pf_start); off < n_pf_end; off += BMAX) {
                if (is_cancelled()) { cancelled = true; break; }
                const int bc = std::min(BMAX, n_pf_end - off);
                if (eng.model.cfg.is_moe) eng.prefill_moe_batch(ids.data() + off, bc, off);
                else                      eng.verify_batch(ids.data() + off, bc, off, true, nullptr);
            }
            if (!cancelled && !is_cancelled()) {
                if (eng.dual_brain_active && eng.spec_k > 0) {
                    int last_id = ids.back();
                    eng.verify_batch(&last_id, 1, n_ids - 1, false, &nxt);
                } else {
                    nxt = eng.step(ids.back(), n_ids - 1, false);
                }
            } else {
                cancelled = true;
            }
        } else {
            for (int i = static_cast<int>(pf_start); i < n_pf_end; ++i) {
                if ((i & 7) == 0 && is_cancelled()) { cancelled = true; break; }
                eng.step(ids[static_cast<size_t>(i)], i, true);
            }
            if (!cancelled && !is_cancelled()) {
                nxt = eng.step(ids.back(), n_ids - 1, false);
            } else {
                cancelled = true;
            }
        }

        if (cancelled) {
            eng.reset();
            stats.cancelled = true;
            stats.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall0).count();
            if (out_stats) *out_stats = stats;
            return {};
        }

        const double dt_pf = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count());
        const int pf_new = std::max(1, n_ids - static_cast<int>(pf_start));
        stats.prefill_tps = static_cast<double>(pf_new) / dt_pf;

        // Bounded thinking-to-answer pivot when enable_think is true
        int think_end_id = -1;
        std::vector<int> pivot_ids;
        if (enable_think) {
            if (tok.token_to_id("</think>") >= 0) {
                think_end_id = tok.token_to_id("</think>");
                pivot_ids = tok.encode("\n</think>\n\n");
            } else if (tok.token_to_id("<|eom|>") >= 0 && tok.token_to_id("<|start|>") >= 0 && tok.token_to_id("<|message|>") >= 0) {
                think_end_id = tok.token_to_id("<|eom|>");
                pivot_ids = tok.encode("<|eom|><|start|>assistant to=user<|message|>");
            } else if (tok.token_to_id("<channel|>") >= 0) {
                think_end_id = tok.token_to_id("<channel|>");
                pivot_ids = tok.encode("<channel|>");
            }
        }
        const int gen_lim = std::max(16, std::min(max_tokens, std::max(16, eng.max_ctx - n_ids - 4)));
        const int think_cap = (think_cap_override > 0)
            ? think_cap_override
            : std::max(256, std::min(768, gen_lim / 3));
        bool in_think = (enable_think && think_end_id >= 0 && !pivot_ids.empty());
        int think_toks = 0;

        std::string out;
        out.reserve(4096);
        std::vector<int> gen_hist;
        gen_hist.reserve(static_cast<size_t>(std::min(gen_lim, 8192)));

        // Repetition / loop guards:
        // (1) 96-token verbatim replay guard (catches full-file/document replay)
        // (2) Short periodic cycle guard (catches degenerate repeating test/line loops)
        auto is_loop_stuck = [&]() -> bool {
            const size_t n = gen_hist.size();
            // Short periodic cycle: period P in [8..48] repeated 6 consecutive times
            // (avoids false triggers on 4-case unit tests like invalid_config checks)
            if (n >= 96) {
                const size_t max_p = std::min<size_t>(48, n / 6);
                for (size_t p = 8; p <= max_p; ++p) {
                    if (gen_hist[n - 1] != gen_hist[n - 1 - p] ||
                        gen_hist[n - 2] != gen_hist[n - 2 - p] ||
                        gen_hist[n - 3] != gen_hist[n - 3 - p]) {
                        continue;
                    }
                    bool ok = true;
                    for (size_t k = 0; k < 5 * p; ++k) {
                        if (gen_hist[n - 1 - k] != gen_hist[n - 1 - p - k]) { ok = false; break; }
                    }
                    if (ok) return true;
                }
            }
            // Long 96-token verbatim replay
            constexpr size_t W = 96;
            constexpr size_t MIN_DIST = 512;
            if (n >= W + MIN_DIST) {
                const int a0 = gen_hist[n - 1], a1 = gen_hist[n - 2], a2 = gen_hist[n - 3];
                const size_t lim = n - MIN_DIST;
                for (size_t s = 0; s + W <= lim; ++s) {
                    if (gen_hist[s + W - 1] != a0 || gen_hist[s + W - 2] != a1 || gen_hist[s + W - 3] != a2) continue;
                    bool ok = true;
                    for (size_t k = 0; k + 3 < W; ++k) {
                        if (gen_hist[s + k] != gen_hist[n - W + k]) { ok = false; break; }
                    }
                    if (ok) return true;
                }
            }
            return false;
        };

        auto td0 = std::chrono::steady_clock::now();
        auto last_emit = td0;
        int pos_cur = n_ids;
        int n_gen = 0;

        auto maybe_emit_delta = [&](bool force) {
            if (!on_delta) return;
            auto now = std::chrono::steady_clock::now();
            double dt_emit_ms = std::chrono::duration<double, std::milli>(now - last_emit).count();
            if (!force && (n_gen & 3) != 0 && dt_emit_ms < 45.0) return;
            double dt = std::max(1e-6, std::chrono::duration<double>(now - td0).count());
            on_delta(out, static_cast<double>(n_gen) / dt);
            last_emit = now;
        };

        auto do_think_pivot = [&]() -> bool {
            in_think = false;
            for (size_t pi = 0; pi < pivot_ids.size() && pos_cur < eng.max_ctx - 2; ++pi) {
                if (is_cancelled()) return false;
                const int pt = pivot_ids[pi];
                out += tok.decode_token(pt);
                gen_hist.push_back(pt);
                n_gen++;
                const bool skip_lm = (pi + 1 < pivot_ids.size());
                const int out_t = eng.step(pt, pos_cur++, skip_lm);
                if (!skip_lm) nxt = out_t;
            }
            maybe_emit_delta(true);
            return true;
        };

        if (eng.spec_enabled()) {
            std::vector<int> emitted;
            bool stop_hit = false;
            while (n_gen < gen_lim && pos_cur < eng.max_ctx - 1 && !stop_hit) {
                if (is_cancelled()) { cancelled = true; break; }
                if (is_eos(eng.model.cfg, nxt)) { stats.hit_eos = true; break; }
                out += tok.decode_token(nxt);
                if (in_think) {
                    if (nxt == think_end_id) in_think = false;
                    else think_toks++;
                }
                gen_hist.push_back(nxt);
                n_gen++;
                maybe_emit_delta(false);

                const bool loop_hit = is_loop_stuck();
                if (in_think && (loop_hit || think_toks >= think_cap)) {
                    eng.step(nxt, pos_cur++, true);
                    if (!do_think_pivot()) { cancelled = true; break; }
                    continue;
                }
                if (loop_hit) { stats.hit_loop_guard = true; break; }
                if (n_gen >= gen_lim || pos_cur >= eng.max_ctx - 2) break;

                eng.step_speculative(nxt, pos_cur, gen_lim - n_gen + 1, emitted);
                pos_cur += static_cast<int>(emitted.size());
                for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                    if (is_cancelled()) { cancelled = true; stop_hit = true; break; }
                    const int t_em = emitted[ei];
                    if (is_eos(eng.model.cfg, t_em)) { stats.hit_eos = true; stop_hit = true; break; }
                    out += tok.decode_token(t_em);
                    if (in_think) {
                        if (t_em == think_end_id) in_think = false;
                        else think_toks++;
                    }
                    gen_hist.push_back(t_em);
                    n_gen++;
                    maybe_emit_delta(false);
                    if (is_loop_stuck()) { stats.hit_loop_guard = true; stop_hit = true; break; }
                    if (n_gen >= gen_lim) { stop_hit = true; break; }
                }
                nxt = emitted.back();
            }
        } else {
            while (n_gen < gen_lim && pos_cur < eng.max_ctx - 1) {
                if (is_cancelled()) { cancelled = true; break; }
                if (is_eos(eng.model.cfg, nxt)) { stats.hit_eos = true; break; }
                out += tok.decode_token(nxt);
                if (in_think) {
                    if (nxt == think_end_id) in_think = false;
                    else think_toks++;
                }
                gen_hist.push_back(nxt);
                n_gen++;
                maybe_emit_delta(false);

                const bool loop_hit = is_loop_stuck();
                if (in_think && (loop_hit || think_toks >= think_cap)) {
                    eng.step(nxt, pos_cur++, true);
                    if (!do_think_pivot()) { cancelled = true; break; }
                    continue;
                }
                if (loop_hit) { stats.hit_loop_guard = true; break; }
                if (n_gen >= gen_lim || pos_cur >= eng.max_ctx - 1) break;
                nxt = eng.step(nxt, pos_cur++, false);
            }
        }

        const double dt_dec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count());
        stats.gen_tokens = n_gen;
        stats.decode_tps = (n_gen > 0) ? (static_cast<double>(n_gen) / dt_dec) : 0.0;
        stats.cancelled  = cancelled;
        stats.wall_ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall0).count();
        maybe_emit_delta(true);

        if (out_stats) *out_stats = stats;
        return out;
    }

    // Pacific Rim Neural Drift Execution Loop
    DriftResponse execute_drift(const DriftRequest& req) {
        DriftResponse resp{};
        resp.left_vram_gib  = left_vram_gib_;
        resp.right_vram_gib = right_vram_gib_;

        auto t_total0 = std::chrono::steady_clock::now();
        const int max_rounds = std::max(0, req.max_sync_rounds);

        double left_tok_sum = 0.0, left_sec_sum = 0.0;
        double right_tok_sum = 0.0, right_sec_sum = 0.0;
        double latest_left_tps = 0.0;
        double latest_right_tps = 0.0;
        std::string latest_left_text;
        std::string latest_right_text;
        std::string latest_badge;

        auto emit = [&](DriftPhase phase, const std::string& active_hemi, int round, bool done) {
            if (!req.on_event) return;
            DriftEvent ev{};
            ev.phase             = phase;
            ev.active_hemisphere = active_hemi;
            ev.left_text         = latest_left_text;
            ev.right_text        = latest_right_text;
            ev.verify_badge      = latest_badge;
            ev.left_tps          = latest_left_tps;
            ev.right_tps         = latest_right_tps;
            ev.round             = round;
            ev.max_rounds        = max_rounds;
            ev.done              = done;
            req.on_event(ev);
        };

        auto is_cancelled = [&]() -> bool {
            return req.cancel_req && req.cancel_req->load(std::memory_order_relaxed);
        };

        auto record_hemi = [&](DriftPhase phase, bool is_left, int round, const HemiGenStats& st, const std::string& summary) {
            if (is_left) {
                left_tok_sum += static_cast<double>(st.gen_tokens);
                if (st.decode_tps > 0.0) left_sec_sum += static_cast<double>(st.gen_tokens) / st.decode_tps;
                latest_left_tps = st.decode_tps;
            } else {
                right_tok_sum += static_cast<double>(st.gen_tokens);
                if (st.decode_tps > 0.0) right_sec_sum += static_cast<double>(st.gen_tokens) / st.decode_tps;
                latest_right_tps = st.decode_tps;
            }
            DriftStepTelemetry t{};
            t.phase         = phase;
            t.hemisphere    = is_left ? "left" : "right";
            t.round         = round;
            t.prompt_tokens = st.prompt_tokens;
            t.gen_tokens    = st.gen_tokens;
            t.prefill_tps   = st.prefill_tps;
            t.decode_tps    = st.decode_tps;
            t.wall_ms       = st.wall_ms;
            t.summary       = summary;
            resp.trace.push_back(std::move(t));
        };

        auto finalize_metrics = [&]() {
            resp.left_avg_tps  = (left_sec_sum > 1e-6)  ? (left_tok_sum / left_sec_sum)   : latest_left_tps;
            resp.right_avg_tps = (right_sec_sum > 1e-6) ? (right_tok_sum / right_sec_sum) : latest_right_tps;
            resp.total_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
        };

        if (!loaded) {
            resp.remaining_error = "DriftEngine not loaded";
            finalize_metrics();
            emit(DriftPhase::Error, "", 0, true);
            return resp;
        }

        // ------------------------------------------------------------------
        // 1. Single-Hemisphere Fast Paths: LeftOnly / RightOnly / Simple Chat
        // ------------------------------------------------------------------
        const bool non_coding_fast =
            (req.mode == DriftMode::FullDrift && !is_coding_or_engineering_prompt(req.user_prompt));

        if (req.mode == DriftMode::LeftOnly || req.mode == DriftMode::RightOnly || non_coding_fast) {
            const bool use_left = (req.mode == DriftMode::LeftOnly || non_coding_fast);
            const bool think    = (req.mode == DriftMode::LeftOnly);
            const int max_tok   = use_left ? req.left_max_tokens : req.right_max_tokens;
            const float temp    = use_left ? req.left_temp : req.right_temp;
            const DriftPhase ph = use_left ? DriftPhase::Blueprint : DriftPhase::Synthesis;
            const std::string hemi = use_left ? "left" : "right";

            emit(ph, hemi, 0, false);
            HemiGenStats st{};
            std::string raw = run_hemisphere(
                use_left,
                {{"user", req.user_prompt}},
                think,
                max_tok,
                temp,
                req.cancel_req,
                [&](const std::string& cur, double tps) {
                    if (use_left) { latest_left_text = cur; latest_left_tps = tps; }
                    else          { latest_right_text = cur; latest_right_tps = tps; }
                    emit(ph, hemi, 0, false);
                },
                &st);

            record_hemi(ph, use_left, 0, st, non_coding_fast ? "Direct chat response" : "Single-hemisphere response");
            if (st.cancelled || is_cancelled()) {
                resp.cancelled = true;
                resp.final_answer = strip_think_block(raw);
                finalize_metrics();
                emit(DriftPhase::Cancelled, "", 0, true);
                return resp;
            }

            std::string clean = strip_think_block(raw);
            if (clean.empty()) clean = trim_ws(raw);
            resp.final_answer = clean;
            if (use_left) latest_left_text = clean;
            else          latest_right_text = clean;

            finalize_metrics();
            emit(DriftPhase::Complete, "", 0, true);
            return resp;
        }

        // ------------------------------------------------------------------
        // 2. Phase 1 (Blueprint): Left Hemisphere -> Tight Engineering Blueprint
        // ------------------------------------------------------------------
        emit(DriftPhase::Blueprint, "left", 0, false);
        HemiGenStats bp_st{};
        std::string raw_bp = run_hemisphere(
            true,
            {{"user", build_left_blueprint_prompt(req.user_prompt)}},
            true,
            req.left_max_tokens,
            req.left_temp,
            req.cancel_req,
            [&](const std::string& cur, double tps) {
                latest_left_text = cur;
                latest_left_tps  = tps;
                emit(DriftPhase::Blueprint, "left", 0, false);
            },
            &bp_st);

        std::string blueprint = strip_think_block(raw_bp);
        if (blueprint.empty()) blueprint = trim_ws(raw_bp);
        resp.blueprint_text = blueprint;
        latest_left_text    = blueprint;
        record_hemi(DriftPhase::Blueprint, true, 0, bp_st, "Engineering Blueprint");

        if (bp_st.cancelled || is_cancelled()) {
            resp.cancelled = true;
            finalize_metrics();
            emit(DriftPhase::Cancelled, "", 0, true);
            return resp;
        }

        // ------------------------------------------------------------------
        // 3. Phase 2 (Synthesis): Right Hemisphere -> Complete Implementation
        // ------------------------------------------------------------------
        emit(DriftPhase::Synthesis, "right", 0, false);
        HemiGenStats syn_st{};
        std::string raw_syn = run_hemisphere(
            false,
            {{"user", build_right_synthesis_prompt(req.user_prompt, blueprint)}},
            false,
            req.right_max_tokens,
            req.right_temp,
            req.cancel_req,
            [&](const std::string& cur, double tps) {
                latest_right_text = cur;
                latest_right_tps  = tps;
                emit(DriftPhase::Synthesis, "right", 0, false);
            },
            &syn_st);

        std::string current_code = strip_think_block(raw_syn);
        if (current_code.empty()) current_code = trim_ws(raw_syn);
        latest_right_text = current_code;
        record_hemi(DriftPhase::Synthesis, false, 0, syn_st, "Initial Synthesis");

        if (syn_st.cancelled || is_cancelled()) {
            resp.cancelled    = true;
            resp.final_answer = current_code;
            finalize_metrics();
            emit(DriftPhase::Cancelled, "", 0, true);
            return resp;
        }

        // FastDrift stops right after Blueprint -> Synthesis (no compiler loop)
        if (req.mode == DriftMode::FastDrift || !req.enable_verify) {
            resp.final_answer = current_code;
            finalize_metrics();
            emit(DriftPhase::Complete, "", 0, true);
            return resp;
        }

        // ------------------------------------------------------------------
        // 4. Phase 3 (Verify): Real Sandboxed Compiler + Test Execution
        // ------------------------------------------------------------------
        auto run_verify = [&](const std::string& code_md, int round) -> orochi::CompileReport {
            emit(DriftPhase::Verify, "sandbox", round, false);
            orochi::CompileReport rep = orochi::verify_response_code(code_md, req.user_prompt, req.cancel_req);
            DriftStepTelemetry t{};
            t.phase      = DriftPhase::Verify;
            t.hemisphere = "sandbox";
            t.round      = round;
            t.wall_ms    = rep.wall_ms;
            t.summary    = rep.ran ? format_badge(rep, resp.sync_rounds_used) : "No verifiable code block";
            resp.trace.push_back(std::move(t));
            if (rep.ran) {
                latest_badge = format_badge(rep, resp.sync_rounds_used);
                emit(DriftPhase::Verify, "sandbox", round, false);
            }
            return rep;
        };

        orochi::CompileReport cur_rep = run_verify(current_code, 0);
        if (is_cancelled()) {
            resp.cancelled    = true;
            resp.final_answer = current_code;
            finalize_metrics();
            emit(DriftPhase::Cancelled, "", 0, true);
            return resp;
        }

        if (!cur_rep.ran) {
            resp.final_answer = current_code;
            finalize_metrics();
            emit(DriftPhase::Complete, "", 0, true);
            return resp;
        }

        // 3-Guard Anti-Regression: always retain the highest-scoring verified version
        std::string best_code = current_code;
        orochi::CompileReport best_rep = cur_rep;
        std::unordered_map<uint64_t, int> seen_err_hashes;
        if (!cur_rep.tests_ok && cur_rep.first_error.hash != 0) {
            seen_err_hashes[cur_rep.first_error.hash] = 1;
        }

        // ------------------------------------------------------------------
        // 5. Phase 4 (Audit + DriftSync, up to max_sync_rounds)
        // ------------------------------------------------------------------
        bool ran_adversarial_audit = false;

        for (int round = 1; round <= max_rounds; ++round) {
            if (is_cancelled()) {
                resp.cancelled = true;
                break;
            }

            const bool currently_passing = (cur_rep.compiled_ok && cur_rep.tests_ok);
            if (currently_passing && ran_adversarial_audit) {
                break;
            }

            // Left Hemisphere: Surgical Diagnosis (if failing) OR 1 Adversarial Spec Audit (if passing)
            emit(DriftPhase::Audit, "left", round, false);
            HemiGenStats aud_st{};
            const int audit_max_tok = currently_passing
                ? std::min(req.left_max_tokens, 1280)
                : std::min(req.left_max_tokens, 1792);
            std::string raw_audit = run_hemisphere(
                true,
                {{"user", build_left_audit_prompt(req.user_prompt, blueprint, current_code, cur_rep)}},
                true,
                audit_max_tok,
                req.left_temp,
                req.cancel_req,
                [&](const std::string& cur, double tps) {
                    latest_left_text = cur;
                    latest_left_tps  = tps;
                    emit(DriftPhase::Audit, "left", round, false);
                },
                &aud_st);

            std::string audit_clean = strip_think_block(raw_audit);
            if (audit_clean.empty()) audit_clean = trim_ws(raw_audit);
            latest_left_text = audit_clean;
            record_hemi(DriftPhase::Audit, true, round, aud_st,
                        currently_passing ? "Adversarial Spec Audit" : "Failure Root-Cause Diagnosis");

            if (aud_st.cancelled || is_cancelled()) {
                resp.cancelled = true;
                break;
            }

            if (!resp.audit_notes.empty()) resp.audit_notes += "\n\n";
            resp.audit_notes += "[Round " + std::to_string(round) + (currently_passing ? " Spec Audit]\n" : " Failure Diagnosis]\n") + audit_clean;

            if (currently_passing) {
                ran_adversarial_audit = true;
                if (is_audit_approved(audit_clean)) {
                    // 100% clean — stop immediately with 0 wasted DriftSync rounds!
                    break;
                }
            }

            // Right Hemisphere: Apply Left's surgical Fix Directive
            emit(DriftPhase::DriftSync, "right", round, false);
            HemiGenStats patch_st{};
            float patch_temp = req.right_temp;
            if (!currently_passing && cur_rep.first_error.hash != 0 &&
                seen_err_hashes[cur_rep.first_error.hash] >= 2) {
                patch_temp = std::min(0.45f, req.right_temp + 0.12f);
            }

            std::string raw_patch = run_hemisphere(
                false,
                {{"user", build_right_patch_prompt(req.user_prompt, current_code, audit_clean, currently_passing ? nullptr : &cur_rep)}},
                false,
                std::min(req.right_max_tokens, 2048),
                patch_temp,
                req.cancel_req,
                [&](const std::string& cur, double tps) {
                    latest_right_text = cur;
                    latest_right_tps  = tps;
                    emit(DriftPhase::DriftSync, "right", round, false);
                },
                &patch_st);

            std::string patch_clean = strip_think_block(raw_patch);
            if (patch_clean.empty()) patch_clean = trim_ws(raw_patch);

            std::string candidate_code;
            int hunks_applied = 0;
            bool used_surgical = false;
            if (detail::apply_drift_patches(current_code, patch_clean, candidate_code, &hunks_applied)) {
                used_surgical = true;
                record_hemi(DriftPhase::DriftSync, false, round, patch_st,
                            "Surgical Patch (" + std::to_string(hunks_applied) + " hunks)");
            } else {
                // Fallback ONLY if Right emitted a clean complete fenced file (NEVER accept raw merge-conflict/SEARCH markers!)
                const bool has_patch_markers =
                    (patch_clean.find("<<<<<<<") != std::string::npos ||
                     patch_clean.find("<<<SEARCH") != std::string::npos ||
                     patch_clean.find(">>>>>>>") != std::string::npos);
                auto new_blocks = orochi::extract_code_blocks(patch_clean);
                auto cur_blocks = orochi::extract_code_blocks(current_code);
                size_t new_len = 0, cur_len = 0;
                for (const auto& b : new_blocks) new_len = std::max(new_len, b.code.size());
                for (const auto& b : cur_blocks) cur_len = std::max(cur_len, b.code.size());
                if (!has_patch_markers && !new_blocks.empty() && (cur_len == 0 || new_len * 2 >= cur_len)) {
                    candidate_code = patch_clean;
                    record_hemi(DriftPhase::DriftSync, false, round, patch_st, "Full-File Drift Sync Fallback");
                } else {
                    candidate_code.clear();
                    record_hemi(DriftPhase::DriftSync, false, round, patch_st, "Patch Parse Miss (0 hunks applied)");
                }
            }

            if (patch_st.cancelled || is_cancelled()) {
                resp.cancelled = true;
                break;
            }

            resp.sync_rounds_used++;

            if (candidate_code.empty()) {
                std::printf("[ONI DRIFT R%d] Patch miss (0 hunks, raw=%zu chars) — keeping current code\n",
                            round, patch_clean.size());
                std::fflush(stdout);
                latest_right_text = best_code;
                continue;
            }

            // Re-verify patched candidate
            orochi::CompileReport next_rep = run_verify(candidate_code, round);
            std::printf("[ONI DRIFT R%d] %s | compiled=%d tests=%d/%d | errs=%d | %s\n",
                        round,
                        used_surgical ? ("surgical(" + std::to_string(hunks_applied) + ")").c_str() : "full-fallback",
                        next_rep.compiled_ok ? 1 : 0,
                        next_rep.tests_passed,
                        next_rep.tests_passed + next_rep.tests_failed,
                        count_diagnostic_errors(next_rep.raw_output),
                        next_rep.first_error.message.substr(0, 100).c_str());
            std::fflush(stdout);
            if (is_cancelled()) {
                resp.cancelled = true;
                break;
            }

            if (currently_passing) {
                // Adversarial audit sync round: keep ONLY if it still compiles AND passes all tests (>= prior passed count)
                if (next_rep.ran && next_rep.compiled_ok && next_rep.tests_ok &&
                    next_rep.tests_passed >= best_rep.tests_passed) {
                    best_code    = candidate_code;
                    best_rep     = next_rep;
                    current_code = candidate_code;
                    cur_rep      = next_rep;
                    latest_right_text = best_code;
                } else {
                    // Rollback cleanly to passing best_code (zero regression!)
                    latest_right_text = best_code;
                }
                break;
            }

            // Failure-repair sync round with 3-Guard Anti-Regression
            if (!next_rep.ran) {
                // Malformed patch without verifiable code block -> reject and keep best_code
                latest_right_text = best_code;
                continue;
            }

            if (is_better_report(next_rep, best_rep)) {
                best_code = candidate_code;
                best_rep  = next_rep;
            }

            const bool compile_regressed = (cur_rep.compiled_ok && !next_rep.compiled_ok);
            const bool tests_regressed   = (cur_rep.compiled_ok && next_rep.compiled_ok &&
                                            (next_rep.tests_failed > cur_rep.tests_failed ||
                                             next_rep.tests_passed < cur_rep.tests_passed));
            const bool same_error = (!next_rep.tests_ok &&
                                     next_rep.first_error.hash != 0 &&
                                     next_rep.first_error.hash == cur_rep.first_error.hash);

            if (!next_rep.tests_ok && next_rep.first_error.hash != 0) {
                seen_err_hashes[next_rep.first_error.hash]++;
            }

            if (!compile_regressed && !tests_regressed) {
                current_code      = candidate_code;
                cur_rep           = next_rep;
                latest_right_text = current_code;
            } else {
                // Rollback to best verified state so next round builds on solid ground
                current_code      = best_code;
                cur_rep           = best_rep;
                latest_right_text = best_code;
            }

            // Break if stuck repeating the exact same error hash 2+ times
            if (same_error && seen_err_hashes[next_rep.first_error.hash] >= 3) {
                break;
            }

            // If we just achieved full compile+test pass, loop once more only if budget allows Adversarial Spec Audit
            if (cur_rep.compiled_ok && cur_rep.tests_ok && ran_adversarial_audit) {
                break;
            }
        }

        // Always publish the best verified version (Guard 3: zero regression!)
        resp.final_answer    = best_code;
        resp.compiled_ok     = best_rep.compiled_ok;
        resp.tests_ok        = best_rep.tests_ok;
        resp.tests_passed    = best_rep.tests_passed;
        resp.tests_failed    = best_rep.tests_failed;
        resp.verify_engine   = best_rep.engine;
        resp.verify_badge    = format_badge(best_rep, resp.sync_rounds_used);
        if (!best_rep.tests_ok && !best_rep.first_error.message.empty()) {
            resp.remaining_error = format_error_summary(best_rep.first_error);
        }

        latest_right_text = best_code;
        latest_badge      = resp.verify_badge;
        finalize_metrics();
        emit(resp.cancelled ? DriftPhase::Cancelled : DriftPhase::Complete, "", resp.sync_rounds_used, true);
        return resp;
    }

private:
    static int count_diagnostic_errors(const std::string& raw) {
        if (raw.empty()) return 0;
        int n = 0;
        size_t pos = 0;
        while (pos < raw.size()) {
            size_t nl = raw.find('\n', pos);
            std::string ln = (nl == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
            if (ln.find("error[") != std::string::npos ||
                ln.find("error TS") != std::string::npos ||
                ln.find(": error:") != std::string::npos ||
                ln.find("SyntaxError:") != std::string::npos ||
                ln.find("IndentationError:") != std::string::npos ||
                ln.find("TypeError:") != std::string::npos ||
                ln.find("NameError:") != std::string::npos ||
                ln.find("FAILED") != std::string::npos) {
                ++n;
            }
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        return n;
    }

    static bool is_better_report(const orochi::CompileReport& a, const orochi::CompileReport& b) {
        const bool a_all = (a.compiled_ok && a.tests_ok);
        const bool b_all = (b.compiled_ok && b.tests_ok);
        if (a_all != b_all) return a_all;
        if (a.compiled_ok != b.compiled_ok) return a.compiled_ok;
        if (a.compiled_ok && b.compiled_ok) {
            if (a.tests_passed != b.tests_passed) return a.tests_passed > b.tests_passed;
            if (a.tests_failed != b.tests_failed) return a.tests_failed < b.tests_failed;
            return false;
        }
        // Both failed to compile: prefer fewer compiler error lines (or latest progress on tie)
        const int ea = count_diagnostic_errors(a.raw_output);
        const int eb = count_diagnostic_errors(b.raw_output);
        if (ea != eb) return ea < eb;
        return a.first_error.hash != b.first_error.hash;
    }

    static std::string format_error_summary(const orochi::CompileError& err) {
        std::ostringstream oss;
        if (!err.file.empty()) {
            oss << err.file;
            if (err.line > 0) oss << ":" << err.line;
            oss << ": ";
        } else if (err.line > 0) {
            oss << "line " << err.line << ": ";
        }
        if (!err.kind.empty()) oss << "[" << err.kind << "] ";
        oss << err.message;
        return oss.str();
    }

    static std::string format_badge(const orochi::CompileReport& rep, int rounds_used) {
        const std::string eng = rep.engine.empty() ? "sandbox" : rep.engine;
        const int tot = rep.tests_passed + rep.tests_failed;
        if (rep.compiled_ok && rep.tests_ok) {
            std::string tstr = (tot > 0)
                ? (std::to_string(rep.tests_passed) + "/" + std::to_string(tot) + " tests")
                : "compiled";
            if (rounds_used > 0) {
                return "Verified · " + eng + " " + tstr + " (synced in " +
                       std::to_string(rounds_used) + (rounds_used == 1 ? " round)" : " rounds)");
            }
            return "Verified · " + eng + " " + tstr;
        }
        if (rep.compiled_ok) {
            std::string tstr = (tot > 0)
                ? (std::to_string(rep.tests_passed) + "/" + std::to_string(tot) + " tests")
                : "runtime error";
            int errs = std::max(1, rep.tests_failed);
            return "Best Compiling · " + eng + " " + tstr + " (" +
                   std::to_string(errs) + (errs == 1 ? " error remaining)" : " errors remaining)");
        }
        return "Compile Failed · " + eng;
    }

    static bool path_is_dir(const std::string& p) {
#ifdef _WIN32
        DWORD a = GetFileAttributesA(p.c_str());
        return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) != 0);
#else
        struct stat st{};
        return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
    }

    static bool path_is_file(const std::string& p) {
#ifdef _WIN32
        DWORD a = GetFileAttributesA(p.c_str());
        return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) == 0);
#else
        struct stat st{};
        return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
    }

    static bool load_tokenizer_for_spec(const std::string& resolved, BpeTokenizer& tok) {
        if (gguf::is_gguf_spec(resolved)) {
            return gguf::load_tokenizer_from_gguf(resolved, tok);
        }
        return tok.load(resolved);
    }

    static std::string resolve_model_spec(const std::string& spec, std::string& out_hf_repo) {
        out_hf_repo.clear();
        if (gguf::is_gguf_spec(spec) || path_is_dir(spec)) {
            return spec;
        }
        // Treat as Hugging Face repo ID ("org/model") and fetch metadata JSONs cleanly
        out_hf_repo = spec;
        std::string slug = spec;
        for (char& c : slug) {
            if (c == '/' || c == '\\') c = '_';
        }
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
            std::fprintf(stderr, "[ONI DRIFT ERR] Cannot create cache dir %s: %s\n",
                         cache_dir.c_str(), ec.message().c_str());
            return {};
        }

        const char* hf_tok = std::getenv("HF_TOKEN");
        auto dl = [&](const std::string& fn) -> bool {
            const std::string dst = cache_dir + "/" + fn;
            if (path_is_file(dst)) return true;
            const std::string url = "https://huggingface.co/" + spec + "/resolve/main/" + fn;
            std::printf("[ONI DRIFT HF] Fetching metadata %s/%s ...\n", spec.c_str(), fn.c_str());
            std::fflush(stdout);
            std::string auth_flag;
            if (hf_tok && *hf_tok) {
                auth_flag = " -H \"Authorization: Bearer " + std::string(hf_tok) + "\"";
            }
#ifdef _WIN32
            const std::string part = dst + ".part";
            std::string cmd = "curl.exe -fsSL -C - --retry 8 --retry-delay 2 --speed-limit 50000 --speed-time 30"
                            + auth_flag + " \"" + url + "\" -o \"" + part + "\" 2>NUL";
            if (std::system(cmd.c_str()) != 0) { std::remove(part.c_str()); return false; }
            return MoveFileExA(part.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
            std::string cmd = "curl -fsSL -C - --retry 8 --retry-delay 2 --speed-limit 50000 --speed-time 30"
                            + auth_flag + " \"" + url + "\" -o \"" + dst + ".part\" && mv \""
                            + dst + ".part\" \"" + dst + "\" 2>/dev/null";
            return std::system(cmd.c_str()) == 0;
#endif
        };

        if (!dl("config.json") || !dl("tokenizer.json")) {
            std::fprintf(stderr, "[ONI DRIFT ERR] Failed downloading config.json or tokenizer.json from huggingface.co/%s\n",
                         spec.c_str());
            return {};
        }
        dl("generation_config.json");
        dl("tokenizer_config.json");
        dl("model.safetensors.index.json");
        return cache_dir;
    }
};

using DriftEngine = OniDriftEngine;

} // namespace orochi::drift
