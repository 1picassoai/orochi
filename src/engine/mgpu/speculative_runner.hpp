#pragma once
// speculative_runner.hpp — Multi-GPU Lossless Speculative Decoding Engine (Draft -> Batched Target Verify)
// Pure Vulkan 1.2 · 0% CUDA · 0% Python · Zero host-RAM model mirroring.
//
// Architecture:
//   - Keeps a fast same-family draft model (e.g., Llama-3.1-8B-Instruct-Q2_K, ~3.1 GiB) resident on
//     --draft-gpu (default GPU 0) while the large target model (e.g., Llama-3.1-405B-Q2_K, ~141 GiB)
//     spans all GPUs (--gpus 0,1,2,3) in pipeline-parallel mode.
//   - Draft generates up to K candidate tokens autoregressively on a single GPU.
//   - Target verifies ALL B = m + 1 tokens in ONE batched multi-GPU forward pass
//     (reading the 140+ GiB target weights ONCE for up to K + 1 emitted tokens!).
//   - 100% mathematically lossless:
//       * Greedy (temp <= 0.01): exact argmax match with target at every single position.
//       * Stochastic (temp > 0.01): exact Leviathan et al. (2023) rejection sampling over the
//         exact Top-K + Top-P + Temperature target distribution Q(x), with exact residual resampling
//         (Q(x) - P(x))_+ on rejection and direct bonus sampling from Q_m on full acceptance.
#include "pipeline_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace orochi::mgpu {

class SpeculativeMgpuRunner {
public:
    static constexpr int MIN_SPEC_K = 1;
    static constexpr int MAX_SPEC_K = 10; // B = K + 1 <= 11 <= MultiGpuPipelineRunner::MAX_SPEC_BATCH (12)

    MultiGpuPipelineRunner target;
    MultiGpuPipelineRunner draft;

    int spec_k = 6;
    int effective_ctx = 0;

    // Sampling parameters (kept in sync with target & draft)
    float samp_temp = 0.0f;
    float samp_top_p = 0.95f;
    int samp_top_k = 40;
    std::mt19937_64 rng{0x5A17C0FFEEULL};

    // Telemetry
    double total_alloc_vram_gib = 0.0;
    double last_accept_draft_per_step = 0.0;
    double last_emit_per_step = 0.0;
    double last_accept_pct = 0.0;
    double last_avg_draft_ms = 0.0;
    double last_avg_verify_ms = 0.0;
    double last_effective_tps = 0.0;
    double last_xfer_ms_per_tok = 0.0;
    int last_spec_steps = 0;
    int last_total_drafted = 0;
    int last_total_accepted = 0;

    void set_temp(float t) {
        samp_temp = t;
        target.samp_temp = t;
        draft.samp_temp = t;
    }

    void reset_state() {
        target.reset_state();
        draft.reset_state();
    }

    bool load(const std::string& target_path,
              const std::string& target_gpus_spec,
              const std::string& draft_path,
              const std::string& draft_gpu_spec,
              int requested_ctx,
              int k,
              const MgpuShaderPack& shaders) {
        spec_k = std::max(MIN_SPEC_K, std::min(k, std::min(MAX_SPEC_K, (int)MultiGpuPipelineRunner::MAX_SPEC_BATCH - 1)));
        target.samp_temp  = samp_temp;
        target.samp_top_p = samp_top_p;
        target.samp_top_k = samp_top_k;
        draft.samp_temp   = samp_temp;
        draft.samp_top_p  = samp_top_p;
        draft.samp_top_k  = samp_top_k;

        // Fast pre-flight GGUF header check so vocab mismatches fail immediately before loading 140+ GiB!
        {
            GgufDirectStreamer target_probe;
            GgufDirectStreamer draft_probe;
            if (!target_probe.open_model(target_path)) return false;
            if (!draft_probe.open_model(draft_path)) return false;
            if (target_probe.cfg.vocab_size != draft_probe.cfg.vocab_size) {
                std::fprintf(stderr,
                    "[SPEC ERR] Vocab mismatch! Target '%s' has vocab=%d, Draft '%s' has vocab=%d.\n"
                    "           Speculative decoding requires same-family models with identical vocabularies.\n",
                    target_probe.cfg.model_name.c_str(), target_probe.cfg.vocab_size,
                    draft_probe.cfg.model_name.c_str(), draft_probe.cfg.vocab_size);
                return false;
            }
            if (target_probe.cfg.bos_id != draft_probe.cfg.bos_id ||
                target_probe.cfg.eos_id != draft_probe.cfg.eos_id) {
                std::fprintf(stderr,
                    "[SPEC WARN] Special token IDs differ (target bos=%d/eos=%d vs draft bos=%d/eos=%d); "
                    "acceptance rate may be low if tokenizers differ.\n",
                    target_probe.cfg.bos_id, target_probe.cfg.eos_id,
                    draft_probe.cfg.bos_id, draft_probe.cfg.eos_id);
            }
        }

        // Load draft model FIRST onto --draft-gpu so VK_EXT_memory_budget automatically accounts for
        // draft's VRAM footprint when the target pipeline planner balances layers across all GPUs!
        std::printf("\n[SPEC INIT] Loading DRAFT model onto GPU(s) '%s' (K=%d, verify batch B<=%d)...\n",
                    draft_gpu_spec.c_str(), spec_k, spec_k + 1);
        std::fflush(stdout);
        if (!draft.load(draft_path, draft_gpu_spec, requested_ctx, shaders)) {
            std::fprintf(stderr, "[SPEC ERR] Failed to load draft model: %s\n", draft_path.c_str());
            return false;
        }

        std::printf("\n[SPEC INIT] Loading TARGET model onto GPU(s) '%s'...\n", target_gpus_spec.c_str());
        std::fflush(stdout);
        if (!target.load(target_path, target_gpus_spec, requested_ctx, shaders)) {
            std::fprintf(stderr, "[SPEC ERR] Failed to load target model: %s\n", target_path.c_str());
            return false;
        }

        if (target.streamer.cfg.vocab_size != draft.streamer.cfg.vocab_size) {
            std::fprintf(stderr, "[SPEC ERR] Vocab mismatch after load (%d vs %d)!\n",
                         target.streamer.cfg.vocab_size, draft.streamer.cfg.vocab_size);
            return false;
        }

        effective_ctx = std::min(target.plan.effective_ctx, draft.plan.effective_ctx);
        total_alloc_vram_gib = target.total_alloc_vram_gib + draft.total_alloc_vram_gib;

        double rss_g = 0.0, hwm_g = 0.0;
        read_proc_mem_gib(rss_g, hwm_g);
        std::printf("\n[SPEC READY] Lossless Speculative Decoding Active (K=%d | Verify B<=%d | ctx=%d)\n",
                    spec_k, spec_k + 1, effective_ctx);
        std::printf("[SPEC READY] Target: %s (%.2f GiB across %zu GPU) | Draft: %s (%.2f GiB on GPU '%s')\n",
                    target.streamer.cfg.model_name.c_str(), target.total_alloc_vram_gib, target.stages.size(),
                    draft.streamer.cfg.model_name.c_str(), draft.total_alloc_vram_gib, draft_gpu_spec.c_str());
        std::printf("[SPEC MEM]   Combined VRAM: %.2f GiB | Host VmRSS: %.3f GiB | Peak VmHWM: %.3f GiB\n\n",
                    total_alloc_vram_gib, rss_g, hwm_g);
        std::fflush(stdout);
        return true;
    }

    // Exact sparse Top-K + Top-P + Temperature probability distribution (<= 64 active tokens).
    // Matches orochi::tiered::sample_token_clean bit-for-bit so stochastic speculative verification
    // draws from the EXACT target distribution Q(x) with zero approximation error.
    struct SparseDist {
        int n = 0;
        int ids[64]{};
        float probs[64]{};

        float prob_of(int tok_id) const {
            for (int i = 0; i < n; ++i) {
                if (ids[i] == tok_id) return probs[i];
            }
            return 0.0f;
        }
    };

    static int argmax_logits(const float* logits, int V, int fallback_eos) {
        if (!logits || V <= 0) return fallback_eos;
        int best_id = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_id = i;
            }
        }
        return best_id;
    }

    static SparseDist build_sparse_dist(const float* logits, int V,
                                        float temp, int top_k, float top_p,
                                        int fallback_eos) {
        SparseDist d;
        if (!logits || V <= 0) {
            d.n = 1;
            d.ids[0] = fallback_eos;
            d.probs[0] = 1.0f;
            return d;
        }
        const int Keff = std::max(1, std::min(top_k, std::min(64, V)));
        std::pair<float, int> topk[64];
        int filled = 0;
        float min_v = -1e30f;
        int min_i = 0;
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (filled < Keff) {
                topk[filled++] = {v, i};
                if (filled == Keff) {
                    min_v = topk[0].first;
                    min_i = 0;
                    for (int j = 1; j < Keff; ++j) {
                        if (topk[j].first < min_v) {
                            min_v = topk[j].first;
                            min_i = j;
                        }
                    }
                }
            } else if (v > min_v) {
                topk[min_i] = {v, i};
                min_v = topk[0].first;
                min_i = 0;
                for (int j = 1; j < Keff; ++j) {
                    if (topk[j].first < min_v) {
                        min_v = topk[j].first;
                        min_i = j;
                    }
                }
            }
        }
        std::sort(topk, topk + filled, [](const auto& a, const auto& b) { return a.first > b.first; });

        const float inv_t = 1.0f / temp;
        const float mx = topk[0].first;
        double raw[64];
        double psum = 0.0;
        for (int i = 0; i < filled; ++i) {
            raw[i] = std::exp((double)((topk[i].first - mx) * inv_t));
            psum += raw[i];
        }
        if (psum <= 0.0) {
            d.n = 1;
            d.ids[0] = topk[0].second;
            d.probs[0] = 1.0f;
            return d;
        }
        const double inv_s = 1.0 / psum;
        double cum = 0.0;
        int cut = filled;
        for (int i = 0; i < filled; ++i) {
            raw[i] *= inv_s;
            cum += raw[i];
            if (cum >= (double)top_p) {
                cut = i + 1;
                break;
            }
        }
        double cut_sum = 0.0;
        for (int i = 0; i < cut; ++i) cut_sum += raw[i];
        const double inv_cut = (cut_sum > 0.0) ? (1.0 / cut_sum) : 1.0;
        d.n = cut;
        for (int i = 0; i < cut; ++i) {
            d.ids[i] = topk[i].second;
            d.probs[i] = (float)(raw[i] * inv_cut);
        }
        return d;
    }

    static int sample_from_dist(const SparseDist& d, std::mt19937_64& rng_in) {
        if (d.n <= 1) return d.ids[0];
        double sum = 0.0;
        for (int i = 0; i < d.n; ++i) sum += (double)d.probs[i];
        std::uniform_real_distribution<double> u(0.0, sum);
        double r = u(rng_in);
        double acc = 0.0;
        for (int i = 0; i < d.n; ++i) {
            acc += (double)d.probs[i];
            if (r <= acc) return d.ids[i];
        }
        return d.ids[0];
    }

    // Exact Leviathan et al. residual resampling: R(x) proportional to max(0, Q(x) - P(x))
    static int sample_residual_dist(const SparseDist& Q, const SparseDist& P, std::mt19937_64& rng_in) {
        double res[64];
        double rsum = 0.0;
        for (int i = 0; i < Q.n; ++i) {
            double diff = (double)Q.probs[i] - (double)P.prob_of(Q.ids[i]);
            res[i] = (diff > 0.0) ? diff : 0.0;
            rsum += res[i];
        }
        if (rsum <= 1e-12) {
            return sample_from_dist(Q, rng_in);
        }
        std::uniform_real_distribution<double> u(0.0, rsum);
        double r = u(rng_in);
        double acc = 0.0;
        for (int i = 0; i < Q.n; ++i) {
            acc += res[i];
            if (r <= acc) return Q.ids[i];
        }
        return Q.ids[0];
    }

    std::string generate_stream(const std::string& prompt_text,
                                int max_new_tokens,
                                std::function<bool(const std::string&, int, double)> on_piece,
                                std::function<bool(int, int)> on_pf,
                                double& out_pf_tps,
                                double& out_dec_tps,
                                int& out_gen_toks,
                                int* out_prompt_toks = nullptr,
                                bool* out_hit_eos = nullptr) {
        out_pf_tps = 0.0;
        out_dec_tps = 0.0;
        out_gen_toks = 0;
        if (out_hit_eos) *out_hit_eos = false;

        last_accept_draft_per_step = 0.0;
        last_emit_per_step = 0.0;
        last_accept_pct = 0.0;
        last_avg_draft_ms = 0.0;
        last_avg_verify_ms = 0.0;
        last_effective_tps = 0.0;
        last_xfer_ms_per_tok = 0.0;
        last_spec_steps = 0;
        last_total_drafted = 0;
        last_total_accepted = 0;

        // 1. Tokenize prompt with target's tokenizer (verified identical vocab to draft)
        std::vector<int> prompt_ids = target.streamer.tok.encode(prompt_text);
        if (prompt_ids.empty() && target.streamer.cfg.bos_id >= 0) {
            prompt_ids.push_back(target.streamer.cfg.bos_id);
        }
        if (target.streamer.cfg.bos_id >= 0 && !prompt_ids.empty() && prompt_ids[0] != target.streamer.cfg.bos_id) {
            std::string first_tok = (prompt_ids[0] >= 0 && prompt_ids[0] < (int)target.streamer.tok.id_to_tok.size())
                                    ? target.streamer.tok.id_to_tok[prompt_ids[0]] : "";
            if (first_tok != "<|begin_of_text|>" && first_tok != "<bos>" && first_tok != "<s>" &&
                first_tok != "<|im_start|>") {
                prompt_ids.insert(prompt_ids.begin(), target.streamer.cfg.bos_id);
            }
        }

        const int max_ctx = effective_ctx;
        if ((int)prompt_ids.size() >= max_ctx - 1) {
            prompt_ids.resize((size_t)(max_ctx - 2));
        }
        const int n_prompt = (int)prompt_ids.size();
        if (out_prompt_toks) *out_prompt_toks = n_prompt;
        if (n_prompt <= 0) return {};

        const int V = target.streamer.cfg.vocab_size;
        const int fallback_eos = (target.streamer.cfg.eos_id >= 0) ? target.streamer.cfg.eos_id : 0;
        const bool greedy = (samp_temp <= 0.01f);

        // 2. Compute independent longest matching KV prefix for BOTH target and draft
        int common_t = 0;
        int lim_t = std::min(target.kv_len(), n_prompt - 1);
        while (common_t < lim_t && target.cached_tokens[common_t] == prompt_ids[common_t]) ++common_t;
        target.truncate_kv(common_t);

        int common_d = 0;
        int lim_d = std::min(draft.kv_len(), n_prompt);
        while (common_d < lim_d && draft.cached_tokens[common_d] == prompt_ids[common_d]) ++common_d;
        draft.truncate_kv(common_d);

        // 3. Chunked B=32 Prefill on BOTH draft (no logits needed) and target (logits on final chunk)
        std::vector<float> logits;
        auto t_pf0 = std::chrono::steady_clock::now();

        for (int off = common_d; off < n_prompt; off += (int)MultiGpuPipelineRunner::MAX_BATCH) {
            int bc = std::min((int)MultiGpuPipelineRunner::MAX_BATCH, n_prompt - off);
            if (!draft.forward_tokens(prompt_ids.data() + off, bc, off, false, nullptr)) {
                return {};
            }
            for (int k = 0; k < bc; ++k) draft.cached_tokens.push_back(prompt_ids[off + k]);
        }

        int n_new_pf = n_prompt - common_t;
        for (int off = common_t; off < n_prompt; off += (int)MultiGpuPipelineRunner::MAX_BATCH) {
            int bc = std::min((int)MultiGpuPipelineRunner::MAX_BATCH, n_prompt - off);
            bool need_logits = (off + bc == n_prompt);
            if (!target.forward_tokens(prompt_ids.data() + off, bc, off, need_logits, need_logits ? &logits : nullptr)) {
                return {};
            }
            for (int k = 0; k < bc; ++k) target.cached_tokens.push_back(prompt_ids[off + k]);
            if (on_pf && !on_pf(off + bc - common_t, n_new_pf)) return {};
        }

        double pf_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
        out_pf_tps = (double)n_new_pf / pf_sec;

        // 4. Sample initial token from target's prefill logits
        int pos = n_prompt;
        int budget = std::min(max_new_tokens, std::max(0, max_ctx - pos - 1));
        if (budget <= 0) return {};

        std::string full_out;
        auto t_dec0 = std::chrono::steady_clock::now();

        auto emit_token = [&](int tok_id) -> bool {
            out_gen_toks++;
            std::string piece = target.streamer.tok.decode_token(tok_id);
            full_out += piece;
            double dt_now = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
            double cur_tps = (double)out_gen_toks / dt_now;
            if (on_piece && !on_piece(piece, out_gen_toks, cur_tps)) return false;
            return true;
        };

        int cur_tok = greedy
            ? argmax_logits(logits.data(), V, fallback_eos)
            : sample_from_dist(build_sparse_dist(logits.data(), V, samp_temp, samp_top_k, samp_top_p, fallback_eos), rng);

        if (target.is_stop_token(cur_tok)) {
            if (out_hit_eos) *out_hit_eos = true;
            return full_out;
        }
        if (!emit_token(cur_tok)) {
            double dec_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
            out_dec_tps = (double)out_gen_toks / dec_sec;
            last_effective_tps = out_dec_tps;
            return full_out;
        }

        // =========================================================================================
        // CRITICAL KV-ALIGNMENT INVARIANT (Explicit Proof Walkthrough):
        //
        // Example: prompt length = 10 (slots 0..9), K = 3.
        //   Start of iteration: pos = 10, cur_tok = A (already emitted, NOT YET in target KV).
        //     target.kv_len() == 10 (holds [p0..p9]).
        //     draft.kv_len()  == 10 (holds [p0..p9]), draft_pending = [A].
        //
        //   Step 1 (Draft):
        //     1a) draft runs draft_pending=[A] at pos0=10 -> draft KV has [p0..p9, A] (len 11), predicts d_0=B.
        //     1b) draft runs [B] at pos0=11 -> draft KV has [p0..p9, A, B] (len 12), predicts d_1=C.
        //     1c) draft runs [C] at pos0=12 -> draft KV has [p0..p9, A, B, C] (len 13), predicts d_2=D.
        //     Note: draft does NOT run D! After Step 1: draft_toks = [B, C, D] (m=3), draft.kv_len() == pos + m == 13.
        //
        //   Step 2 (Batched Target Verify, B = m + 1 = 4):
        //     target runs verify_ids = [A, B, C, D] at pos0 = 10 -> writes slots 10, 11, 12, 13
        //     and returns logits [L_0, L_1, L_2, L_3] (where L_i predicts token after verify_ids[0..i]).
        //
        //   Step 3 & 4 (Verify + Exact KV Sync):
        //     Case A — Partial accept (e.g. accepted = 1: B accepted, C rejected, target picks Y from L_1):
        //       * Emitted: [B, Y]. Target KV slots 0..11 hold [p0..p9, A, B] -> target.cached_tokens appends [A, B] (len 12).
        //       * Draft KV slots 0..12 hold [p0..p9, A, B, C] -> draft.truncate_kv(12) keeps exact [p0..p9, A, B] (len 12).
        //       * Next iter: pos = 10 + 1 + 1 = 12, cur_tok = Y, draft_pending = [Y] (draft.kv_len() == pos == 12).
        //       * Stale slots >= 12 in both GPUs are overwritten on next forward at pos0 = 12!
        //
        //     Case B — Full accept + Bonus token (accepted = m = 3: B, C, D accepted, target picks bonus E from L_3):
        //       * Emitted: [B, C, D, E]. Target KV slots 0..13 hold [p0..p9, A, B, C, D] -> len 14.
        //       * Draft KV slots 0..12 hold [p0..p9, A, B, C] (len 13 — draft NEVER ran D or E!).
        //       * Next iter: pos = 10 + 3 + 1 = 14, cur_tok = E, draft_pending = [D, E] (draft.kv_len() == 13 == pos - 1).
        //       * Next Step 1a runs draft([D, E], B=2, pos0=13, compute_logits=true) -> draft KV becomes
        //         [p0..p9, A, B, C, D, E] (len 15 == pos + 1) and returns logits for E at pos 14!
        //
        //   In BOTH cases, target KV and draft KV remain 100% bit-exact at every position, across
        //   partial accepts, full accepts, early EOS, cancellations, and multi-turn chat turns!
        // =========================================================================================

        std::vector<int> draft_pending = {cur_tok};
        std::vector<int> draft_toks;
        std::vector<SparseDist> draft_dists;
        std::vector<int> verify_ids;
        std::vector<float> draft_logits;
        std::vector<float> target_logits;
        draft_toks.reserve((size_t)spec_k);
        draft_dists.reserve((size_t)spec_k);
        verify_ids.reserve((size_t)spec_k + 1u);

        std::uniform_real_distribution<double> u01(0.0, 1.0);

        double total_draft_ms = 0.0;
        double total_verify_ms = 0.0;
        double total_xfer_ms = 0.0;
        int spec_steps = 0;
        int total_drafted = 0;
        int total_accepted = 0;
        bool hit_eos = false;
        bool cancelled = false;

        while (out_gen_toks < budget && !hit_eos && !cancelled) {
            const int rem = budget - out_gen_toks;
            const int room = max_ctx - pos - 1; // target needs pos + 1 + m <= max_ctx
            // When rem == 1 we only need 1 final token from target, so skip drafting (max_draft = 0).
            const int max_draft = std::min({
                spec_k,
                (int)MultiGpuPipelineRunner::MAX_SPEC_BATCH - 1,
                std::max(0, room),
                std::max(0, rem - 1)
            });

            draft_toks.clear();
            draft_dists.clear();

            // ---- STEP 1: Draft up to max_draft candidate tokens on draft GPU ----
            if (max_draft > 0) {
                auto td0 = std::chrono::steady_clock::now();

                int d_pos0 = draft.kv_len();
                int d_nb = (int)draft_pending.size();
                if (!draft.forward_tokens(draft_pending.data(), d_nb, d_pos0, true, &draft_logits)) {
                    break;
                }
                for (int tok : draft_pending) draft.cached_tokens.push_back(tok);

                for (int j = 0; j < max_draft; ++j) {
                    int d_tok = 0;
                    if (greedy) {
                        d_tok = argmax_logits(draft_logits.data(), V, fallback_eos);
                    } else {
                        SparseDist P = build_sparse_dist(draft_logits.data(), V, samp_temp, samp_top_k, samp_top_p, fallback_eos);
                        d_tok = sample_from_dist(P, rng);
                        draft_dists.push_back(P);
                    }
                    draft_toks.push_back(d_tok);

                    // Stop drafting further tokens once draft proposes a stop token or reaches max_draft
                    if (target.is_stop_token(d_tok) || j + 1 >= max_draft) {
                        break;
                    }
                    int next_dpos = draft.kv_len();
                    if (!draft.forward_tokens(&d_tok, 1, next_dpos, true, &draft_logits)) {
                        break;
                    }
                    draft.cached_tokens.push_back(d_tok);
                }

                total_draft_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - td0).count();
            }

            const int m = (int)draft_toks.size();

            // ---- STEP 2: Target verifies ALL B = m + 1 tokens in ONE batched forward pass ----
            verify_ids.clear();
            verify_ids.push_back(cur_tok);
            for (int j = 0; j < m; ++j) verify_ids.push_back(draft_toks[j]);

            double xfer_ms = 0.0;
            auto tv0 = std::chrono::steady_clock::now();
            bool ok = false;
            if (m == 0) {
                ok = target.forward_tokens(verify_ids.data(), 1, pos, true, &target_logits, &xfer_ms, false);
            } else {
                ok = target.forward_tokens_all_logits(verify_ids.data(), m + 1, pos, target_logits, &xfer_ms);
            }
            double verify_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            if (!ok) break;

            total_xfer_ms += xfer_ms;
            if (m > 0) {
                total_verify_ms += verify_ms;
                spec_steps++;
                total_drafted += m;
            }

            // ---- STEP 3: Lossless verification & immediate token streaming ----
            int accepted = 0;
            int corrected_tok = -1;
            bool rejected = false;

            for (int i = 0; i < m; ++i) {
                const float* q_logits = target_logits.data() + (size_t)i * (size_t)V;
                const int d_tok = draft_toks[i];

                if (greedy) {
                    int t_tok = argmax_logits(q_logits, V, fallback_eos);
                    if (t_tok == d_tok) {
                        accepted++;
                        if (target.is_stop_token(d_tok)) {
                            hit_eos = true;
                            break;
                        }
                        if (!emit_token(d_tok)) {
                            cancelled = true;
                            break;
                        }
                    } else {
                        rejected = true;
                        corrected_tok = t_tok;
                        break;
                    }
                } else {
                    SparseDist Q = build_sparse_dist(q_logits, V, samp_temp, samp_top_k, samp_top_p, fallback_eos);
                    const SparseDist& P = draft_dists[i];
                    float p_val = P.prob_of(d_tok);
                    float q_val = Q.prob_of(d_tok);
                    bool accept_it = (q_val >= p_val) || (p_val > 0.0f && u01(rng) * (double)p_val < (double)q_val);
                    if (accept_it) {
                        accepted++;
                        if (target.is_stop_token(d_tok)) {
                            hit_eos = true;
                            break;
                        }
                        if (!emit_token(d_tok)) {
                            cancelled = true;
                            break;
                        }
                    } else {
                        rejected = true;
                        corrected_tok = sample_residual_dist(Q, P, rng);
                        break;
                    }
                }
            }

            total_accepted += accepted;

            // Emit either the rejected/corrected token (if rejected) OR the bonus token from L_m (if all m accepted)
            int next_cur_tok = -1;
            if (!hit_eos && !cancelled) {
                if (rejected) {
                    next_cur_tok = corrected_tok;
                } else {
                    // All m draft tokens accepted (or m == 0): sample bonus/final token from target logits[m]
                    const float* bonus_logits = target_logits.data() + (size_t)m * (size_t)V;
                    next_cur_tok = greedy
                        ? argmax_logits(bonus_logits, V, fallback_eos)
                        : sample_from_dist(
                              build_sparse_dist(bonus_logits, V, samp_temp, samp_top_k, samp_top_p, fallback_eos), rng);
                }

                if (target.is_stop_token(next_cur_tok)) {
                    hit_eos = true;
                } else if (out_gen_toks < budget) {
                    if (!emit_token(next_cur_tok)) {
                        cancelled = true;
                    }
                }
            }

            // ---- STEP 4: Exact KV synchronization for BOTH target and draft ----
            // Target validly wrote verify_ids[0 .. accepted] at slots [pos .. pos + accepted].
            for (int k = 0; k <= accepted; ++k) {
                target.cached_tokens.push_back(verify_ids[k]);
            }
            pos += accepted + 1;

            if (m == 0) {
                // Draft did not run this step; record next_cur_tok if loop somehow continued
                if (next_cur_tok >= 0) draft_pending.push_back(next_cur_tok);
            } else if (accepted < m) {
                // Partial accept (or early EOS/cancel before m): draft KV has [0 .. pos - 1] exact; rewind stale tail.
                draft.truncate_kv(pos);
                draft_pending.clear();
                if (next_cur_tok >= 0) draft_pending.push_back(next_cur_tok);
            } else {
                // Full accept (accepted == m): draft KV holds [0 .. pos - 2] (never ran draft_toks[m - 1] or bonus).
                // On next iteration, feed [draft_toks[m - 1], bonus_tok] as a B=2 pass at draft.kv_len() == pos - 1!
                draft_pending.clear();
                draft_pending.push_back(draft_toks[m - 1]);
                if (next_cur_tok >= 0) draft_pending.push_back(next_cur_tok);
            }

            if (next_cur_tok >= 0) cur_tok = next_cur_tok;
        }

        if (out_hit_eos) *out_hit_eos = hit_eos;

        double dec_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
        out_dec_tps = (out_gen_toks > 0) ? ((double)out_gen_toks / dec_sec) : 0.0;

        last_spec_steps = spec_steps;
        last_total_drafted = total_drafted;
        last_total_accepted = total_accepted;
        last_effective_tps = out_dec_tps;
        if (spec_steps > 0) {
            last_accept_draft_per_step = (double)total_accepted / (double)spec_steps;
            last_emit_per_step = last_accept_draft_per_step + 1.0;
            last_accept_pct = (total_drafted > 0) ? (100.0 * (double)total_accepted / (double)total_drafted) : 0.0;
            last_avg_draft_ms = total_draft_ms / (double)spec_steps;
            last_avg_verify_ms = total_verify_ms / (double)spec_steps;
        }
        last_xfer_ms_per_tok = (out_gen_toks > 1) ? (total_xfer_ms / (double)(out_gen_toks - 1)) : 0.0;
        return full_out;
    }

    void print_spec_stats() const {
        double rss_g = 0.0, hwm_g = 0.0;
        read_proc_mem_gib(rss_g, hwm_g);
        std::printf("[SPEC STATS] Accept Rate: %.2f tok/step (%.1f%% of K=%d, %.2f draft/step) | "
                    "Draft: %.1f ms | Verify(B=%d): %.1f ms | Effective: %.2f tok/s\n",
                    last_emit_per_step, last_accept_pct, spec_k, last_accept_draft_per_step,
                    last_avg_draft_ms, spec_k + 1, last_avg_verify_ms, last_effective_tps);
        std::printf("[SPEC MEM]   Target VRAM: %.2f GiB + Draft VRAM: %.2f GiB = %.2f GiB | "
                    "Host VmRSS: %.3f GiB | Peak VmHWM: %.3f GiB\n",
                    target.total_alloc_vram_gib, draft.total_alloc_vram_gib, total_alloc_vram_gib,
                    rss_g, hwm_g);
        std::fflush(stdout);
    }
};

} // namespace orochi::mgpu
