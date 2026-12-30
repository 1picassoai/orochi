#pragma once
// metal_engine.hpp — Clean SOLID Coordinator for Native Apple Silicon Metal Engine (B=1..16 / PF B=64, Metal 4 NA + Fallback)
// Composes MetalContext, MetalModel, MetalKVCache, MetalForwardExecutor, TokenSampler/LoopGuard,
// MetalSpecDecoder (SAM + Lossless Verify), and DFlash2DraftEngine (Coachwhip DraftTree).
#include "metal_context.hpp"
#include "metal_loader.hpp"
#include "metal_kv.hpp"
#include "metal_sampling.hpp"
#include "metal_forward.hpp"
#include "metal_dflash2.hpp"
#include "metal_tree_spec.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace orochi_metal {

struct MetalEngine {
    // Composed Single-Responsibility Subsystems (Dependency Injection / Composition)
    MetalContext         mctx;
    MetalModel           model;
    MetalKVCache         kv;
    MetalForwardExecutor fwd;
    TokenSampler         sampler;
    MetalSpecDecoder     spec;
    DFlash2DraftEngine   dflash;

    bool             has_dflash          = false;
    id<MTLBuffer>    buf_tap             = nil;
    std::vector<int> tap_layers;
    int              dflash_ctx_synced   = 0;
    int              default_cascade_pct = 20;

    int max_ctx() const { return kv.max_ctx; }
    int num_slots() const { return kv.num_slots; }
    int max_ctx_per_slot() const { return kv.max_ctx; }

    uint64_t total_gpu_bytes() const {
        return model.total_gpu_bytes + kv.total_kv_bytes + (has_dflash ? dflash.total_gpu_bytes : 0ULL);
    }

    int effective_dflash_block_size(int req_bs = 0) const {
        if (!has_dflash) return METAL_MAX_B;
        int bs = req_bs;
        if (const char* env_bs = std::getenv("OROCHI_DFLASH_BLOCK_SIZE")) {
            if (env_bs[0] != '\0') {
                int parsed = std::atoi(env_bs);
                if (parsed >= 2) bs = parsed;
            }
        }
        if (bs <= 0) bs = 16;
        int max_bs = std::min(dflash.cfg.block_size, METAL_MAX_B);
        if (max_bs < 2) return max_bs;
        return std::clamp(bs, 2, max_bs);
    }

    void reset_ema() { fwd.reset_ema(); }

    void reset_state() {
        kv.reset();
        spec.reset();
        sampler.reset_history();
        fwd.reset_ema();
        if (has_dflash) {
            dflash.reset();
            dflash_ctx_synced = 0;
        }
    }

    bool load(const std::string& gguf_path, orochi::BpeTokenizer& tok,
              int ctx_limit = 16384, int req_hot = 512, int req_warm_mode = 3, bool use_cache = true,
              uint64_t reserve_gpu_bytes = 0, int req_slots = 1, bool ctx_explicit = false) {
        if (!mctx.init()) return false;
        if (!orochi::gguf::load_tokenizer_from_gguf(gguf_path, tok)) return false;
        if (!model.load_gguf(gguf_path, mctx, req_hot, req_warm_mode, use_cache, reserve_gpu_bytes)) return false;

        for (const char* eos_tok : {"<|eot|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>",
                                    "<|eot_id|>", "<turn|>", "<end_of_turn>", "<eos>"}) {
            if (int eid = tok.token_to_id(eos_tok); eid >= 0) {
                if (!orochi::is_eos(model.cfg, eid)) model.cfg.eos_token_ids.push_back(eid);
            }
        }

        if (!kv.init(mctx, model, ctx_limit, req_slots, ctx_explicit)) return false;
        return fwd.init(mctx, model, kv);
    }

    bool load_draft(const std::string& draft_dir, bool use_cache = true) {
        if (draft_dir.empty()) return false;
        if (!dflash.load(draft_dir, mctx.device, mctx.queue, use_cache)) return false;
        if (dflash.cfg.hidden_size != model.cfg.hidden_size) {
            std::fprintf(stderr, "[dflash2] hidden_size mismatch: draft=%d vs target=%d\n",
                         dflash.cfg.hidden_size, model.cfg.hidden_size);
            return false;
        }
        tap_layers = dflash.cfg.target_layer_ids;
        int layer_shift = 0;
        if (const char* ls = std::getenv("OROCHI_DFLASH_LAYER_SHIFT")) {
            layer_shift = std::atoi(ls);
        }
        for (int& lid : tap_layers) {
            lid = std::clamp(lid + layer_shift, -1, model.cfg.num_hidden_layers - 1);
        }
        size_t tap_bytes = (size_t)METAL_MAX_PF_B * (size_t)dflash.cfg.n_tap() * (size_t)model.cfg.hidden_size * sizeof(float);
        buf_tap = mctx.alloc_shared(tap_bytes);
        if (!buf_tap) return false;

        fwd.register_residency_buffers({
            dflash.q_slab, dflash.s_slab, dflash.buf_kv_k, dflash.buf_kv_v,
            dflash.buf_sel_hproj_f16, buf_tap
        });
        has_dflash = true;
        dflash_ctx_synced = 0;
        return true;
    }

    // Delegated Forward / LM-Head / Tree-KV operations
    void run_shared_lm_head_topk(id<MTLBuffer> x_norm_buf, int B, int K_top,
                                 float scale, float softcap,
                                 int* out_ids, float* out_logits) const {
        fwd.run_shared_lm_head_topk(mctx, model, x_norm_buf, B, K_top, scale, softcap, out_ids, out_logits);
    }

    TargetDist compute_target_dist(int batch_idx, bool force_greedy,
                                   const int* extra_toks = nullptr, int n_extra = 0) const {
        return fwd.compute_target_dist(model, sampler, batch_idx, force_greedy, extra_toks, n_extra);
    }

    void compact_tree_kv(int pos0, const int* kept_nodes, int n_keep) const {
        fwd.compact_tree_kv(mctx, model, kv, pos0, kept_nodes, n_keep);
    }

    void forward_batch_dists(const int* tok_ids, int B, int pos0, bool skip_lm,
                             TargetDist* out_dists, bool force_greedy = false,
                             const HiddenTapSpec* tap = nullptr,
                             const TreeSpecPC* tree_pc = nullptr,
                             int slot_id = 0) {
        fwd.forward_batch_dists(mctx, model, kv, sampler, has_dflash,
                                tok_ids, B, pos0, skip_lm, out_dists, force_greedy, tap, tree_pc, slot_id);
    }

    // Multi-slot prefill chunk (skip_lm=true) strictly isolated to slot_id's KV slab
    void forward_slot_prefill_chunk(int slot_id, const int* tok_ids, int B, int pos0) {
        fwd.active_cascade_pct = 100;
        fwd.forward_batch_dists(mctx, model, kv, sampler, false,
                                tok_ids, B, pos0, true, nullptr, false, nullptr, nullptr, slot_id);
    }

    // Multi-slot final prompt token prefill + TargetDist using that slot's independent TokenSampler
    TargetDist forward_slot_prefill_last(int slot_id, int tok_id, int pos,
                                         const TokenSampler& slot_sampler, bool force_greedy = false) {
        fwd.active_cascade_pct = 100;
        TargetDist dist{};
        fwd.forward_batch_dists(mctx, model, kv, slot_sampler, false,
                                &tok_id, 1, pos, false, &dist, force_greedy, nullptr, nullptr, slot_id);
        return dist;
    }

    // TRUE batched multi-user GPU decode across B independent slots in ONE Metal command buffer
    void forward_decode_batch(const int* tok_ids, const int* slot_ids, const int* slot_pos, int B,
                              const TokenSampler* const* slot_samplers,
                              TargetDist* out_dists, bool force_greedy = false) {
        fwd.forward_decode_batch(mctx, model, kv, tok_ids, slot_ids, slot_pos, B,
                                 slot_samplers, out_dists, force_greedy);
    }

    void forward_batch(const int* tok_ids, int B, int pos0, bool skip_lm,
                       int* out_next_toks, bool force_greedy = false) {
        if (skip_lm || !out_next_toks) {
            forward_batch_dists(tok_ids, B, pos0, true, nullptr, force_greedy);
            return;
        }
        TargetDist dists[METAL_MAX_B];
        forward_batch_dists(tok_ids, B, pos0, false, dists, force_greedy);
        for (int b = 0; b < B; ++b) {
            out_next_toks[b] = sampler.pick_token(dists[b], force_greedy);
        }
    }

    // Complete streaming generation with dynamic KV growth, prefix KV reuse, B=64 prefill,
    // DFlash-2 + Coachwhip DraftTree / SAM lossless speculative decoding, thinking-budget guard & LoopGuard.
    GenResult generate_stream(
        std::vector<int> ids,
        const orochi::BpeTokenizer& tok,
        const GenOptions& gopt,
        std::function<void(const std::string& piece, int gen_toks, double cur_tps, int spec_acc)> on_piece = nullptr,
        std::function<void(int pf_done, int pf_total, double pf_tps, int kv_reused)> on_pf = nullptr,
        std::atomic<bool>* cancel = nullptr)
    {
        GenResult res{};
        if (ids.empty()) return res;

        // Dynamically grow INT8 KV-Cache if prompt approaches allocated capacity (16K->32K->64K->128K->262K)
        if (kv.ensure_capacity(mctx, model, (int)ids.size() + METAL_MAX_PF_B + 512)) {
            fwd.sync_kv_compact_descs(model, kv);
        }

        if ((int)ids.size() >= kv.max_ctx - 512) {
            // StreamingLLM Sink + Sliding-Window Context Compression:
            // Preserve the first 256 anchor/system tokens + most recent turns instead of wiping context!
            const int sink_n = std::min(256, std::max(0, (int)ids.size() / 8));
            const int keep_tail = std::max(256, kv.max_ctx - 1024 - sink_n);
            if ((int)ids.size() > sink_n + keep_tail) {
                std::vector<int> rolled;
                rolled.reserve((size_t)(sink_n + keep_tail));
                rolled.insert(rolled.end(), ids.begin(), ids.begin() + sink_n);
                rolled.insert(rolled.end(), ids.end() - keep_tail, ids.end());
                ids = std::move(rolled);
            }
            kv.reset();
            spec.reset();
            if (has_dflash) {
                dflash.reset();
                dflash_ctx_synced = 0;
            }
        }

        int prefix = kv.common_prefix_len(ids);
        const int cached_n = (int)kv.cached_toks.size();
        const int swa_margin = (model.cfg.sliding_window > 0 && cached_n > model.cfg.sliding_window)
                             ? (METAL_MAX_PF_B + 16)
                             : kv.max_ctx;
        if (prefix > 0 && (cached_n - prefix) > swa_margin) {
            // Sliding-window ring buffer already overwrote older slots before `prefix`
            kv.reset();
            prefix = 0;
        }

        const bool use_dflash = (has_dflash && gopt.enable_spec);
        if (use_dflash) {
            if (prefix > 0 && dflash_ctx_synced > 0) {
                if (prefix >= dflash_ctx_synced) {
                    // Normal multi-turn case: target KV is <=15 tokens ahead of DFlash-2's last ingested tap.
                    // Clamp prefix to dflash_ctx_synced so BOTH caches stay 100% bit-exact with ZERO full re-prefill!
                    if ((cached_n - dflash_ctx_synced) <= swa_margin) {
                        prefix = dflash_ctx_synced;
                    } else {
                        kv.reset();
                        dflash.reset();
                        dflash_ctx_synced = 0;
                        prefix = 0;
                    }
                } else {
                    int trim_n = dflash_ctx_synced - prefix;
                    if (trim_n <= dflash.cache_len()) {
                        dflash.trim_cache(trim_n);
                        dflash_ctx_synced = dflash.cache_offset();
                    } else {
                        kv.reset();
                        dflash.reset();
                        dflash_ctx_synced = 0;
                        prefix = 0;
                    }
                }
            } else if (dflash_ctx_synced > 0 || prefix > 0) {
                kv.reset();
                dflash.reset();
                dflash_ctx_synced = 0;
                prefix = 0;
            }
        }
        res.prompt_toks = (int)ids.size();
        res.kv_reused   = prefix;

        const float base_rep_pen = use_dflash ? 1.0f : gopt.repeat_penalty;
        sampler.configure(gopt, use_dflash);
        LoopGuard loop_guard;
        loop_guard.reset(base_rep_pen);
        spec.stats.reset();

        const bool is_greedy = sampler.is_greedy();
        auto is_cancelled = [&]() -> bool {
            return cancel && cancel->load(std::memory_order_acquire);
        };

        // Optional DFlash-2 tapped target hidden state buffer
        const int H = model.cfg.hidden_size;
        const int n_tap = use_dflash ? (int)tap_layers.size() : 0;
        const size_t tap_stride = (size_t)n_tap * (size_t)H;
        const int df_keep_ctx = use_dflash ? dflash.cfg.keep_ctx() : 0;
        HiddenTapSpec tap_spec{};
        if (use_dflash) {
            tap_spec.after_layers = tap_layers.data();
            tap_spec.n_layers     = n_tap;
            tap_spec.dst          = buf_tap;
        }
        std::vector<float> pending_tap;
        int pending_S = 0;
        int pf_skipped_tap = 0;
        auto append_tapped = [&](int n_rows) {
            if (!use_dflash || n_rows <= 0) return;
            const float* src = (const float*)buf_tap.contents;
            if (dflash.cfg.all_sliding() && df_keep_ctx > 0) {
                int total_rows = pending_S + n_rows;
                if (total_rows > df_keep_ctx) {
                    int drop = total_rows - df_keep_ctx;
                    if (drop >= pending_S) {
                        int src_skip = drop - pending_S;
                        int take = n_rows - src_skip;
                        pending_tap.resize((size_t)take * tap_stride);
                        std::memcpy(pending_tap.data(), src + (size_t)src_skip * tap_stride,
                                    (size_t)take * tap_stride * sizeof(float));
                        pending_S = take;
                    } else {
                        int keep_old = pending_S - drop;
                        std::memmove(pending_tap.data(),
                                     pending_tap.data() + (size_t)drop * tap_stride,
                                     (size_t)keep_old * tap_stride * sizeof(float));
                        pending_tap.resize((size_t)(keep_old + n_rows) * tap_stride);
                        std::memcpy(pending_tap.data() + (size_t)keep_old * tap_stride,
                                    src, (size_t)n_rows * tap_stride * sizeof(float));
                        pending_S = keep_old + n_rows;
                    }
                    pf_skipped_tap += drop;
                    return;
                }
            }
            size_t old_sz = pending_tap.size();
            pending_tap.resize(old_sz + (size_t)n_rows * tap_stride);
            std::memcpy(pending_tap.data() + old_sz, src, (size_t)n_rows * tap_stride * sizeof(float));
            pending_S += n_rows;
        };

        // 1. Batched Prefill (B=64 Metal 4 fast prefill! Stays 100% dense & warm-inits Moving Markov EMA)
        if (prefix == 0) fwd.reset_ema();
        fwd.active_cascade_pct = 100;
        auto tp0 = std::chrono::steady_clock::now();
        int n_new = (int)ids.size() - prefix;
        int n_pf_bulk = n_new - 1;
        int actual_pf = prefix;
        if (on_pf) on_pf(0, n_new, 0.0, prefix);

        // Stream DFlash-2 context KV directly per prefill chunk instead of buffering 2048 rows (272 MB)
        // in pending_tap; skip GPU tap dispatches entirely for tokens outside the sliding window.
        const int tap_start_rel = (use_dflash && dflash.cfg.all_sliding() && df_keep_ctx > 0)
                                ? std::max(0, n_new - df_keep_ctx)
                                : 0;
        bool df_pf_skipped_any = false;

        const int pf_chunk = (model.down_is_transposed && model.warm_mode_used == 3) ? METAL_MAX_PF_B : METAL_MAX_B;
        for (int off = 0; off < n_pf_bulk && !is_cancelled(); off += pf_chunk) {
            int bs = std::min(pf_chunk, n_pf_bulk - off);
            const bool need_tap = use_dflash && ((off + bs) > tap_start_rel);
            forward_batch_dists(ids.data() + prefix + off, bs, prefix + off, true, nullptr, false,
                                need_tap ? &tap_spec : nullptr);
            if (use_dflash) {
                if (!need_tap) {
                    pf_skipped_tap += bs;
                } else {
                    const int skip_in_chunk = std::max(0, tap_start_rel - off);
                    const int take_in_chunk = bs - skip_in_chunk;
                    pf_skipped_tap += skip_in_chunk;
                    if (pf_skipped_tap > 0) {
                        dflash.set_cache_offset(dflash.cache_offset() + pf_skipped_tap);
                        dflash_ctx_synced = dflash.cache_offset();
                        pf_skipped_tap = 0;
                        df_pf_skipped_any = true;
                    }
                    if (take_in_chunk > 0) {
                        const float* tap_src = (const float*)buf_tap.contents;
                        dflash.ingest_context_only(tap_src + (size_t)skip_in_chunk * tap_stride, take_in_chunk);
                        dflash_ctx_synced = dflash.cache_offset();
                    }
                }
            }
            actual_pf = prefix + off + bs;
            double dt_so_far = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count());
            if (on_pf) on_pf(actual_pf - prefix, n_new, (double)(actual_pf - prefix) / dt_so_far, prefix);
        }

        if (is_cancelled()) {
            if (use_dflash && df_pf_skipped_any) {
                dflash.reset();
                dflash_ctx_synced = 0;
            }
            kv.assign_prefix(ids, (size_t)actual_pf);
            res.ctx_used = actual_pf;
            res.cancelled = true;
            return res;
        }

        int nxt = 0;
        {
            TargetDist last_d{};
            forward_batch_dists(&ids.back(), 1, (int)ids.size() - 1, false, &last_d, is_greedy,
                                use_dflash ? &tap_spec : nullptr);
            append_tapped(1);
            nxt = sampler.pick_token(last_d, is_greedy);
        }
        if (use_dflash && pf_skipped_tap > 0) {
            dflash.set_cache_offset(dflash.cache_offset() + pf_skipped_tap);
            dflash_ctx_synced = dflash.cache_offset();
            pf_skipped_tap = 0;
        }
        double dt_pf = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count());
        res.pf_tps = (double)n_new / dt_pf;
        if (on_pf) on_pf(n_new, n_new, res.pf_tps, prefix);

        kv.assign_prefix(ids, ids.size());
        spec.sync_history(kv.cached_toks);
        int pos_cur = (int)ids.size();

        // 2. Decode Loop: DFlash-2 + Coachwhip DraftTree / Monotonic SAM B=16 + 1-Bit hi_plane Cascade + Moving Markov EMA
        if (fwd.has_hi1_popcnt) fwd.ema_warm = true;
        fwd.active_cascade_pct = std::clamp(gopt.cascade_pct, 10, 100);
        auto td0 = std::chrono::steady_clock::now();
        int gen_n = 0;
        int conf_fb_n = 0;
        int eot_id = tok.token_to_id("<|eot|>");
        int eom_id = tok.token_to_id("<|eom|>");

        // Thinking-budget guard (Muse-Glimmer <|start|> format): cleanly closes to=self -> to=user at most once
        int eff_think_budget = gopt.think_budget;
        if (const char* env_tb = std::getenv("OROCHI_THINK_BUDGET")) {
            if (env_tb[0] != '\0') eff_think_budget = std::atoi(env_tb);
        }
        const bool can_force_think_close =
            gopt.enable_thinking && eff_think_budget > 0 &&
            eom_id >= 0 &&
            tok.token_to_id("<|start|>") >= 0 &&
            tok.token_to_id("<|message|>") >= 0;
        std::vector<int> think_close_ids;
        if (can_force_think_close) {
            think_close_ids = tok.encode("<|eom|><|start|>assistant to=user<|message|>");
        }
        bool forced_think_close = false;

        auto emit_tok = [&](int t) -> bool {
            if (orochi::is_eos(model.cfg, t)) {
                if (gopt.enable_thinking && (t == eot_id || (eom_id >= 0 && t == eom_id)) &&
                    res.text.find("<|start|>assistant to=user<|message|>") == std::string::npos) {
                    // Muse-Glimmer thinking transition from self -> user
                } else {
                    res.hit_eos = true;
                    return false;
                }
            }
            std::string piece = tok.decode_token(t);
            res.text += piece;
            gen_n++;
            kv.push(t);
            spec.feed(t);
            sampler.push_token(t);
            double dt_now = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count());
            if (on_piece) on_piece(piece, gen_n, (double)gen_n / dt_now, spec.stats.accepted_toks);
            return true;
        };

        // DFlash-2 scratch host buffers & runtime settings
        std::vector<float> df_embed_blk;
        std::vector<int>   df_topk_ids;
        std::vector<float> df_topk_logits;
        std::vector<float> df_q_probs;
        const int df_sel_k = use_dflash ? std::max(1, dflash.cfg.selector_top_k) : 1;
        const int eff_block_size = use_dflash ? effective_dflash_block_size(gopt.draft_block_size) : METAL_MAX_B;
        const bool df_apply_emb_norm = (std::getenv("OROCHI_DFLASH_NORM_EMBED") != nullptr);
        const float df_lm_scale = use_dflash ? dflash.cfg.output_multiplier : 1.0f;
        const float df_lm_softcap = use_dflash ? dflash.cfg.final_logit_softcapping : 0.0f;
        if (use_dflash) {
            df_embed_blk.resize((size_t)METAL_MAX_B * (size_t)H);
            df_topk_ids.resize((size_t)METAL_MAX_B * (size_t)df_sel_k);
            df_topk_logits.resize((size_t)METAL_MAX_B * (size_t)df_sel_k);
            df_q_probs.resize((size_t)METAL_MAX_B * (size_t)df_sel_k);
        }

        while (gen_n < gopt.max_tokens && pos_cur < kv.max_ctx - METAL_MAX_B - 2 && !is_cancelled()) {
            if (pos_cur + METAL_MAX_B + 4 >= kv.alloc_ctx) {
                if (!kv.ensure_capacity(mctx, model, pos_cur + 4096)) break;
                fwd.sync_kv_compact_descs(model, kv);
            }

            // Hard thinking-budget guard: cleanly inject <|eom|><|start|>assistant to=user<|message|> at most once
            if (can_force_think_close && !forced_think_close && !think_close_ids.empty() &&
                gen_n >= eff_think_budget) {
                const bool still_in_think =
                    (res.text.find("<|start|>assistant to=user<|message|>") == std::string::npos &&
                     res.text.find("</think>") == std::string::npos &&
                     res.text.find("<channel|>") == std::string::npos);
                if (!still_in_think) {
                    forced_think_close = true;
                } else {
                    const size_t last_eom = res.text.rfind("<|eom|>");
                    const bool mid_natural_close =
                        (nxt == eom_id) ||
                        (last_eom != std::string::npos && (res.text.size() - last_eom) <= 40);
                    if (!mid_natural_close || gen_n >= eff_think_budget + 12) {
                        const int n_trans = (int)think_close_ids.size();
                        if (pos_cur + n_trans < kv.max_ctx - 2 && gen_n + n_trans < gopt.max_tokens) {
                            forced_think_close = true;
                            const int saved_cascade = fwd.active_cascade_pct;
                            fwd.active_cascade_pct = 100;
                            loop_guard.reset(base_rep_pen);
                            sampler.sync_loop_guard(loop_guard);

                            TargetDist last_trans_d{};
                            int off = 0;
                            while (off < n_trans) {
                                const int rem = n_trans - off;
                                const bool is_last_chunk = (rem <= METAL_MAX_B);
                                const int chunk = is_last_chunk ? rem : METAL_MAX_B;
                                if (is_last_chunk) {
                                    TargetDist chunk_dists[METAL_MAX_B];
                                    forward_batch_dists(think_close_ids.data() + off, chunk, pos_cur + off,
                                                        false, chunk_dists, is_greedy,
                                                        use_dflash ? &tap_spec : nullptr);
                                    last_trans_d = chunk_dists[chunk - 1];
                                } else {
                                    forward_batch_dists(think_close_ids.data() + off, chunk, pos_cur + off,
                                                        true, nullptr, false,
                                                        use_dflash ? &tap_spec : nullptr);
                                }
                                if (use_dflash) {
                                    append_tapped(chunk);
                                    if (pf_skipped_tap > 0) {
                                        dflash.set_cache_offset(dflash.cache_offset() + pf_skipped_tap);
                                        dflash_ctx_synced = dflash.cache_offset();
                                        pf_skipped_tap = 0;
                                    }
                                }
                                off += chunk;
                            }
                            fwd.active_cascade_pct = saved_cascade;

                            bool stopped = false;
                            for (int k = 0; k < n_trans; ++k) {
                                if (!emit_tok(think_close_ids[(size_t)k])) { stopped = true; break; }
                                pos_cur++;
                            }
                            if (stopped) break;

                            nxt = sampler.pick_token(last_trans_d, is_greedy);
                            continue;
                        }
                    }
                }
            }

            if (!emit_tok(nxt)) break;
            if (gen_n >= gopt.max_tokens) break;

            loop_guard.step(sampler.recent_toks, base_rep_pen);
            sampler.sync_loop_guard(loop_guard);

            if (use_dflash && !loop_guard.active()) {
                // Hybrid fast-path: if O(1) SAM finds a strong context match (>=8 tok, <0.01 ms),
                // verify SAM directly while still tapping target hidden states for DFlash-2!
                int sam_draft[METAL_MAX_B - 1];
                int sam_max = std::min(METAL_MAX_B - 1, std::min(gopt.max_tokens - gen_n, kv.max_ctx - pos_cur - 2));
                int sam_nd = (sam_max >= 8) ? spec.draft(sam_max, sam_draft, 6) : 0;
                if (sam_nd >= 8) {
                    int batch_in[METAL_MAX_B];
                    batch_in[0] = nxt;
                    for (int k = 0; k < sam_nd; ++k) batch_in[1 + k] = sam_draft[k];
                    TargetDist dists[METAL_MAX_B];
                    forward_batch_dists(batch_in, 1 + sam_nd, pos_cur, false, dists, is_greedy, &tap_spec);
                    pos_cur += 1;
                    int bonus_tok = 0;
                    int n_acc = MetalSpecDecoder::verify_lossless(
                        sam_draft, sam_nd, dists, is_greedy,
                        [&]() { return sampler.next_rand_u01(); },
                        bonus_tok);
                    spec.note_result(sam_nd, n_acc);
                    append_tapped(n_acc + 1);
                    bool stopped = false;
                    for (int k = 0; k < n_acc && gen_n < gopt.max_tokens; ++k) {
                        if (!emit_tok(sam_draft[k])) { stopped = true; break; }
                        pos_cur++;
                    }
                    if (stopped) break;
                    nxt = bonus_tok;
                    continue;
                }

                int bs = std::min(eff_block_size, std::min(dflash.cfg.block_size, std::min(METAL_MAX_B, gopt.max_tokens - gen_n + 1)));
                bs = std::min(bs, kv.max_ctx - pos_cur - 1);
                if (bs > 1) {
                    int nd = bs - 1;
                    // Build [nxt, mask_token_id, ..., mask_token_id] embeddings
                    model.lookup_embed_f32(nxt, df_embed_blk.data(), df_apply_emb_norm);
                    model.lookup_embed_f32(dflash.cfg.mask_token_id, df_embed_blk.data() + H, df_apply_emb_norm);
                    for (int k = 2; k < bs; ++k) {
                        std::memcpy(df_embed_blk.data() + (size_t)k * H, df_embed_blk.data() + H, (size_t)H * sizeof(float));
                    }

                    // 1+2. Single-CB Fused 5-layer DFlash-2 drafter + Shared Target LM Head Top-K!
                    auto t_df0 = std::chrono::steady_clock::now();
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [mctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        dflash.encode_ingest_and_run_draft(enc, df_embed_blk.data(),
                                                           pending_S > 0 ? pending_tap.data() : nullptr,
                                                           bs, pending_S);
                        fwd.encode_lm_head_topk(enc, mctx, model, dflash.buf_draft_hidden_out,
                                                nd, df_lm_scale, df_lm_softcap);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    dflash_ctx_synced = dflash.cache_offset();
                    pending_S = 0;
                    pending_tap.clear();
                    if (int trim_n = dflash.cache_offset() - pos_cur; trim_n > 0) {
                        dflash.trim_cache(trim_n);
                        dflash_ctx_synced = dflash.cache_offset();
                    }
                    auto t_df1 = std::chrono::steady_clock::now();

                    // Extract Top-K unary candidates per draft position from buf_lm_val / buf_lm_id
                    fwd.extract_lm_topk(nd, df_sel_k, df_topk_ids.data(), df_topk_logits.data());

                    // 3. CandidateSelector bilinear transition walk (<0.05 ms on CPU!)
                    int draft[METAL_MAX_B - 1];
                    dflash.select_tokens((const float*)dflash.buf_draft_hidden_out.contents,
                                         df_topk_ids.data(), df_topk_logits.data(),
                                         nxt, nd, is_greedy ? 0.0f : gopt.temp, sampler.rng_state,
                                         draft, is_greedy ? nullptr : df_q_probs.data());

                    // 3b. Coachwhip Prefix-Merged DraftTree (Unary Rescue + Margin-Ranked Top-2 + SAM inside B=16!)
                    static const bool disable_tree = (std::getenv("OROCHI_NO_TREE") != nullptr);
                    DraftTreeSpec tree;
                    if (!disable_tree && is_greedy) {
                        int sam_hint[METAL_MAX_B - 1];
                        int sam_h_nd = (nd >= 4) ? spec.draft(nd, sam_hint, 4) : 0;
                        auto next_tok_fn = [&](int pos, int prev_tok) -> int {
                            if (pos < 0 || pos >= nd) return -1;
                            return dflash.select_next_token(pos, prev_tok, df_topk_ids.data(), df_topk_logits.data());
                        };
                        tree = build_dflash_tree(nxt, nd, df_sel_k, draft,
                                                 df_topk_ids.data(), df_topk_logits.data(),
                                                 (sam_h_nd >= 4) ? sam_hint : nullptr,
                                                 (sam_h_nd >= 4) ? sam_h_nd : 0,
                                                 bs, next_tok_fn);
                    } else {
                        tree.init(nxt, bs);
                        tree.insert_chain(draft, nd, DraftNodeSource::Primary);
                    }
                    const bool use_tree_mask = !tree.is_linear_chain();
                    TreeSpecPC tree_pc{};
                    tree_pc.enabled = use_tree_mask ? 1u : 0u;
                    for (int i = 0; i < tree.n_nodes; ++i) {
                        tree_pc.depth[i]    = tree.depth[i];
                        tree_pc.anc_mask[i] = tree.anc_mask[i];
                    }
                    auto t_df2 = std::chrono::steady_clock::now();

                    // 4. Parallel Metal 4 B=tree.n_nodes Target Verification WITH hidden-state tap & DraftTree mask!
                    const int step_pos0 = pos_cur;
                    TargetDist dists[METAL_MAX_B];
                    forward_batch_dists(tree.tokens, tree.n_nodes, step_pos0, false, dists, is_greedy,
                                        &tap_spec, use_tree_mask ? &tree_pc : nullptr);
                    auto t_df3 = std::chrono::steady_clock::now();
                    pos_cur += 1; // root nxt committed

                    // 5. 100% Lossless Verification (Coachwhip DraftTree Greedy or Exact Leviathan Rejection Sampling)
                    int n_acc = 0;
                    int bonus_tok = 0;
                    int accepted_nodes[METAL_MAX_B];
                    int accepted_toks[METAL_MAX_B];
                    accepted_nodes[0] = 0;
                    if (is_greedy) {
                        n_acc = verify_tree_greedy(tree, dists, accepted_nodes, accepted_toks, bonus_tok);
                        if (use_tree_mask && n_acc > 0) {
                            compact_tree_kv(step_pos0, accepted_nodes, n_acc + 1);
                        }
                    } else {
                        n_acc = sampler.verify_dflash_stochastic(
                            draft, nd, df_sel_k, df_topk_ids.data(), df_q_probs.data(),
                            dists, accepted_nodes, accepted_toks, bonus_tok);
                    }

                    spec.note_result(tree.n_nodes - 1, n_acc);
                    if (std::getenv("OROCHI_DFLASH_DEBUG")) {
                        double ms_df_lm = std::chrono::duration<double, std::milli>(t_df1 - t_df0).count();
                        double ms_sel   = std::chrono::duration<double, std::milli>(t_df2 - t_df1).count();
                        double ms_vr    = std::chrono::duration<double, std::milli>(t_df3 - t_df2).count();
                        std::fprintf(stderr, "\n[df step %d] df+lm=%.1fms sel=%.1fms ver=%.1fms acc=%d/%d (tree=%d depth=%d)\n",
                                     spec.stats.draft_calls, ms_df_lm, ms_sel, ms_vr, n_acc, tree.n_nodes - 1,
                                     use_tree_mask ? 1 : 0, tree.max_depth());
                    }

                    // Save ONLY accepted (n_acc + 1) target tapped hidden states along the winning tree path!
                    int n_keep_tap = n_acc + 1;
                    pending_tap.resize((size_t)n_keep_tap * tap_stride);
                    const float* tap_src = (const float*)buf_tap.contents;
                    for (int k = 0; k < n_keep_tap; ++k) {
                        std::memcpy(pending_tap.data() + (size_t)k * tap_stride,
                                    tap_src + (size_t)accepted_nodes[k] * tap_stride,
                                    tap_stride * sizeof(float));
                    }
                    pending_S = n_keep_tap;

                    bool stopped = false;
                    for (int k = 0; k < n_acc && gen_n < gopt.max_tokens; ++k) {
                        if (!emit_tok(accepted_toks[k])) { stopped = true; break; }
                        pos_cur++;
                    }
                    if (stopped) break;
                    nxt = bonus_tok;
                    continue;
                }
            }

            int draft[METAL_MAX_B - 1];
            int max_d = std::min(METAL_MAX_B - 1, gopt.max_tokens - gen_n);
            const int sam_min_n    = (fwd.active_cascade_pct < 100) ? 6 : 3;
            const int sam_min_nd   = (fwd.active_cascade_pct < 100) ? 6 : 1;
            const int sam_reset_th = (fwd.active_cascade_pct < 100) ? 5 : 1;
            int nd = (gopt.enable_spec && !use_dflash && !loop_guard.active() && max_d >= sam_min_nd)
                   ? spec.draft(max_d, draft, sam_min_n)
                   : 0;

            if (nd >= sam_min_nd && pos_cur + nd + 1 < kv.max_ctx) {
                int batch_in[METAL_MAX_B];
                batch_in[0] = nxt;
                for (int k = 0; k < nd; ++k) batch_in[1 + k] = draft[k];

                TargetDist dists[METAL_MAX_B];
                forward_batch_dists(batch_in, 1 + nd, pos_cur, false, dists, is_greedy);
                pos_cur += 1;

                int bonus_tok = 0;
                int n_acc = MetalSpecDecoder::verify_lossless(
                    draft, nd, dists, is_greedy,
                    [&]() { return sampler.next_rand_u01(); },
                    bonus_tok);

                spec.note_result(nd, n_acc, sam_reset_th);

                bool stopped = false;
                for (int k = 0; k < n_acc && gen_n < gopt.max_tokens; ++k) {
                    if (!emit_tok(draft[k])) { stopped = true; break; }
                    pos_cur++;
                }
                if (stopped) break;
                nxt = bonus_tok;
            } else {
                static const float conf_margin_thresh = []() -> float {
                    if (const char* s = std::getenv("OROCHI_CONF_MARGIN")) return std::strtof(s, nullptr);
                    return 1.2f; // Low-margin fork tokens re-verified at Dense 100% (capped at <=12.5%)
                }();
                int step_pos = pos_cur++;
                TargetDist d1{};
                forward_batch_dists(&nxt, 1, step_pos, false, &d1, is_greedy,
                                    use_dflash ? &tap_spec : nullptr);
                if (fwd.active_cascade_pct < 100 && !use_dflash && conf_margin_thresh > 0.0f &&
                    d1.top1_margin < conf_margin_thresh && (conf_fb_n * 8 <= gen_n + 16)) {
                    int saved_pct = fwd.active_cascade_pct;
                    fwd.active_cascade_pct = 100;
                    forward_batch_dists(&nxt, 1, step_pos, false, &d1, is_greedy, nullptr);
                    fwd.active_cascade_pct = saved_pct;
                    conf_fb_n++;
                }
                if (use_dflash) append_tapped(1);
                nxt = sampler.pick_token(d1, is_greedy);
            }
        }

        fwd.active_cascade_pct = 100;
        double dt_dec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count());
        res.gen_toks       = gen_n;
        res.dec_tps        = (double)gen_n / dt_dec;
        res.ctx_used       = pos_cur;
        res.cancelled      = is_cancelled();
        res.conf_fallbacks = conf_fb_n;
        spec.stats.total_gen_toks = gen_n;
        spec.stats.end_to_end_tps = res.dec_tps;
        res.spec = spec.stats;
        return res;
    }
};

} // namespace orochi_metal
