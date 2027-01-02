#pragma once
// cpu_dflash_drafter.hpp — Pure-CPU Level-7 GoF `ISpecDrafter` for DFlash2 Block-Diffusion
//
// Targets: `dflash-Qwen4-35B-A3B-Q8_0.gguf` (400.7 MiB weights, 81 tensors, 5 layers,
//          H=2048, I=6144, 16Q/2KV, hd=128, causal SWA-2048, dynamic depthwise conv k=2/g=16,
//          rank-256 top-16 pairwise transition selector lattice).
//
// Architectural Properties (ARCHITECTURE.md Level 7):
//   - Depends ONLY on Level 0-6 headers (zero Vulkan, zero std::getenv, -fno-rtti safe).
//   - Zero duplicate token_embd (515 MiB) or lm_head output.weight (515 MiB): shares trunk's
//     `lookup_embed_vec()` and `project_lm_head_batch()` via IoC with zero raw GGUF coupling.
//   - Zero-copy mmap of all DFlash2 weight matrices via `MatrixView` + `cpu_gemm_batch_multi`
//     on `trunk->thread_pool()` (supports Q8_0, Q4_K, BF16, F16, F32 seamlessly).
//   - Isolated per-slot `DFlashSlotState : ISpecSlotState` holding rotating FP16 SWA-2048 KV
//     cache (~10.0 MiB/slot) for automatic `--slots 2..4` multi-user & passivation support,
//     plus true batched `sync_verified_batch()` and `draft_greedy_batch()` (reads DFlash2 +
//     LM-head weights ONCE across all concurrent slots!).
//   - 100% lossless greedy & stochastic Leviathan rejection sampling support.

#include "cpu_kv_kernels.hpp"
#include "cpu_kv_tier.hpp"
#include "cpu_moe_engine.hpp"
#include "cpu_moe_kernels.hpp"
#include "cpu_pool.hpp"
#include "cpu_spec_drafter.hpp"
#include "cpu_spec_slot_state.hpp"
#include "cpu_trunk_tap.hpp"
#include "os_io_compat.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

// ============================================================================
// 1. DFlash2 Configuration & Per-Slot Opaque State (`ISpecSlotState`)
// ============================================================================
struct CpuDFlashConfig {
    std::string architecture       = "dflash";
    std::string model_name;
    std::string target_feature_tap = "attn_input"; // Default when omitted in GGUF

    int   n_layer          = 5;
    int   context_length   = 1048576;
    int   n_embd           = 2048;
    int   n_ff             = 6144;
    int   n_head           = 16;
    int   n_head_kv        = 2;
    int   head_dim         = 128;
    float rms_eps          = 1e-6f;
    int   sliding_window   = 2048;
    bool  is_causal        = true;
    int   rope_dim         = 128;
    float rope_freq_base   = 10000000.0f;

    int   block_size       = 8;
    int   conv_kernel_size = 2;
    int   conv_group_size  = 16;
    int   selector_rank    = 256;
    int   selector_top_k   = 16;
    float logit_scale      = 1.0f;
    int   mask_token_id    = 248077;
    int   vocab_size       = 248320;

    std::vector<int>     target_layers          = {20, 24, 28, 32, 36};
    std::vector<uint8_t> sliding_window_pattern = {1, 1, 1, 1, 1};

    int  n_tap()         const { return static_cast<int>(target_layers.size()); }
    int  q_dim()         const { return n_head * head_dim; }
    int  kv_dim()        const { return n_head_kv * head_dim; }
    int  n_conv_groups() const { return (conv_group_size > 0) ? (n_embd / conv_group_size) : 0; }
    int  conv_dyn_dim()  const { return has_conv() ? (2 * conv_kernel_size * n_conv_groups()) : 0; }
    bool has_conv()      const { return conv_kernel_size > 0 && conv_group_size > 0; }
    bool has_selector()  const { return selector_rank > 0 && selector_top_k > 0; }
    bool layer_sliding(int l) const {
        if (sliding_window <= 0) return false;
        if (l >= 0 && l < static_cast<int>(sliding_window_pattern.size())) {
            return sliding_window_pattern[static_cast<size_t>(l)] != 0;
        }
        return true;
    }
};

struct DFlashSlotState final : public ISpecSlotState {
    // Rotating FP16 SWA KV cache: [n_layer][n_head_kv][kv_max_slots][head_dim]
    std::vector<uint16_t> kv_k;
    std::vector<uint16_t> kv_v;
    int n_layer      = 0;
    int n_head_kv    = 0;
    int head_dim     = 0;
    int kv_max_slots = 2048;
    int ctx_pos      = 0; // Total target tokens committed so far (next draft block starts at ctx_pos)
    int ctx_len      = 0; // Valid entries currently resident in ring buffer (<= kv_max_slots)

    void init(int nl, int nkv, int hd, int max_slots) {
        n_layer      = std::max(0, nl);
        n_head_kv    = std::max(0, nkv);
        head_dim     = std::max(0, hd);
        kv_max_slots = std::max(1, max_slots);
        const size_t elems = static_cast<size_t>(n_layer) * static_cast<size_t>(n_head_kv) *
                             static_cast<size_t>(kv_max_slots) * static_cast<size_t>(head_dim);
        kv_k.assign(elems, 0u);
        kv_v.assign(elems, 0u);
        ctx_pos = 0;
        ctx_len = 0;
    }

    void reset() override {
        std::fill(kv_k.begin(), kv_k.end(), 0u);
        std::fill(kv_v.begin(), kv_v.end(), 0u);
        ctx_pos = 0;
        ctx_len = 0;
    }

    KvTierStats kv_stats() const override {
        KvTierStats st{};
        const uint64_t bytes = (static_cast<uint64_t>(kv_k.size()) + static_cast<uint64_t>(kv_v.size())) * sizeof(uint16_t);
        st.actual_bytes     = bytes;
        st.fp16_equiv_bytes = bytes;
        st.hot_tokens       = static_cast<uint64_t>(ctx_len);
        st.total_tokens     = static_cast<uint64_t>(ctx_len);
        return st;
    }

    inline size_t slot_offset(int l, int kh, int ring_slot) const {
        return (((static_cast<size_t>(l) * static_cast<size_t>(n_head_kv) + static_cast<size_t>(kh)) *
                 static_cast<size_t>(kv_max_slots) + static_cast<size_t>(ring_slot)) *
                static_cast<size_t>(head_dim));
    }
};

// ============================================================================
// 2. CpuDFlashDrafter — Level-7 Concrete `ISpecDrafter` Strategy
// ============================================================================
class CpuDFlashDrafter final : public ISpecDrafter {
public:
    static constexpr int MAX_BLOCK_SIZE = 32;
    static constexpr int MAX_TOP_K      = 64;
    static constexpr int FC_CHUNK_TOKS  = 64;

    CpuDFlashDrafter() = default;
    explicit CpuDFlashDrafter(CpuMoeEngine* trunk) : trunk_(trunk) {}
    ~CpuDFlashDrafter() override { unload(); }

    CpuDFlashDrafter(const CpuDFlashDrafter&) = delete;
    CpuDFlashDrafter& operator=(const CpuDFlashDrafter&) = delete;

    // Static GGUF binary probe (ZERO filename heuristics, zero payload reads).
    // Returns true iff `gguf_path` is a valid GGUF v2/v3 file with `general.architecture == "dflash"`.
    static bool is_dflash_gguf(const std::string& gguf_path) {
        if (gguf_path.empty()) return false;
        const int fd = orochi::os_io::open_ro(gguf_path.c_str());
        if (fd < 0) return false;
        uint64_t fsz64 = 0;
        if (!orochi::os_io::fstat_size(fd, fsz64) || fsz64 < 24ULL) {
            orochi::os_io::close_fd(fd);
            return false;
        }
        const size_t fsz = static_cast<size_t>(fsz64);
        const uint8_t* mp = orochi::os_io::mmap_ro(fd, fsz);
        if (!mp) {
            orochi::os_io::close_fd(fd);
            return false;
        }
        const bool is_df = probe_dflash_mmap(mp, fsz);
        orochi::os_io::munmap_ro(mp, fsz);
        orochi::os_io::close_fd(fd);
        return is_df;
    }

    // Bind (or rebind) the target trunk engine for shared embeddings, LM head, and CpuPool.
    void bind_trunk(CpuMoeEngine* trunk) {
        trunk_ = trunk;
        if (loaded_ && trunk_ && trunk_->is_loaded()) {
            if (trunk_->vocab_size() > 0 && cfg_.vocab_size <= 0) {
                cfg_.vocab_size = trunk_->vocab_size();
            }
            refresh_mask_embedding();
        }
    }

    // Load a DFlash2 GGUF v2/v3 drafter artifact via zero-copy mmap.
    bool load(const std::string& gguf_path, std::string* err_out = nullptr) {
        unload();
        auto fail = [&](const std::string& msg) -> bool {
            if (err_out) *err_out = msg;
            unload();
            return false;
        };

        fd_ = orochi::os_io::open_ro(gguf_path.c_str());
        if (fd_ < 0) return fail("Cannot open DFlash2 GGUF: " + gguf_path);

        uint64_t fsz64 = 0;
        if (!orochi::os_io::fstat_size(fd_, fsz64) || fsz64 < 64ULL) {
            return fail("Invalid DFlash2 GGUF size: " + gguf_path);
        }
        mmap_size_ = static_cast<size_t>(fsz64);
        mmap_base_ = orochi::os_io::mmap_ro(fd_, mmap_size_);
        if (!mmap_base_) return fail("mmap failed for DFlash2 GGUF: " + gguf_path);

        std::string parse_err;
        if (!parse_gguf_and_bind(parse_err)) {
            return fail(parse_err);
        }

        if (trunk_ && trunk_->is_loaded()) {
            if (cfg_.n_embd != trunk_->config().n_embd) {
                return fail("DFlash2 n_embd=" + std::to_string(cfg_.n_embd) +
                            " != trunk n_embd=" + std::to_string(trunk_->config().n_embd));
            }
            for (int lid : cfg_.target_layers) {
                if (lid < 0 || lid >= trunk_->config().n_layer) {
                    return fail("DFlash2 target_layer=" + std::to_string(lid) +
                                " out of trunk range [0.." + std::to_string(trunk_->config().n_layer) + ")");
                }
            }
            if (trunk_->vocab_size() > 0) {
                if (cfg_.vocab_size <= 0 ||
                    (w_sel_pred_.valid() && w_sel_pred_.N < trunk_->vocab_size())) {
                    // Keep selector N if smaller, otherwise adopt trunk vocab
                    if (cfg_.vocab_size <= 0) cfg_.vocab_size = trunk_->vocab_size();
                }
            }
        }

        // Precompute RoPE inverse frequencies once at load time
        const int rdim = (cfg_.rope_dim > 0) ? std::min(cfg_.rope_dim, cfg_.head_dim) : cfg_.head_dim;
        const int half = std::max(1, rdim >> 1);
        rope_inv_freq_.resize(static_cast<size_t>(half));
        for (int d = 0; d < half; ++d) {
            rope_inv_freq_[static_cast<size_t>(d)] =
                std::pow(cfg_.rope_freq_base, -2.0f * static_cast<float>(d) / static_cast<float>(rdim));
        }

        kv_max_slots_ = (cfg_.sliding_window > 0) ? cfg_.sliding_window : 2048;
        default_slot_.init(cfg_.n_layer, cfg_.n_head_kv, cfg_.head_dim, kv_max_slots_);
        mask_embd_.assign(static_cast<size_t>(cfg_.n_embd), 0.0f);
        refresh_mask_embedding();

        loaded_ = true;
        return true;
    }

    void unload() {
        if (mmap_base_) {
            orochi::os_io::munmap_ro(mmap_base_, mmap_size_);
            mmap_base_ = nullptr;
            mmap_size_ = 0;
        }
        if (fd_ >= 0) {
            orochi::os_io::close_fd(fd_);
            fd_ = -1;
        }
        cfg_ = CpuDFlashConfig{};
        layers_.clear();
        enc_output_norm_.clear();
        output_norm_.clear();
        mask_embd_.clear();
        rope_inv_freq_.clear();
        w_fc_ = MatrixView{};
        w_sel_hidden_ = MatrixView{};
        w_sel_pred_ = MatrixView{};
        w_sel_succ_ = MatrixView{};
        default_slot_ = DFlashSlotState{};
        tensor_count_ = 0;
        loaded_ = false;
    }

    // ------------------------------------------------------------------------
    // Inspection Accessors
    // ------------------------------------------------------------------------
    bool                   is_loaded()    const { return loaded_; }
    const CpuDFlashConfig& config()       const { return cfg_; }
    size_t                 tensor_count() const { return tensor_count_; }
    size_t                 file_bytes()   const { return mmap_size_; }

    // ------------------------------------------------------------------------
    // `ISpecDrafter` Contract
    // ------------------------------------------------------------------------
    const char* mode_name() const override { return "dflash"; }

    bool is_neural_drafter() const override { return true; }

    int max_k_cap() const override { return std::max(1, cfg_.block_size - 1); }

    TrunkTapSpec required_trunk_taps() const override {
        TrunkTapSpec spec;
        if (!loaded_) return spec;
        spec.aux_layer_ids        = cfg_.target_layers;
        spec.capture_attn_input   = (cfg_.target_feature_tap != "post_blk");
        spec.capture_final_normed = false;
        spec.capture_final_raw    = false;
        return spec;
    }

    std::unique_ptr<ISpecSlotState> create_slot_state() const override {
        auto st = std::make_unique<DFlashSlotState>();
        if (loaded_) {
            st->init(cfg_.n_layer, cfg_.n_head_kv, cfg_.head_dim, kv_max_slots_);
        }
        return st;
    }

    void prepare_prefill(ISpecSlotState* slot_state,
                         const TrunkTapView& taps,
                         const int32_t* tokens,
                         int pos0,
                         int n_tokens) override {
        (void)tokens;
        if (!loaded_ || !trunk_ || n_tokens <= 0 || taps.n_tokens <= 0 || taps.n_embd != cfg_.n_embd) {
            return;
        }
        DFlashSlotState* st = resolve_slot(slot_state);
        ensure_slot_initialized(*st);

        if (pos0 <= 0) {
            st->reset();
        } else if (pos0 < st->ctx_pos) {
            rollback_slot_internal(*st, pos0);
        }

        const int n_commit = std::min(n_tokens, taps.n_tokens);
        commit_taps_to_slot(*st, taps, n_commit);
    }

    void sync_verified(ISpecSlotState* slot_state,
                       const TrunkTapView& taps,
                       int32_t anchor_tok,
                       int anchor_pos,
                       const int32_t* accepted_toks,
                       int n_accepted) override {
        (void)anchor_tok;
        (void)accepted_toks;
        if (!loaded_ || !trunk_ || taps.n_tokens <= 0 || taps.n_embd != cfg_.n_embd) return;

        DFlashSlotState* st = resolve_slot(slot_state);
        ensure_slot_initialized(*st);

        if (anchor_pos <= 0 && st->ctx_pos > 0) {
            st->reset();
        } else if (anchor_pos < st->ctx_pos) {
            rollback_slot_internal(*st, anchor_pos);
        }

        const int n_commit = std::min(1 + std::max(0, n_accepted), taps.n_tokens);
        commit_taps_to_slot(*st, taps, n_commit);
    }

    void sync_verified_batch(ISpecSlotState* const* slot_states,
                             const TrunkTapView* taps,
                             const int32_t* anchor_toks,
                             const int* anchor_pos,
                             const int32_t* const* accepted_toks,
                             const int* n_accepted,
                             int B) override {
        if (!loaded_ || !trunk_ || !slot_states || !taps || !anchor_toks || !anchor_pos || !n_accepted || B <= 0) {
            return;
        }
        if (B == 1) {
            sync_verified(slot_states[0], taps[0], anchor_toks[0], anchor_pos[0],
                          accepted_toks ? accepted_toks[0] : nullptr, n_accepted[0]);
            return;
        }

        // Gather non-empty slots and guard against aliased slot_state pointers
        std::vector<int> valid_b;
        std::vector<DFlashSlotState*> valid_st;
        std::vector<int> valid_n;
        valid_b.reserve(static_cast<size_t>(B));
        valid_st.reserve(static_cast<size_t>(B));
        valid_n.reserve(static_cast<size_t>(B));

        bool has_alias = false;
        int total_toks = 0;
        for (int b = 0; b < B; ++b) {
            if (taps[b].n_tokens <= 0 || taps[b].n_embd != cfg_.n_embd) continue;
            DFlashSlotState* st = resolve_slot(slot_states[b]);
            for (const DFlashSlotState* prev : valid_st) {
                if (prev == st) { has_alias = true; break; }
            }
            if (has_alias) break;
            const int nc = std::min(1 + std::max(0, n_accepted[b]), taps[b].n_tokens);
            if (nc <= 0) continue;
            valid_b.push_back(b);
            valid_st.push_back(st);
            valid_n.push_back(nc);
            total_toks += nc;
        }
        if (has_alias || valid_b.size() <= 1 || total_toks <= 0) {
            for (int b = 0; b < B; ++b) {
                sync_verified(slot_states[b], taps[b], anchor_toks[b], anchor_pos[b],
                              accepted_toks ? accepted_toks[b] : nullptr, n_accepted[b]);
            }
            return;
        }

        const int H       = cfg_.n_embd;
        const int L       = cfg_.n_layer;
        const int n_kv    = cfg_.n_head_kv;
        const int hd      = cfg_.head_dim;
        const int kv_dim  = cfg_.kv_dim();
        const int cat_dim = cfg_.n_tap() * H;
        CpuPool& pool     = trunk_->thread_pool();

        // Rollback/prepare each slot and pack concatenated tap features [total_toks, cat_dim]
        std::vector<int> slot_pos0(valid_b.size(), 0);
        sc_.fc_in.resize(static_cast<size_t>(total_toks) * static_cast<size_t>(cat_dim));
        int cursor = 0;
        for (size_t i = 0; i < valid_b.size(); ++i) {
            const int b = valid_b[i];
            DFlashSlotState* st = valid_st[i];
            ensure_slot_initialized(*st);
            if (anchor_pos[b] <= 0 && st->ctx_pos > 0) {
                st->reset();
            } else if (anchor_pos[b] < st->ctx_pos) {
                rollback_slot_internal(*st, anchor_pos[b]);
            }
            slot_pos0[i] = st->ctx_pos;
            const int nc = valid_n[i];
            if (!pack_tap_features(taps[b], 0, nc,
                                   sc_.fc_in.data() + static_cast<size_t>(cursor) * static_cast<size_t>(cat_dim))) {
                // Fallback to serial if a slot's taps are incomplete
                for (int bb = 0; bb < B; ++bb) {
                    sync_verified(slot_states[bb], taps[bb], anchor_toks[bb], anchor_pos[bb],
                                  accepted_toks ? accepted_toks[bb] : nullptr, n_accepted[bb]);
                }
                return;
            }
            cursor += nc;
        }

        // Single batched fc + enc_output_norm across all slots
        sc_.fc_out.resize(static_cast<size_t>(total_toks) * static_cast<size_t>(H));
        sc_.h_ctx.resize(static_cast<size_t>(total_toks) * static_cast<size_t>(H));
        sc_.k_ctx.resize(static_cast<size_t>(total_toks) * static_cast<size_t>(kv_dim));
        sc_.v_ctx.resize(static_cast<size_t>(total_toks) * static_cast<size_t>(kv_dim));
        ensure_xq(sc_.xq_a, sc_.xptrs_a, total_toks);
        sc_.yptrs_a.resize(static_cast<size_t>(total_toks));
        sc_.yptrs_b.resize(static_cast<size_t>(total_toks));

        for (int t = 0; t < total_toks; ++t) {
            sc_.xq_a[static_cast<size_t>(t)].prepare(
                sc_.fc_in.data() + static_cast<size_t>(t) * static_cast<size_t>(cat_dim), cat_dim);
            sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
            sc_.yptrs_a[static_cast<size_t>(t)] = sc_.fc_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
        }
        cpu_gemm_batch(pool, w_fc_, sc_.xptrs_a.data(), total_toks, sc_.yptrs_a.data(), false, 1.0f);

        for (int t = 0; t < total_toks; ++t) {
            float* dst = sc_.h_ctx.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            rmsnorm_f32(sc_.fc_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                        enc_output_norm_.data(), H, cfg_.rms_eps, dst);
            sc_.xq_a[static_cast<size_t>(t)].prepare(dst, H);
            sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
            sc_.yptrs_a[static_cast<size_t>(t)] = sc_.k_ctx.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
            sc_.yptrs_b[static_cast<size_t>(t)] = sc_.v_ctx.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
        }

        // Single batched K/V projection per layer across all slots, then scatter to each slot's ring
        for (int l = 0; l < L; ++l) {
            const auto& LW = layers_[static_cast<size_t>(l)];
            MultiGemmJob jobs[2] = {
                { &LW.wk, sc_.yptrs_a.data() },
                { &LW.wv, sc_.yptrs_b.data() },
            };
            cpu_gemm_batch_multi(pool, jobs, 2, sc_.xptrs_a.data(), total_toks);

            int cur = 0;
            for (size_t i = 0; i < valid_b.size(); ++i) {
                DFlashSlotState* st = valid_st[i];
                const int nc = valid_n[i];
                const int p0 = slot_pos0[i];
                for (int j = 0; j < nc; ++j) {
                    const int t   = cur + j;
                    const int pos = p0 + j;
                    const int ring_slot = pos % st->kv_max_slots;
                    for (int kh = 0; kh < n_kv; ++kh) {
                        float* kp = sc_.k_ctx.data() + static_cast<size_t>(t * n_kv + kh) * static_cast<size_t>(hd);
                        const float* vp = sc_.v_ctx.data() + static_cast<size_t>(t * n_kv + kh) * static_cast<size_t>(hd);
                        rmsnorm_f32(kp, LW.k_norm.data(), hd, cfg_.rms_eps, kp);
                        apply_neox_rope(kp, pos);
                        const size_t doff = st->slot_offset(l, kh, ring_slot);
                        kv_f32_to_fp16_vec(kp, hd, st->kv_k.data() + doff);
                        kv_f32_to_fp16_vec(vp, hd, st->kv_v.data() + doff);
                    }
                }
                cur += nc;
            }
        }

        for (size_t i = 0; i < valid_b.size(); ++i) {
            DFlashSlotState* st = valid_st[i];
            st->ctx_pos += valid_n[i];
            st->ctx_len = std::min(st->kv_max_slots, st->ctx_len + valid_n[i]);
        }
    }

    bool draft_greedy(ISpecSlotState* slot_state,
                      const SpecDraftRequest& req,
                      DraftResult& out) override {
        out = DraftResult{};
        if (!loaded_ || !trunk_ || !trunk_->is_loaded() || req.anchor_token < 0) return false;
        const int B = std::min(cfg_.block_size, std::min(MAX_BLOCK_SIZE, std::max(1, req.max_k) + 1));
        if (B <= 1) return false;

        DFlashSlotState* st = resolve_slot(slot_state);
        ensure_slot_initialized(*st);

        const auto t0 = std::chrono::steady_clock::now();
        run_single_slot_draft(*st, req.anchor_token, B,
                              /*temperature=*/0.0f, /*top_p=*/1.0f, /*top_k=*/0,
                              nullptr, out, /*emit_distributions=*/false);
        const auto t1 = std::chrono::steady_clock::now();
        out.draft_ms      = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.from_external = !out.tokens.empty();
        return !out.tokens.empty();
    }

    void draft_greedy_batch(ISpecSlotState* const* slot_states,
                            const SpecDraftRequest* reqs,
                            int B_slots,
                            DraftResult* outs) override {
        if (!loaded_ || !trunk_ || !trunk_->is_loaded() || !slot_states || !reqs || !outs || B_slots <= 0) {
            return;
        }
        if (B_slots == 1) {
            draft_greedy(slot_states[0], reqs[0], outs[0]);
            return;
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int> valid_idx;
        std::vector<DFlashSlotState*> valid_st;
        std::vector<int> blk_sizes;
        std::vector<int> blk_offs;
        valid_idx.reserve(static_cast<size_t>(B_slots));
        valid_st.reserve(static_cast<size_t>(B_slots));
        blk_sizes.reserve(static_cast<size_t>(B_slots));
        blk_offs.reserve(static_cast<size_t>(B_slots));

        int N_tot = 0;
        int N_pos_tot = 0;
        for (int s = 0; s < B_slots; ++s) {
            outs[s] = DraftResult{};
            if (reqs[s].anchor_token < 0) continue;
            const int B = std::min(cfg_.block_size, std::min(MAX_BLOCK_SIZE, std::max(1, reqs[s].max_k) + 1));
            if (B <= 1) continue;
            DFlashSlotState* st = resolve_slot(slot_states[s]);
            ensure_slot_initialized(*st);
            valid_idx.push_back(s);
            valid_st.push_back(st);
            blk_sizes.push_back(B);
            blk_offs.push_back(N_tot);
            N_tot += B;
            N_pos_tot += (B - 1);
        }
        if (valid_idx.empty()) return;
        if (valid_idx.size() == 1) {
            const int s = valid_idx[0];
            draft_greedy(slot_states[s], reqs[s], outs[s]);
            return;
        }

        const int n_slots = static_cast<int>(valid_idx.size());
        const int H       = cfg_.n_embd;
        const int V       = effective_vocab_size();
        const int K       = std::min(std::max(1, cfg_.selector_top_k), std::min(MAX_TOP_K, V));
        const int R       = cfg_.selector_rank;
        CpuPool& pool     = trunk_->thread_pool();

        // 1. Build packed input embeddings [N_tot, H] = concat_s [anchor_s, MASK, ..., MASK]
        sc_.X.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(H));
        for (int i = 0; i < n_slots; ++i) {
            const int s   = valid_idx[static_cast<size_t>(i)];
            const int B   = blk_sizes[static_cast<size_t>(i)];
            const int off = blk_offs[static_cast<size_t>(i)];
            trunk_->lookup_embed_vec(reqs[s].anchor_token,
                                     sc_.X.data() + static_cast<size_t>(off) * static_cast<size_t>(H));
            for (int b = 1; b < B; ++b) {
                std::memcpy(sc_.X.data() + static_cast<size_t>(off + b) * static_cast<size_t>(H),
                            mask_embd_.data(), static_cast<size_t>(H) * sizeof(float));
            }
        }

        // 2. Run ALL L DFlash2 layers in ONE shared weight pass across all slots!
        run_dflash_layers_packed(valid_st.data(), blk_offs.data(), blk_sizes.data(), n_slots, N_tot);

        // 3. Final output_norm on positions 1..B-1 of each slot -> H_dec [N_pos_tot, H]
        sc_.H_dec.resize(static_cast<size_t>(N_pos_tot) * static_cast<size_t>(H));
        std::vector<int> pos_offs(static_cast<size_t>(n_slots), 0);
        int pcur = 0;
        for (int i = 0; i < n_slots; ++i) {
            pos_offs[static_cast<size_t>(i)] = pcur;
            const int B   = blk_sizes[static_cast<size_t>(i)];
            const int off = blk_offs[static_cast<size_t>(i)];
            for (int p = 0; p < B - 1; ++p) {
                rmsnorm_f32(sc_.X.data() + static_cast<size_t>(off + p + 1) * static_cast<size_t>(H),
                            output_norm_.data(), H, cfg_.rms_eps,
                            sc_.H_dec.data() + static_cast<size_t>(pcur + p) * static_cast<size_t>(H));
            }
            pcur += (B - 1);
        }

        // 4. Shared LM head projection across ALL N_pos_tot positions in ONE weight pass!
        sc_.logits.resize(static_cast<size_t>(N_pos_tot) * static_cast<size_t>(V));
        trunk_->project_lm_head_batch(sc_.H_dec.data(), N_pos_tot, sc_.logits.data());

        // 5. Parallel Top-K across all N_pos_tot positions
        sc_.top_ids.resize(static_cast<size_t>(N_pos_tot) * static_cast<size_t>(K));
        sc_.top_vals.resize(static_cast<size_t>(N_pos_tot) * static_cast<size_t>(K));
        if (pool.n_threads > 1 && N_pos_tot >= 2) {
            pool.run([&](int tid, int nt) {
                for (int p = tid; p < N_pos_tot; p += nt) {
                    compute_topk(sc_.logits.data() + static_cast<size_t>(p) * static_cast<size_t>(V),
                                 V, K, cfg_.logit_scale,
                                 sc_.top_ids.data() + static_cast<size_t>(p) * static_cast<size_t>(K),
                                 sc_.top_vals.data() + static_cast<size_t>(p) * static_cast<size_t>(K));
                }
            });
        } else {
            for (int p = 0; p < N_pos_tot; ++p) {
                compute_topk(sc_.logits.data() + static_cast<size_t>(p) * static_cast<size_t>(V),
                             V, K, cfg_.logit_scale,
                             sc_.top_ids.data() + static_cast<size_t>(p) * static_cast<size_t>(K),
                             sc_.top_vals.data() + static_cast<size_t>(p) * static_cast<size_t>(K));
            }
        }

        // 6. Batched selector_hidden projection G = W_sel_hidden @ H_dec [N_pos_tot, R]
        const bool use_sel = cfg_.has_selector() && w_sel_hidden_.valid() && w_sel_pred_.valid() && w_sel_succ_.valid();
        if (use_sel) {
            sc_.sel_g.resize(static_cast<size_t>(N_pos_tot) * static_cast<size_t>(R));
            ensure_xq(sc_.xq_a, sc_.xptrs_a, N_pos_tot);
            sc_.yptrs_a.resize(static_cast<size_t>(N_pos_tot));
            for (int p = 0; p < N_pos_tot; ++p) {
                sc_.xq_a[static_cast<size_t>(p)].prepare(
                    sc_.H_dec.data() + static_cast<size_t>(p) * static_cast<size_t>(H), H);
                sc_.xptrs_a[static_cast<size_t>(p)] = &sc_.xq_a[static_cast<size_t>(p)];
                sc_.yptrs_a[static_cast<size_t>(p)] = sc_.sel_g.data() + static_cast<size_t>(p) * static_cast<size_t>(R);
            }
            cpu_gemm_batch(pool, w_sel_hidden_, sc_.xptrs_a.data(), N_pos_tot, sc_.yptrs_a.data(), false, 1.0f);
        }

        // 7. Greedy pairwise transition selector walk per slot
        const auto t1 = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        for (int i = 0; i < n_slots; ++i) {
            const int s     = valid_idx[static_cast<size_t>(i)];
            const int n_pos = blk_sizes[static_cast<size_t>(i)] - 1;
            const int poff  = pos_offs[static_cast<size_t>(i)];
            walk_selector(reqs[s].anchor_token, n_pos, K, V,
                          sc_.top_ids.data() + static_cast<size_t>(poff) * static_cast<size_t>(K),
                          sc_.top_vals.data() + static_cast<size_t>(poff) * static_cast<size_t>(K),
                          use_sel ? (sc_.sel_g.data() + static_cast<size_t>(poff) * static_cast<size_t>(R)) : nullptr,
                          /*temperature=*/0.0f, /*top_p=*/1.0f, /*top_k=*/0, nullptr,
                          outs[s].tokens, nullptr);
            outs[s].from_external = !outs[s].tokens.empty();
            outs[s].draft_ms      = total_ms / static_cast<double>(n_slots);
        }
    }

    bool draft_stochastic(ISpecSlotState* slot_state,
                          const SpecDraftRequest& req,
                          float temp, float top_p, int top_k,
                          std::mt19937_64& rng,
                          DraftResult& out) override {
        out = DraftResult{};
        if (!loaded_ || !trunk_ || !trunk_->is_loaded() || req.anchor_token < 0) return false;
        if (temp <= 1e-4f) {
            return draft_greedy(slot_state, req, out);
        }
        const int B = std::min(cfg_.block_size, std::min(MAX_BLOCK_SIZE, std::max(1, req.max_k) + 1));
        if (B <= 1) return false;

        DFlashSlotState* st = resolve_slot(slot_state);
        ensure_slot_initialized(*st);

        const auto t0 = std::chrono::steady_clock::now();
        run_single_slot_draft(*st, req.anchor_token, B, temp, top_p, top_k, &rng, out,
                              /*emit_distributions=*/true);
        const auto t1 = std::chrono::steady_clock::now();
        out.draft_ms      = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.from_external = !out.tokens.empty();
        return !out.tokens.empty();
    }

    void rollback_slot(ISpecSlotState* slot_state, int new_pos) override {
        if (!loaded_) return;
        DFlashSlotState* st = resolve_slot(slot_state);
        rollback_slot_internal(*st, new_pos);
    }

    void reset() override {
        default_slot_.reset();
    }

    KvTierStats kv_stats() const override {
        return default_slot_.kv_stats();
    }

    // Expose pure dynamic depthwise conv helper for unit-test verification
    static void apply_dyn_conv(const float* hidden,
                               const float* dyn,
                               const float* base_k,
                               float* out,
                               int B, int H, int K_conv, int group_size,
                               int side, bool add_mode) {
        const int n_groups       = H / group_size;
        const int dyn_row_stride = 2 * K_conv * n_groups;
        const int base_side_off  = side * K_conv * H;
        for (int b = 0; b < B; ++b) {
            const int dyn_side_base = b * dyn_row_stride + side * K_conv * n_groups;
            float* dst = out + static_cast<size_t>(b) * static_cast<size_t>(H);
            if (!add_mode) {
                const float* src0 = hidden + static_cast<size_t>(b) * static_cast<size_t>(H);
                const float* b0   = base_k + static_cast<size_t>(base_side_off);
                const float* d0   = dyn + static_cast<size_t>(dyn_side_base);
                for (int g = 0; g < n_groups; ++g) {
                    const float dg = d0[g];
                    const int c0 = g * group_size;
                    for (int i = 0; i < group_size; ++i) {
                        const int c = c0 + i;
                        dst[c] = (b0[c] + dg) * src0[c];
                    }
                }
                for (int tap = 1; tap < K_conv && tap <= b; ++tap) {
                    const float* srct = hidden + static_cast<size_t>(b - tap) * static_cast<size_t>(H);
                    const float* bt   = base_k + static_cast<size_t>(base_side_off + tap * H);
                    const float* dt   = dyn + static_cast<size_t>(dyn_side_base + tap * n_groups);
                    for (int g = 0; g < n_groups; ++g) {
                        const float dg = dt[g];
                        const int c0 = g * group_size;
                        for (int i = 0; i < group_size; ++i) {
                            const int c = c0 + i;
                            dst[c] += (bt[c] + dg) * srct[c];
                        }
                    }
                }
            } else {
                for (int tap = 0; tap < K_conv && tap <= b; ++tap) {
                    const float* srct = hidden + static_cast<size_t>(b - tap) * static_cast<size_t>(H);
                    const float* bt   = base_k + static_cast<size_t>(base_side_off + tap * H);
                    const float* dt   = dyn + static_cast<size_t>(dyn_side_base + tap * n_groups);
                    for (int g = 0; g < n_groups; ++g) {
                        const float dg = dt[g];
                        const int c0 = g * group_size;
                        for (int i = 0; i < group_size; ++i) {
                            const int c = c0 + i;
                            dst[c] += (bt[c] + dg) * srct[c];
                        }
                    }
                }
            }
        }
    }

private:
    struct LayerWeights {
        std::vector<float> attn_norm;
        std::vector<float> attn_conv_base;
        std::vector<float> q_norm;
        std::vector<float> k_norm;
        std::vector<float> ffn_norm;
        std::vector<float> ffn_conv_base;

        MatrixView attn_conv_proj;
        MatrixView wq, wk, wv, wo;
        MatrixView ffn_conv_proj;
        MatrixView wgate, wup, wdown;
    };

    struct ScratchBuffers {
        // Context commit buffers
        AlignedFloatVec           fc_in;
        AlignedFloatVec           fc_out;
        AlignedFloatVec           h_ctx;
        AlignedFloatVec           k_ctx;
        AlignedFloatVec           v_ctx;

        // Draft block forward buffers
        AlignedFloatVec           X;
        AlignedFloatVec           N_buf;
        AlignedFloatVec           D_buf;
        AlignedFloatVec           prep;
        AlignedFloatVec           Q_prop;
        AlignedFloatVec           K_prop;
        AlignedFloatVec           V_prop;
        AlignedFloatVec           A_out;
        AlignedFloatVec           sub_out;
        AlignedFloatVec           ffn_g;
        AlignedFloatVec           ffn_u;
        AlignedFloatVec           ffn_act;
        AlignedFloatVec           H_dec;
        AlignedFloatVec           logits;
        AlignedFloatVec           sel_g;
        std::vector<int32_t>      top_ids;
        std::vector<float>        top_vals;

        // ActQ8 & pointer tables
        std::vector<ActQ8>        xq_a;
        std::vector<const ActQ8*> xptrs_a;
        std::vector<float*>       yptrs_a;
        std::vector<float*>       yptrs_b;
        std::vector<float*>       yptrs_c;
    };

    CpuMoeEngine*    trunk_        = nullptr;
    int              fd_           = -1;
    const uint8_t*   mmap_base_    = nullptr;
    size_t           mmap_size_    = 0;
    size_t           tensor_count_ = 0;
    bool             loaded_       = false;
    int              kv_max_slots_ = 2048;

    CpuDFlashConfig            cfg_;
    MatrixView                 w_fc_;
    std::vector<float>         enc_output_norm_;
    std::vector<float>         output_norm_;
    MatrixView                 w_sel_hidden_;
    MatrixView                 w_sel_pred_;
    MatrixView                 w_sel_succ_;
    std::vector<LayerWeights>  layers_;
    std::vector<float>         rope_inv_freq_;
    std::vector<float>         mask_embd_;
    DFlashSlotState            default_slot_;
    ScratchBuffers             sc_;

    int effective_vocab_size() const {
        if (trunk_ && trunk_->is_loaded() && trunk_->vocab_size() > 0) {
            return trunk_->vocab_size();
        }
        return cfg_.vocab_size;
    }

    DFlashSlotState* resolve_slot(ISpecSlotState* s) {
        return s ? static_cast<DFlashSlotState*>(s) : &default_slot_;
    }

    void ensure_slot_initialized(DFlashSlotState& st) const {
        if (st.n_layer != cfg_.n_layer || st.n_head_kv != cfg_.n_head_kv ||
            st.head_dim != cfg_.head_dim || st.kv_max_slots != kv_max_slots_) {
            st.init(cfg_.n_layer, cfg_.n_head_kv, cfg_.head_dim, kv_max_slots_);
        }
    }

    void refresh_mask_embedding() {
        mask_embd_.assign(static_cast<size_t>(cfg_.n_embd), 0.0f);
        if (trunk_ && trunk_->is_loaded() && cfg_.mask_token_id >= 0 &&
            cfg_.mask_token_id < trunk_->vocab_size()) {
            trunk_->lookup_embed_vec(cfg_.mask_token_id, mask_embd_.data());
        }
    }

    static void ensure_xq(std::vector<ActQ8>& xq, std::vector<const ActQ8*>& ptrs, int n) {
        if (static_cast<int>(xq.size()) < n) xq.resize(static_cast<size_t>(n));
        ptrs.resize(static_cast<size_t>(n));
    }

    void apply_neox_rope(float* v, int pos) const {
        const int half = static_cast<int>(rope_inv_freq_.size());
        const float fpos = static_cast<float>(pos);
        for (int i = 0; i < half; ++i) {
            const float ang = fpos * rope_inv_freq_[static_cast<size_t>(i)];
            const float cs  = std::cos(ang);
            const float sn  = std::sin(ang);
            const float x0  = v[i];
            const float x1  = v[i + half];
            v[i]        = x0 * cs - x1 * sn;
            v[i + half] = x0 * sn + x1 * cs;
        }
    }

    static void rollback_slot_internal(DFlashSlotState& st, int new_pos) {
        const int clamped = std::max(0, new_pos);
        if (clamped == 0) {
            st.reset();
            return;
        }
        if (clamped >= st.ctx_pos) return;
        const int n_trim = st.ctx_pos - clamped;
        if (n_trim >= st.ctx_len) {
            st.ctx_pos = clamped;
            st.ctx_len = 0;
        } else {
            st.ctx_pos = clamped;
            st.ctx_len -= n_trim;
        }
    }

    // Concatenates tapped layer features [tok_start .. tok_start + n_tok - 1] in exact `cfg_.target_layers` order.
    bool pack_tap_features(const TrunkTapView& taps, int tok_start, int n_tok, float* out_dst) const {
        const int n_tap = cfg_.n_tap();
        const int H     = cfg_.n_embd;
        if (n_tap <= 0 || taps.n_layers < n_tap || !taps.layer_ptrs || !taps.layer_ids) return false;

        // Map each required target layer to its slot inside `taps`
        int map_idx[32];
        std::vector<int> map_dyn;
        int* lmap = map_idx;
        if (n_tap > 32) { map_dyn.resize(static_cast<size_t>(n_tap)); lmap = map_dyn.data(); }

        for (int k = 0; k < n_tap; ++k) {
            const int want = cfg_.target_layers[static_cast<size_t>(k)];
            int found = -1;
            for (int j = 0; j < taps.n_layers; ++j) {
                if (taps.layer_ids[j] == want) { found = j; break; }
            }
            if (found < 0 || !taps.layer_ptrs[found]) return false;
            lmap[k] = found;
        }

        const size_t cat_dim = static_cast<size_t>(n_tap) * static_cast<size_t>(H);
        for (int t = 0; t < n_tok; ++t) {
            float* dst_row = out_dst + static_cast<size_t>(t) * cat_dim;
            const size_t src_tok = static_cast<size_t>(tok_start + t);
            for (int k = 0; k < n_tap; ++k) {
                const float* src_layer = taps.layer_ptrs[lmap[k]] + src_tok * static_cast<size_t>(H);
                std::memcpy(dst_row + static_cast<size_t>(k) * static_cast<size_t>(H),
                            src_layer, static_cast<size_t>(H) * sizeof(float));
            }
        }
        return true;
    }

    // Commits `n_commit` target-feature tokens from `taps[0..n_commit-1]` into `st`'s rotating SWA KV ring.
    void commit_taps_to_slot(DFlashSlotState& st, const TrunkTapView& taps, int n_commit) {
        if (n_commit <= 0) return;
        const int H       = cfg_.n_embd;
        const int L       = cfg_.n_layer;
        const int n_kv    = cfg_.n_head_kv;
        const int hd      = cfg_.head_dim;
        const int kv_dim  = cfg_.kv_dim();
        const int cat_dim = cfg_.n_tap() * H;
        CpuPool& pool     = trunk_->thread_pool();

        int start_tok = 0;
        int S = n_commit;
        if (cfg_.sliding_window > 0 && S > st.kv_max_slots) {
            const int skip = S - st.kv_max_slots;
            start_tok += skip;
            S = st.kv_max_slots;
            st.ctx_pos += skip;
            st.ctx_len = 0;
        }

        for (int c0 = 0; c0 < S; c0 += FC_CHUNK_TOKS) {
            const int chunk = std::min(FC_CHUNK_TOKS, S - c0);
            sc_.fc_in.resize(static_cast<size_t>(chunk) * static_cast<size_t>(cat_dim));
            if (!pack_tap_features(taps, start_tok + c0, chunk, sc_.fc_in.data())) return;

            sc_.fc_out.resize(static_cast<size_t>(chunk) * static_cast<size_t>(H));
            sc_.h_ctx.resize(static_cast<size_t>(chunk) * static_cast<size_t>(H));
            sc_.k_ctx.resize(static_cast<size_t>(chunk) * static_cast<size_t>(kv_dim));
            sc_.v_ctx.resize(static_cast<size_t>(chunk) * static_cast<size_t>(kv_dim));
            ensure_xq(sc_.xq_a, sc_.xptrs_a, chunk);
            sc_.yptrs_a.resize(static_cast<size_t>(chunk));
            sc_.yptrs_b.resize(static_cast<size_t>(chunk));

            // 1. fc.weight @ cat_features -> [chunk, H]
            for (int t = 0; t < chunk; ++t) {
                sc_.xq_a[static_cast<size_t>(t)].prepare(
                    sc_.fc_in.data() + static_cast<size_t>(t) * static_cast<size_t>(cat_dim), cat_dim);
                sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
                sc_.yptrs_a[static_cast<size_t>(t)] = sc_.fc_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            }
            cpu_gemm_batch(pool, w_fc_, sc_.xptrs_a.data(), chunk, sc_.yptrs_a.data(), false, 1.0f);

            // 2. enc.output_norm -> prepare ActQ8 for K/V projections
            for (int t = 0; t < chunk; ++t) {
                float* dst = sc_.h_ctx.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
                rmsnorm_f32(sc_.fc_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                            enc_output_norm_.data(), H, cfg_.rms_eps, dst);
                sc_.xq_a[static_cast<size_t>(t)].prepare(dst, H);
                sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
                sc_.yptrs_a[static_cast<size_t>(t)] = sc_.k_ctx.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
                sc_.yptrs_b[static_cast<size_t>(t)] = sc_.v_ctx.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
            }

            // 3. Project K_ctx & V_ctx across all L layers (fused multi-GEMM!), QK-norm + RoPE, store FP16
            const int base_pos = st.ctx_pos;
            for (int l = 0; l < L; ++l) {
                const auto& LW = layers_[static_cast<size_t>(l)];
                MultiGemmJob jobs[2] = {
                    { &LW.wk, sc_.yptrs_a.data() },
                    { &LW.wv, sc_.yptrs_b.data() },
                };
                cpu_gemm_batch_multi(pool, jobs, 2, sc_.xptrs_a.data(), chunk);

                auto write_kv_tok = [&](int t) {
                    const int pos       = base_pos + t;
                    const int ring_slot = pos % st.kv_max_slots;
                    for (int kh = 0; kh < n_kv; ++kh) {
                        float* kp = sc_.k_ctx.data() + static_cast<size_t>(t * n_kv + kh) * static_cast<size_t>(hd);
                        const float* vp = sc_.v_ctx.data() + static_cast<size_t>(t * n_kv + kh) * static_cast<size_t>(hd);
                        rmsnorm_f32(kp, LW.k_norm.data(), hd, cfg_.rms_eps, kp);
                        apply_neox_rope(kp, pos);
                        const size_t doff = st.slot_offset(l, kh, ring_slot);
                        kv_f32_to_fp16_vec(kp, hd, st.kv_k.data() + doff);
                        kv_f32_to_fp16_vec(vp, hd, st.kv_v.data() + doff);
                    }
                };
                if (pool.n_threads > 1 && chunk >= 8) {
                    pool.run([&](int tid, int nt) {
                        for (int t = tid; t < chunk; t += nt) write_kv_tok(t);
                    });
                } else {
                    for (int t = 0; t < chunk; ++t) write_kv_tok(t);
                }
            }

            st.ctx_pos += chunk;
            st.ctx_len = std::min(st.kv_max_slots, st.ctx_len + chunk);
        }
    }

    // Core 5-layer DFlash2 transformer pass over `n_slots` packed draft blocks (`N_tot = sum(blk_sizes)`).
    // Operates in-place on `sc_.X` (`[N_tot, H]`).
    void run_dflash_layers_packed(DFlashSlotState* const* slot_states,
                                  const int* blk_offs,
                                  const int* blk_sizes,
                                  int n_slots,
                                  int N_tot) {
        const int H       = cfg_.n_embd;
        const int I       = cfg_.n_ff;
        const int L       = cfg_.n_layer;
        const int n_q     = cfg_.n_head;
        const int n_kv    = cfg_.n_head_kv;
        const int hd      = cfg_.head_dim;
        const int q_dim   = cfg_.q_dim();
        const int kv_dim  = cfg_.kv_dim();
        const int dyn_dim = cfg_.conv_dyn_dim();
        const int gqa     = std::max(1, n_q / std::max(1, n_kv));
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        CpuPool& pool     = trunk_->thread_pool();

        sc_.N_buf.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(H));
        sc_.D_buf.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(std::max(1, dyn_dim)));
        sc_.prep.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(H));
        sc_.Q_prop.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(q_dim));
        sc_.K_prop.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(kv_dim));
        sc_.V_prop.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(kv_dim));
        sc_.A_out.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(q_dim));
        sc_.sub_out.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(H));
        sc_.ffn_g.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(I));
        sc_.ffn_u.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(I));
        sc_.ffn_act.resize(static_cast<size_t>(N_tot) * static_cast<size_t>(I));

        ensure_xq(sc_.xq_a, sc_.xptrs_a, N_tot);
        sc_.yptrs_a.resize(static_cast<size_t>(N_tot));
        sc_.yptrs_b.resize(static_cast<size_t>(N_tot));
        sc_.yptrs_c.resize(static_cast<size_t>(N_tot));

        // Pre-build flat (slot_idx, block_pos) table for parallel attention dispatch
        std::vector<int> tok_slot(static_cast<size_t>(N_tot));
        std::vector<int> tok_bpos(static_cast<size_t>(N_tot));
        for (int s = 0; s < n_slots; ++s) {
            for (int b = 0; b < blk_sizes[s]; ++b) {
                const int t = blk_offs[s] + b;
                tok_slot[static_cast<size_t>(t)] = s;
                tok_bpos[static_cast<size_t>(t)] = b;
            }
        }

        for (int l = 0; l < L; ++l) {
            const auto& LW = layers_[static_cast<size_t>(l)];
            const bool is_sliding = cfg_.layer_sliding(l);

            // (a) Attention pre-norm
            for (int t = 0; t < N_tot; ++t) {
                float* nb = sc_.N_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
                rmsnorm_f32(sc_.X.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                            LW.attn_norm.data(), H, cfg_.rms_eps, nb);
                sc_.xq_a[static_cast<size_t>(t)].prepare(nb, H);
                sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
            }

            // (b) Optional dynamic depthwise conv (side=0) per slot block
            if (cfg_.has_conv()) {
                for (int t = 0; t < N_tot; ++t) {
                    sc_.yptrs_a[static_cast<size_t>(t)] = sc_.D_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(dyn_dim);
                }
                cpu_gemm_batch(pool, LW.attn_conv_proj, sc_.xptrs_a.data(), N_tot, sc_.yptrs_a.data(), false, 1.0f);
                for (int s = 0; s < n_slots; ++s) {
                    const int off = blk_offs[s];
                    const int B   = blk_sizes[s];
                    apply_dyn_conv(sc_.N_buf.data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                                   sc_.D_buf.data() + static_cast<size_t>(off) * static_cast<size_t>(dyn_dim),
                                   LW.attn_conv_base.data(),
                                   sc_.prep.data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                                   B, H, cfg_.conv_kernel_size, cfg_.conv_group_size,
                                   /*side=*/0, /*add_mode=*/false);
                }
                for (int t = 0; t < N_tot; ++t) {
                    sc_.xq_a[static_cast<size_t>(t)].prepare(
                        sc_.prep.data() + static_cast<size_t>(t) * static_cast<size_t>(H), H);
                    sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
                }
            }

            // (c) Fused Q/K/V projections (1 shared ActQ8 read!)
            for (int t = 0; t < N_tot; ++t) {
                sc_.yptrs_a[static_cast<size_t>(t)] = sc_.Q_prop.data() + static_cast<size_t>(t) * static_cast<size_t>(q_dim);
                sc_.yptrs_b[static_cast<size_t>(t)] = sc_.K_prop.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
                sc_.yptrs_c[static_cast<size_t>(t)] = sc_.V_prop.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
            }
            {
                MultiGemmJob jobs[3] = {
                    { &LW.wq, sc_.yptrs_a.data() },
                    { &LW.wk, sc_.yptrs_b.data() },
                    { &LW.wv, sc_.yptrs_c.data() },
                };
                cpu_gemm_batch_multi(pool, jobs, 3, sc_.xptrs_a.data(), N_tot);
            }

            // (d) Ephemeral K_prop QK-norm + RoPE (NEVER mutates persistent SWA KV cache)
            for (int t = 0; t < N_tot; ++t) {
                const int s   = tok_slot[static_cast<size_t>(t)];
                const int pos = slot_states[s]->ctx_pos + tok_bpos[static_cast<size_t>(t)];
                for (int kh = 0; kh < n_kv; ++kh) {
                    float* kp = sc_.K_prop.data() + static_cast<size_t>(t * n_kv + kh) * static_cast<size_t>(hd);
                    rmsnorm_f32(kp, LW.k_norm.data(), hd, cfg_.rms_eps, kp);
                    apply_neox_rope(kp, pos);
                }
            }

            // (e) Parallel Causal SWA-2048 GQA Attention across all (t, h) pairs (N_tot * n_q tasks!)
            const int total_heads = N_tot * n_q;
            auto attend_head = [&](int job_id) {
                const int t = job_id / n_q;
                const int h = job_id - t * n_q;
                const int s = tok_slot[static_cast<size_t>(t)];
                const int b = tok_bpos[static_cast<size_t>(t)];
                const int off = blk_offs[s];
                const int B   = blk_sizes[s];
                const DFlashSlotState& st = *slot_states[s];
                const int pos0      = st.ctx_pos;
                const int clen      = st.ctx_len;
                const int q_pos     = pos0 + b;
                const int ctx_start = (pos0 >= clen) ? (pos0 - clen) : 0;
                const int win_start = (is_sliding && cfg_.sliding_window > 0 && (q_pos + 1) > cfg_.sliding_window)
                                      ? (q_pos + 1 - cfg_.sliding_window) : 0;
                const int p_begin   = std::max(ctx_start, win_start);
                const int p_end     = pos0;
                const int prop_end  = cfg_.is_causal ? (b + 1) : B;
                const int kh        = h / gqa;

                alignas(64) float q_head_stk[256];
                alignas(64) float acc_o_stk[256];
                std::vector<float> q_head_dyn, acc_o_dyn;
                float* q_head = q_head_stk;
                float* acc_o  = acc_o_stk;
                if (hd > 256) {
                    q_head_dyn.resize(static_cast<size_t>(hd));
                    acc_o_dyn.resize(static_cast<size_t>(hd));
                    q_head = q_head_dyn.data();
                    acc_o  = acc_o_dyn.data();
                }

                const float* q_raw = sc_.Q_prop.data() + static_cast<size_t>(t * n_q + h) * static_cast<size_t>(hd);
                rmsnorm_f32(q_raw, LW.q_norm.data(), hd, cfg_.rms_eps, q_head);
                apply_neox_rope(q_head, q_pos);
                for (int d = 0; d < hd; ++d) q_head[d] *= attn_scale;

                float m_i = -1e30f;
                float l_i = 0.0f;
                std::memset(acc_o, 0, static_cast<size_t>(hd) * sizeof(float));

                // Persistent rotating FP16 SWA context KV (SIMD AVX-512 / AVX2+F16C / NEON!)
                for (int p = p_begin; p < p_end; ++p) {
                    const int ring_slot = p % st.kv_max_slots;
                    const size_t koff   = st.slot_offset(l, kh, ring_slot);
                    const float score   = kv_dot_fp16_f32(st.kv_k.data() + koff, q_head, hd);
                    const float m_new   = std::max(m_i, score);
                    const float alpha   = (m_i > -1e20f) ? std::exp(m_i - m_new) : 0.0f;
                    const float beta    = std::exp(score - m_new);
                    l_i = l_i * alpha + beta;
                    m_i = m_new;
                    kv_accum_fp16_v(acc_o, st.kv_v.data() + koff, hd, alpha, beta);
                }

                // Ephemeral intra-block KV (F32)
                for (int pb = 0; pb < prop_end; ++pb) {
                    const int pt = off + pb;
                    const float* kp = sc_.K_prop.data() + static_cast<size_t>(pt * n_kv + kh) * static_cast<size_t>(hd);
                    const float* vp = sc_.V_prop.data() + static_cast<size_t>(pt * n_kv + kh) * static_cast<size_t>(hd);
                    float score = 0.0f;
                    for (int d = 0; d < hd; ++d) score += q_head[d] * kp[d];
                    const float m_new = std::max(m_i, score);
                    const float alpha = (m_i > -1e20f) ? std::exp(m_i - m_new) : 0.0f;
                    const float beta  = std::exp(score - m_new);
                    l_i = l_i * alpha + beta;
                    m_i = m_new;
                    for (int d = 0; d < hd; ++d) acc_o[d] = acc_o[d] * alpha + vp[d] * beta;
                }

                float* ao = sc_.A_out.data() + static_cast<size_t>(t * n_q + h) * static_cast<size_t>(hd);
                const float inv_l = (l_i > 1e-20f) ? (1.0f / l_i) : 0.0f;
                for (int d = 0; d < hd; ++d) ao[d] = acc_o[d] * inv_l;
            };

            if (pool.n_threads > 1 && total_heads >= 4) {
                pool.run([&](int tid, int nt) {
                    for (int j = tid; j < total_heads; j += nt) attend_head(j);
                });
            } else {
                for (int j = 0; j < total_heads; ++j) attend_head(j);
            }

            // (f) W_o + dynamic conv (side=1) + residual add
            for (int t = 0; t < N_tot; ++t) {
                sc_.xq_a[static_cast<size_t>(t)].prepare(
                    sc_.A_out.data() + static_cast<size_t>(t) * static_cast<size_t>(q_dim), q_dim);
                sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
                sc_.yptrs_a[static_cast<size_t>(t)] = sc_.sub_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            }
            cpu_gemm_batch(pool, LW.wo, sc_.xptrs_a.data(), N_tot, sc_.yptrs_a.data(), false, 1.0f);

            if (cfg_.has_conv()) {
                for (int s = 0; s < n_slots; ++s) {
                    const int off = blk_offs[s];
                    const int B   = blk_sizes[s];
                    apply_dyn_conv(sc_.sub_out.data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                                   sc_.D_buf.data() + static_cast<size_t>(off) * static_cast<size_t>(dyn_dim),
                                   LW.attn_conv_base.data(),
                                   sc_.X.data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                                   B, H, cfg_.conv_kernel_size, cfg_.conv_group_size,
                                   /*side=*/1, /*add_mode=*/true);
                }
            } else {
                vec_add_inplace(sc_.X.data(), sc_.sub_out.data(), N_tot * H);
            }

            // (g) FFN pre-norm + optional dynamic conv (side=0)
            for (int t = 0; t < N_tot; ++t) {
                float* nb = sc_.N_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
                rmsnorm_f32(sc_.X.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                            LW.ffn_norm.data(), H, cfg_.rms_eps, nb);
                sc_.xq_a[static_cast<size_t>(t)].prepare(nb, H);
                sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
            }
            if (cfg_.has_conv()) {
                for (int t = 0; t < N_tot; ++t) {
                    sc_.yptrs_a[static_cast<size_t>(t)] = sc_.D_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(dyn_dim);
                }
                cpu_gemm_batch(pool, LW.ffn_conv_proj, sc_.xptrs_a.data(), N_tot, sc_.yptrs_a.data(), false, 1.0f);
                for (int s = 0; s < n_slots; ++s) {
                    const int off = blk_offs[s];
                    const int B   = blk_sizes[s];
                    apply_dyn_conv(sc_.N_buf.data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                                   sc_.D_buf.data() + static_cast<size_t>(off) * static_cast<size_t>(dyn_dim),
                                   LW.ffn_conv_base.data(),
                                   sc_.prep.data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                                   B, H, cfg_.conv_kernel_size, cfg_.conv_group_size,
                                   /*side=*/0, /*add_mode=*/false);
                }
                for (int t = 0; t < N_tot; ++t) {
                    sc_.xq_a[static_cast<size_t>(t)].prepare(
                        sc_.prep.data() + static_cast<size_t>(t) * static_cast<size_t>(H), H);
                    sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
                }
            }

            // (h) Fused SwiGLU FFN: wgate + wup (multi-GEMM!) -> silu(g)*u -> wdown
            for (int t = 0; t < N_tot; ++t) {
                sc_.yptrs_a[static_cast<size_t>(t)] = sc_.ffn_g.data() + static_cast<size_t>(t) * static_cast<size_t>(I);
                sc_.yptrs_b[static_cast<size_t>(t)] = sc_.ffn_u.data() + static_cast<size_t>(t) * static_cast<size_t>(I);
            }
            {
                MultiGemmJob jobs[2] = {
                    { &LW.wgate, sc_.yptrs_a.data() },
                    { &LW.wup,   sc_.yptrs_b.data() },
                };
                cpu_gemm_batch_multi(pool, jobs, 2, sc_.xptrs_a.data(), N_tot);
            }
            for (int t = 0; t < N_tot; ++t) {
                const float* gp = sc_.ffn_g.data() + static_cast<size_t>(t) * static_cast<size_t>(I);
                const float* up = sc_.ffn_u.data() + static_cast<size_t>(t) * static_cast<size_t>(I);
                float* ap       = sc_.ffn_act.data() + static_cast<size_t>(t) * static_cast<size_t>(I);
                for (int i = 0; i < I; ++i) ap[i] = act_silu(gp[i]) * up[i];
                sc_.xq_a[static_cast<size_t>(t)].prepare(ap, I);
                sc_.xptrs_a[static_cast<size_t>(t)] = &sc_.xq_a[static_cast<size_t>(t)];
                sc_.yptrs_a[static_cast<size_t>(t)] = sc_.sub_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            }
            cpu_gemm_batch(pool, LW.wdown, sc_.xptrs_a.data(), N_tot, sc_.yptrs_a.data(), false, 1.0f);

            // (i) FFN dynamic conv (side=1) + residual add
            if (cfg_.has_conv()) {
                for (int s = 0; s < n_slots; ++s) {
                    const int off = blk_offs[s];
                    const int B   = blk_sizes[s];
                    apply_dyn_conv(sc_.sub_out.data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                                   sc_.D_buf.data() + static_cast<size_t>(off) * static_cast<size_t>(dyn_dim),
                                   LW.ffn_conv_base.data(),
                                   sc_.X.data() + static_cast<size_t>(off) * static_cast<size_t>(H),
                                   B, H, cfg_.conv_kernel_size, cfg_.conv_group_size,
                                   /*side=*/1, /*add_mode=*/true);
                }
            } else {
                vec_add_inplace(sc_.X.data(), sc_.sub_out.data(), N_tot * H);
            }
        }
    }

    void run_single_slot_draft(DFlashSlotState& st,
                               int32_t anchor_token,
                               int B,
                               float temperature,
                               float top_p,
                               int top_k,
                               std::mt19937_64* rng,
                               DraftResult& out,
                               bool emit_distributions) {
        const int H     = cfg_.n_embd;
        const int n_pos = B - 1;
        const int V     = effective_vocab_size();
        const int K     = std::min(std::max(1, cfg_.selector_top_k), std::min(MAX_TOP_K, V));
        const int R     = cfg_.selector_rank;
        CpuPool& pool   = trunk_->thread_pool();

        // 1. Build [anchor_token, MASK, ..., MASK] embeddings [B, H]
        sc_.X.resize(static_cast<size_t>(B) * static_cast<size_t>(H));
        trunk_->lookup_embed_vec(anchor_token, sc_.X.data());
        for (int b = 1; b < B; ++b) {
            std::memcpy(sc_.X.data() + static_cast<size_t>(b) * static_cast<size_t>(H),
                        mask_embd_.data(), static_cast<size_t>(H) * sizeof(float));
        }

        // 2. Run all L DFlash2 layers
        DFlashSlotState* st_ptr = &st;
        int off0 = 0;
        int sz0  = B;
        run_dflash_layers_packed(&st_ptr, &off0, &sz0, 1, B);

        // 3. Final output_norm on positions 1..B-1 -> H_dec [n_pos, H]
        sc_.H_dec.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(H));
        for (int p = 0; p < n_pos; ++p) {
            rmsnorm_f32(sc_.X.data() + static_cast<size_t>(p + 1) * static_cast<size_t>(H),
                        output_norm_.data(), H, cfg_.rms_eps,
                        sc_.H_dec.data() + static_cast<size_t>(p) * static_cast<size_t>(H));
        }

        // 4. Shared trunk LM head projection -> [n_pos, V]
        sc_.logits.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(V));
        trunk_->project_lm_head_batch(sc_.H_dec.data(), n_pos, sc_.logits.data());

        // 5. Parallel Top-K candidates per position
        sc_.top_ids.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(K));
        sc_.top_vals.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(K));
        if (pool.n_threads > 1 && n_pos >= 2) {
            pool.run([&](int tid, int nt) {
                for (int p = tid; p < n_pos; p += nt) {
                    compute_topk(sc_.logits.data() + static_cast<size_t>(p) * static_cast<size_t>(V),
                                 V, K, cfg_.logit_scale,
                                 sc_.top_ids.data() + static_cast<size_t>(p) * static_cast<size_t>(K),
                                 sc_.top_vals.data() + static_cast<size_t>(p) * static_cast<size_t>(K));
                }
            });
        } else {
            for (int p = 0; p < n_pos; ++p) {
                compute_topk(sc_.logits.data() + static_cast<size_t>(p) * static_cast<size_t>(V),
                             V, K, cfg_.logit_scale,
                             sc_.top_ids.data() + static_cast<size_t>(p) * static_cast<size_t>(K),
                             sc_.top_vals.data() + static_cast<size_t>(p) * static_cast<size_t>(K));
            }
        }

        // 6. Optional selector hidden projection G = W_sel_hidden @ H_dec [n_pos, R]
        const bool use_sel = cfg_.has_selector() && w_sel_hidden_.valid() && w_sel_pred_.valid() && w_sel_succ_.valid();
        if (use_sel) {
            sc_.sel_g.resize(static_cast<size_t>(n_pos) * static_cast<size_t>(R));
            ensure_xq(sc_.xq_a, sc_.xptrs_a, n_pos);
            sc_.yptrs_a.resize(static_cast<size_t>(n_pos));
            for (int p = 0; p < n_pos; ++p) {
                sc_.xq_a[static_cast<size_t>(p)].prepare(
                    sc_.H_dec.data() + static_cast<size_t>(p) * static_cast<size_t>(H), H);
                sc_.xptrs_a[static_cast<size_t>(p)] = &sc_.xq_a[static_cast<size_t>(p)];
                sc_.yptrs_a[static_cast<size_t>(p)] = sc_.sel_g.data() + static_cast<size_t>(p) * static_cast<size_t>(R);
            }
            cpu_gemm_batch(pool, w_sel_hidden_, sc_.xptrs_a.data(), n_pos, sc_.yptrs_a.data(), false, 1.0f);
        }

        // 7. Pairwise transition selector lattice walk
        walk_selector(anchor_token, n_pos, K, V,
                      sc_.top_ids.data(), sc_.top_vals.data(),
                      use_sel ? sc_.sel_g.data() : nullptr,
                      temperature, top_p, top_k, rng,
                      out.tokens,
                      emit_distributions ? &out.distributions : nullptr);
    }

    static void compute_topk(const float* logits, int V, int K, float scale,
                             int32_t* out_ids, float* out_vals) {
        for (int k = 0; k < K; ++k) {
            out_vals[k] = -3.4e38f;
            out_ids[k]  = std::numeric_limits<int32_t>::max();
        }
        const int last = K - 1;
        for (int v = 0; v < V; ++v) {
            const float val = logits[v] * scale;
            if (val > out_vals[last] || (val == out_vals[last] && v < out_ids[last])) {
                int ins = last;
                while (ins > 0 && (val > out_vals[ins - 1] || (val == out_vals[ins - 1] && v < out_ids[ins - 1]))) {
                    out_vals[ins] = out_vals[ins - 1];
                    out_ids[ins]  = out_ids[ins - 1];
                    --ins;
                }
                out_vals[ins] = val;
                out_ids[ins]  = v;
            }
        }
    }

    void walk_selector(int32_t anchor_tok,
                       int n_pos, int K, int V,
                       const int32_t* top_ids,
                       const float* top_vals,
                       const float* G,
                       float temperature,
                       float top_p,
                       int top_k,
                       std::mt19937_64* rng,
                       std::vector<int32_t>& out_tokens,
                       std::vector<std::vector<float>>* out_dists) const {
        out_tokens.resize(static_cast<size_t>(n_pos));
        if (out_dists) {
            out_dists->clear();
            out_dists->resize(static_cast<size_t>(n_pos));
        }

        const bool use_sel = cfg_.has_selector() && G != nullptr && w_sel_pred_.valid() && w_sel_succ_.valid();
        const int R        = cfg_.selector_rank;
        const int sel_V    = use_sel ? std::min(w_sel_pred_.N, w_sel_succ_.N) : V;

        std::vector<float> p_row(static_cast<size_t>(std::max(1, R)));
        std::vector<float> s_row(static_cast<size_t>(std::max(1, R)));
        std::vector<float> ctx(static_cast<size_t>(std::max(1, R)));
        std::vector<float> row_scores(static_cast<size_t>(K));
        std::vector<float> probs(static_cast<size_t>(K));

        int32_t pred = (anchor_tok >= 0 && anchor_tok < sel_V) ? anchor_tok : 0;
        for (int p = 0; p < n_pos; ++p) {
            const int32_t* ids  = top_ids  + static_cast<size_t>(p) * static_cast<size_t>(K);
            const float*   ulog = top_vals + static_cast<size_t>(p) * static_cast<size_t>(K);

            if (use_sel) {
                dequant_row_any(w_sel_pred_.raw + static_cast<size_t>(pred) * w_sel_pred_.row_stride,
                                w_sel_pred_.ggml_type, R, p_row.data());
                const float* gp = G + static_cast<size_t>(p) * static_cast<size_t>(R);
                for (int r = 0; r < R; ++r) ctx[static_cast<size_t>(r)] = p_row[static_cast<size_t>(r)] * gp[r];

                for (int k = 0; k < K; ++k) {
                    const int32_t succ = (ids[k] >= 0 && ids[k] < sel_V) ? ids[k] : 0;
                    dequant_row_any(w_sel_succ_.raw + static_cast<size_t>(succ) * w_sel_succ_.row_stride,
                                    w_sel_succ_.ggml_type, R, s_row.data());
                    float dot = 0.0f;
                    for (int r = 0; r < R; ++r) dot += s_row[static_cast<size_t>(r)] * ctx[static_cast<size_t>(r)];
                    row_scores[static_cast<size_t>(k)] = ulog[k] + dot;
                }
            } else {
                for (int k = 0; k < K; ++k) row_scores[static_cast<size_t>(k)] = ulog[k];
            }

            int chosen_k = 0;
            if (temperature <= 1e-4f || !rng) {
                float best_v = row_scores[0];
                for (int k = 1; k < K; ++k) {
                    if (row_scores[static_cast<size_t>(k)] > best_v) {
                        best_v = row_scores[static_cast<size_t>(k)];
                        chosen_k = k;
                    }
                }
            } else {
                const float inv_t = 1.0f / temperature;
                float m = row_scores[0] * inv_t;
                for (int k = 1; k < K; ++k) m = std::max(m, row_scores[static_cast<size_t>(k)] * inv_t);
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    probs[static_cast<size_t>(k)] = std::exp(row_scores[static_cast<size_t>(k)] * inv_t - m);
                    sum += probs[static_cast<size_t>(k)];
                }
                const float inv_s = (sum > 1e-30f) ? (1.0f / sum) : (1.0f / static_cast<float>(K));
                for (int k = 0; k < K; ++k) probs[static_cast<size_t>(k)] *= inv_s;

                // Optional top_k / top_p truncation over the K candidates
                if ((top_k > 0 && top_k < K) || (top_p > 0.0f && top_p < 1.0f)) {
                    std::vector<int> ord(static_cast<size_t>(K));
                    for (int k = 0; k < K; ++k) ord[static_cast<size_t>(k)] = k;
                    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                        return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
                    });
                    const int eff_k = (top_k > 0) ? std::min(K, top_k) : K;
                    float cum = 0.0f;
                    int keep = 0;
                    for (int i = 0; i < eff_k; ++i) {
                        cum += probs[static_cast<size_t>(ord[static_cast<size_t>(i)])];
                        keep = i + 1;
                        if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
                    }
                    for (int i = keep; i < K; ++i) probs[static_cast<size_t>(ord[static_cast<size_t>(i)])] = 0.0f;
                    float renorm = 0.0f;
                    for (int k = 0; k < K; ++k) renorm += probs[static_cast<size_t>(k)];
                    if (renorm > 1e-30f) {
                        for (int k = 0; k < K; ++k) probs[static_cast<size_t>(k)] /= renorm;
                    }
                }

                std::uniform_real_distribution<float> dist01(0.0f, 1.0f);
                const float u = dist01(*rng);
                float cdf = 0.0f;
                chosen_k = K - 1;
                for (int k = 0; k < K; ++k) {
                    cdf += probs[static_cast<size_t>(k)];
                    if (u < cdf) { chosen_k = k; break; }
                }

                if (out_dists) {
                    auto& dv = (*out_dists)[static_cast<size_t>(p)];
                    dv.assign(static_cast<size_t>(V), 0.0f);
                    for (int k = 0; k < K; ++k) {
                        const int32_t tid = ids[k];
                        if (tid >= 0 && tid < V) dv[static_cast<size_t>(tid)] = probs[static_cast<size_t>(k)];
                    }
                }
            }

            const int32_t chosen = ids[chosen_k];
            out_tokens[static_cast<size_t>(p)] = chosen;
            pred = (chosen >= 0 && chosen < sel_V) ? chosen : 0;
        }
    }

    // ------------------------------------------------------------------------
    // GGUF v2/v3 Binary Header Probe & Tensor Binder
    // ------------------------------------------------------------------------
    static bool probe_dflash_mmap(const uint8_t* mp, size_t fsz) {
        if (!mp || fsz < 24 || std::memcmp(mp, "GGUF", 4) != 0) return false;
        size_t cur = 4;
        bool err = false;
        auto rd = [&](void* dst, size_t n) {
            if (err || n > fsz - cur) { err = true; return; }
            std::memcpy(dst, mp + cur, n);
            cur += n;
        };
        auto rd_u32 = [&]() { uint32_t v = 0; rd(&v, 4); return v; };
        auto rd_u64 = [&]() { uint64_t v = 0; rd(&v, 8); return v; };
        auto rd_str = [&]() -> std::string {
            uint64_t l = rd_u64();
            if (err || l > (64ULL << 20) || l > fsz - cur) { err = true; return {}; }
            std::string s(reinterpret_cast<const char*>(mp + cur), static_cast<size_t>(l));
            cur += static_cast<size_t>(l);
            return s;
        };
        auto skip_val = [&](auto&& self, uint32_t vt) -> void {
            if (err) return;
            switch (vt) {
                case 0: case 1: case 7: if (1 > fsz - cur) err = true; else cur += 1; break;
                case 2: case 3:         if (2 > fsz - cur) err = true; else cur += 2; break;
                case 4: case 5: case 6: if (4 > fsz - cur) err = true; else cur += 4; break;
                case 10: case 11: case 12: if (8 > fsz - cur) err = true; else cur += 8; break;
                case 8: { uint64_t l = rd_u64(); if (l > fsz - cur) err = true; else cur += static_cast<size_t>(l); break; }
                case 9: {
                    uint32_t et = rd_u32();
                    uint64_t cnt = rd_u64();
                    for (uint64_t i = 0; i < cnt && !err; ++i) self(self, et);
                    break;
                }
                default: err = true; break;
            }
        };

        const uint32_t ver = rd_u32();
        if (err || ver < 2u || ver > 3u) return false;
        (void)rd_u64(); // n_tensors
        const uint64_t n_kv = rd_u64();
        if (err) return false;

        for (uint64_t i = 0; i < n_kv && !err; ++i) {
            std::string key = rd_str();
            uint32_t vt = rd_u32();
            if (key == "general.architecture" && vt == 8u) {
                std::string arch = rd_str();
                for (char& c : arch) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                return !err && arch == "dflash";
            }
            skip_val(skip_val, vt);
        }
        return false;
    }

    bool parse_gguf_and_bind(std::string& err_out) {
        cfg_ = CpuDFlashConfig{};
        size_t cur = 0;
        bool eof_err = false;
        auto rd = [&](void* dst, size_t n) -> bool {
            if (eof_err || n > mmap_size_ - cur) { eof_err = true; return false; }
            std::memcpy(dst, mmap_base_ + cur, n);
            cur += n;
            return true;
        };
        auto rd_u8  = [&]() { uint8_t  v = 0; rd(&v, 1); return v; };
        auto rd_u32 = [&]() { uint32_t v = 0; rd(&v, 4); return v; };
        auto rd_i32 = [&]() { int32_t  v = 0; rd(&v, 4); return v; };
        auto rd_u64 = [&]() { uint64_t v = 0; rd(&v, 8); return v; };
        auto rd_f32 = [&]() { float    v = 0; rd(&v, 4); return v; };
        auto rd_f64 = [&]() { double   v = 0; rd(&v, 8); return v; };
        auto rd_str = [&]() -> std::string {
            uint64_t l = rd_u64();
            if (eof_err || l > (64ULL << 20) || l > mmap_size_ - cur) { eof_err = true; return {}; }
            std::string s(reinterpret_cast<const char*>(mmap_base_ + cur), static_cast<size_t>(l));
            cur += static_cast<size_t>(l);
            return s;
        };
        auto skip_val = [&](auto&& self, uint32_t vt) -> void {
            if (eof_err) return;
            switch (vt) {
                case 0: case 1: case 7: if (1 > mmap_size_ - cur) eof_err = true; else cur += 1; break;
                case 2: case 3:         if (2 > mmap_size_ - cur) eof_err = true; else cur += 2; break;
                case 4: case 5: case 6: if (4 > mmap_size_ - cur) eof_err = true; else cur += 4; break;
                case 10: case 11: case 12: if (8 > mmap_size_ - cur) eof_err = true; else cur += 8; break;
                case 8: { uint64_t l = rd_u64(); if (l > mmap_size_ - cur) eof_err = true; else cur += static_cast<size_t>(l); break; }
                case 9: {
                    uint32_t et = rd_u32();
                    uint64_t cnt = rd_u64();
                    for (uint64_t i = 0; i < cnt && !eof_err; ++i) self(self, et);
                    break;
                }
                default: eof_err = true; break;
            }
        };
        auto rd_int_scalar = [&](uint32_t vt, int& out) -> bool {
            if (vt == 4u)  { out = static_cast<int>(rd_u32()); return true; }
            if (vt == 5u)  { out = rd_i32(); return true; }
            if (vt == 10u) { out = static_cast<int>(rd_u64()); return true; }
            return false;
        };
        auto rd_float_scalar = [&](uint32_t vt, float& out) -> bool {
            if (vt == 6u)  { out = rd_f32(); return true; }
            if (vt == 12u) { out = static_cast<float>(rd_f64()); return true; }
            return false;
        };

        const uint32_t magic = rd_u32();
        if (magic != 0x46554747u) { err_out = "Bad GGUF magic"; return false; }
        const uint32_t ver = rd_u32();
        if (ver < 2u || ver > 3u) { err_out = "Unsupported GGUF version"; return false; }
        const uint64_t n_tensors = rd_u64();
        const uint64_t n_kv      = rd_u64();
        if (eof_err) { err_out = "Truncated GGUF header"; return false; }

        uint64_t alignment = 32ULL;
        bool saw_swa_pattern = false;
        bool saw_head_dim    = false;

        for (uint64_t i = 0; i < n_kv && !eof_err; ++i) {
            std::string key = rd_str();
            uint32_t vt = rd_u32();
            if (key == "general.alignment" && vt == 4u) { alignment = rd_u32(); }
            else if (key == "general.architecture" && vt == 8u) { cfg_.architecture = rd_str(); }
            else if (key == "general.name" && vt == 8u) { cfg_.model_name = rd_str(); }
            else if (key == "dflash.block_count" && rd_int_scalar(vt, cfg_.n_layer)) {}
            else if (key == "dflash.context_length" && rd_int_scalar(vt, cfg_.context_length)) {}
            else if (key == "dflash.embedding_length" && rd_int_scalar(vt, cfg_.n_embd)) {}
            else if (key == "dflash.feed_forward_length" && rd_int_scalar(vt, cfg_.n_ff)) {}
            else if (key == "dflash.attention.head_count" && rd_int_scalar(vt, cfg_.n_head)) {}
            else if (key == "dflash.attention.head_count_kv" && rd_int_scalar(vt, cfg_.n_head_kv)) {}
            else if (key == "dflash.attention.key_length" && rd_int_scalar(vt, cfg_.head_dim)) { saw_head_dim = true; }
            else if (key == "dflash.attention.layer_norm_rms_epsilon" && rd_float_scalar(vt, cfg_.rms_eps)) {}
            else if ((key == "dflash.attention.sliding_window" || key == "dflash.swa_window") && rd_int_scalar(vt, cfg_.sliding_window)) {}
            else if (key == "dflash.attention.causal" && vt == 7u) { cfg_.is_causal = (rd_u8() != 0); }
            else if (key == "dflash.rope.dimension_count" && rd_int_scalar(vt, cfg_.rope_dim)) {}
            else if (key == "dflash.rope.freq_base" && rd_float_scalar(vt, cfg_.rope_freq_base)) {}
            else if (key == "dflash.block_size" && rd_int_scalar(vt, cfg_.block_size)) {}
            else if (key == "dflash.conv_kernel_size" && rd_int_scalar(vt, cfg_.conv_kernel_size)) {}
            else if (key == "dflash.conv_group_size" && rd_int_scalar(vt, cfg_.conv_group_size)) {}
            else if (key == "dflash.selector_rank" && rd_int_scalar(vt, cfg_.selector_rank)) {}
            else if ((key == "dflash.selector_top_k" || key == "dflash.selector_k") && rd_int_scalar(vt, cfg_.selector_top_k)) {}
            else if (key == "dflash.logit_scale" && rd_float_scalar(vt, cfg_.logit_scale)) {}
            else if (key == "dflash.target_feature_tap" && vt == 8u) { cfg_.target_feature_tap = rd_str(); }
            else if ((key == "tokenizer.ggml.mask_token_id" || key == "dflash.mask_token_id") && rd_int_scalar(vt, cfg_.mask_token_id)) {}
            else if ((key == "dflash.target_layers" || key == "dflash.target_layer_ids") && vt == 9u) {
                uint32_t et = rd_u32();
                uint64_t cnt = rd_u64();
                cfg_.target_layers.clear();
                for (uint64_t j = 0; j < cnt && !eof_err; ++j) {
                    int val = 0;
                    if (rd_int_scalar(et, val)) cfg_.target_layers.push_back(val);
                    else skip_val(skip_val, et);
                }
            } else if (key == "dflash.attention.sliding_window_pattern" && vt == 9u) {
                uint32_t et = rd_u32();
                uint64_t cnt = rd_u64();
                cfg_.sliding_window_pattern.clear();
                saw_swa_pattern = true;
                for (uint64_t j = 0; j < cnt && !eof_err; ++j) {
                    if (et == 7u || et == 0u || et == 1u) cfg_.sliding_window_pattern.push_back(rd_u8() ? 1 : 0);
                    else if (et == 4u) cfg_.sliding_window_pattern.push_back(rd_u32() ? 1 : 0);
                    else if (et == 5u) cfg_.sliding_window_pattern.push_back(rd_i32() ? 1 : 0);
                    else skip_val(skip_val, et);
                }
            } else {
                skip_val(skip_val, vt);
            }
        }
        if (eof_err) { err_out = "Truncated GGUF KV section"; return false; }

        for (char& c : cfg_.architecture) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (cfg_.architecture != "dflash") {
            err_out = "Unexpected architecture '" + cfg_.architecture + "' (expected 'dflash')";
            return false;
        }
        if (!saw_head_dim && cfg_.n_head > 0) cfg_.head_dim = cfg_.n_embd / cfg_.n_head;
        if (!saw_swa_pattern) cfg_.sliding_window_pattern.assign(static_cast<size_t>(cfg_.n_layer), cfg_.sliding_window > 0 ? 1 : 0);
        if (cfg_.target_feature_tap.empty()) cfg_.target_feature_tap = "attn_input";

        if (cfg_.n_layer <= 0 || cfg_.n_embd <= 0 || cfg_.n_head <= 0 || cfg_.n_head_kv <= 0 ||
            cfg_.head_dim <= 0 || cfg_.block_size <= 1 || cfg_.block_size > MAX_BLOCK_SIZE ||
            cfg_.target_layers.empty()) {
            err_out = "Invalid DFlash2 config dimensions";
            return false;
        }

        struct TInfo {
            uint32_t             type = 0;
            std::vector<int64_t> dims;
            uint64_t             off  = 0;
        };
        std::unordered_map<std::string, TInfo> tmap;
        tmap.reserve(static_cast<size_t>(n_tensors) * 2ULL + 16ULL);
        for (uint64_t i = 0; i < n_tensors && !eof_err; ++i) {
            std::string name = rd_str();
            uint32_t nd = rd_u32();
            TInfo ti;
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) ti.dims[d] = static_cast<int64_t>(rd_u64());
            ti.type = rd_u32();
            ti.off  = rd_u64();
            tmap[std::move(name)] = std::move(ti);
        }
        if (eof_err) { err_out = "Truncated GGUF tensor directory"; return false; }

        if (alignment == 0ULL) alignment = 32ULL;
        const uint64_t data_off = (cur + alignment - 1ULL) & ~(alignment - 1ULL);
        tensor_count_ = static_cast<size_t>(n_tensors);

        if (auto it = tmap.find("selector_predecessor.weight"); it != tmap.end() && it->second.dims.size() >= 2) {
            cfg_.vocab_size = static_cast<int>(it->second.dims[1]);
        } else if (trunk_ && trunk_->is_loaded() && trunk_->vocab_size() > 0) {
            cfg_.vocab_size = trunk_->vocab_size();
        }

        auto bind_mat = [&](const std::string& name, int expect_K, int expect_N, MatrixView& out, bool required = true) -> bool {
            auto it = tmap.find(name);
            if (it == tmap.end()) {
                if (required) err_out = "Missing DFlash2 tensor: " + name;
                return !required;
            }
            const auto& ti = it->second;
            if (ti.dims.size() < 2) { err_out = "Tensor has <2 dims: " + name; return false; }
            const int K = static_cast<int>(ti.dims[0]);
            int N = 1;
            for (size_t d = 1; d < ti.dims.size(); ++d) N *= static_cast<int>(ti.dims[d]);
            if ((expect_K > 0 && K != expect_K) || (expect_N > 0 && N != expect_N)) {
                err_out = "Shape mismatch on " + name;
                return false;
            }
            const size_t rb      = quant_row_bytes(ti.type, K);
            const uint64_t bytes = static_cast<uint64_t>(rb) * static_cast<uint64_t>(N);
            const uint64_t start = data_off + ti.off;
            if (rb == 0 || start > mmap_size_ || bytes > mmap_size_ - start) {
                err_out = "Tensor out of bounds or unsupported quant: " + name;
                return false;
            }
            out = MatrixView{};
            out.raw        = mmap_base_ + start;
            out.ggml_type  = ti.type;
            out.N          = N;
            out.K          = K;
            out.row_stride = rb;
            return true;
        };

        auto read_f32_vec = [&](const std::string& name, int expect_elems, std::vector<float>& dst, bool required = true) -> bool {
            auto it = tmap.find(name);
            if (it == tmap.end()) {
                if (required) err_out = "Missing DFlash2 F32 tensor: " + name;
                return !required;
            }
            const auto& ti = it->second;
            if (ti.dims.empty()) { err_out = "Empty dims on " + name; return false; }
            int64_t tot = 1;
            for (int64_t d : ti.dims) tot *= d;
            if (expect_elems > 0 && tot != static_cast<int64_t>(expect_elems)) {
                err_out = "Element count mismatch on " + name;
                return false;
            }
            const int64_t K      = ti.dims[0];
            const int64_t rows   = tot / K;
            const size_t rb      = quant_row_bytes(ti.type, K);
            const uint64_t start = data_off + ti.off;
            if (rb == 0 || start > mmap_size_ || static_cast<uint64_t>(rb) * static_cast<uint64_t>(rows) > mmap_size_ - start) {
                err_out = "F32 tensor out of bounds: " + name;
                return false;
            }
            dst.resize(static_cast<size_t>(tot));
            const uint8_t* sp = mmap_base_ + start;
            for (int64_t r = 0; r < rows; ++r) {
                dequant_row_any(sp + static_cast<size_t>(r) * rb, ti.type, static_cast<int>(K),
                                dst.data() + static_cast<size_t>(r) * static_cast<size_t>(K));
            }
            return true;
        };

        const int H       = cfg_.n_embd;
        const int I       = cfg_.n_ff;
        const int q_dim   = cfg_.q_dim();
        const int kv_dim  = cfg_.kv_dim();
        const int hd      = cfg_.head_dim;
        const int cat_dim = cfg_.n_tap() * H;
        const int dyn_dim = cfg_.conv_dyn_dim();
        const int base_n  = cfg_.has_conv() ? (2 * cfg_.conv_kernel_size * H) : 0;

        // Global tensors
        if (!bind_mat("fc.weight", cat_dim, H, w_fc_)) return false;
        if (!read_f32_vec("enc.output_norm.weight", H, enc_output_norm_, /*required=*/false)) {
            if (!read_f32_vec("hidden_norm.weight", H, enc_output_norm_, /*required=*/true)) return false;
        }
        if (!read_f32_vec("output_norm.weight", H, output_norm_)) return false;

        if (cfg_.has_selector()) {
            const bool has_sel_tensors = (tmap.count("selector_hidden.weight") > 0) &&
                                         (tmap.count("selector_predecessor.weight") > 0) &&
                                         (tmap.count("selector_successor.weight") > 0);
            if (has_sel_tensors) {
                if (!bind_mat("selector_hidden.weight",      H, cfg_.selector_rank, w_sel_hidden_)) return false;
                if (!bind_mat("selector_predecessor.weight", cfg_.selector_rank, cfg_.vocab_size, w_sel_pred_)) return false;
                if (!bind_mat("selector_successor.weight",   cfg_.selector_rank, cfg_.vocab_size, w_sel_succ_)) return false;
            } else {
                cfg_.selector_rank = 0;
            }
        }

        // Per-layer tensors
        layers_.assign(static_cast<size_t>(cfg_.n_layer), LayerWeights{});
        for (int l = 0; l < cfg_.n_layer; ++l) {
            auto& LW = layers_[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            if (!read_f32_vec(p + "attn_norm.weight", H, LW.attn_norm)) return false;
            if (cfg_.has_conv()) {
                if (!read_f32_vec(p + "attn_conv_base", base_n, LW.attn_conv_base)) return false;
                if (!bind_mat(p + "attn_conv_proj.weight", H, dyn_dim, LW.attn_conv_proj)) return false;
            }
            if (!bind_mat(p + "attn_q.weight", H, q_dim, LW.wq)) return false;
            if (!bind_mat(p + "attn_k.weight", H, kv_dim, LW.wk)) return false;
            if (!bind_mat(p + "attn_v.weight", H, kv_dim, LW.wv)) return false;
            if (!read_f32_vec(p + "attn_q_norm.weight", hd, LW.q_norm)) return false;
            if (!read_f32_vec(p + "attn_k_norm.weight", hd, LW.k_norm)) return false;
            if (!bind_mat(p + "attn_output.weight", q_dim, H, LW.wo)) return false;

            if (!read_f32_vec(p + "ffn_norm.weight", H, LW.ffn_norm)) return false;
            if (cfg_.has_conv()) {
                if (!read_f32_vec(p + "ffn_conv_base", base_n, LW.ffn_conv_base)) return false;
                if (!bind_mat(p + "ffn_conv_proj.weight", H, dyn_dim, LW.ffn_conv_proj)) return false;
            }
            if (!bind_mat(p + "ffn_gate.weight", H, I, LW.wgate)) return false;
            if (!bind_mat(p + "ffn_up.weight",   H, I, LW.wup))   return false;
            if (!bind_mat(p + "ffn_down.weight", I, H, LW.wdown)) return false;
        }
        return true;
    }
};

} // namespace orochi::cpu_moe
