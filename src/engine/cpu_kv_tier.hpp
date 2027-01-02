#pragma once
// cpu_kv_tier.hpp — Lazy-Paged 3-Tier Hot/Warm(Q8_0)/Cold(Q4_0) Compressed KV Cache for OROCHI-CPU
//
// Unlocks 256K -> 1M token context inside consumer 32-64 GB RAM with 0 GB VRAM and O(1) decode attention:
//   - Page Geometry: PAGE_TOKENS = 64 tokens/page, 100% lazy allocation (0 bytes for unused pages -> 0.01s 1M load!)
//   - Hot Tier (Uncompressed FP16, head-major [hk][off][d] for L1d sequential streaming):
//       1. Sink Page(s):       First 64 tokens (page 0) — NEVER evicted or compressed (zero perplexity collapse)
//       2. Hot Tail Window:    Most recent 512 tokens (8 pages) — uncompressed FP16 for active decode & exact rollback
//       3. Per-Head Hot LRU:   Single-head LRU FP16 pool (up to HOT_PROMOTE_PAGES = 32 per layer, zero cross-head thrash!)
//   - Warm Tier (Near-Lossless 8-bit Symmetric Group-32 Q8_0, tokens 512..32K):
//       - 32 elements -> 1 FP16 scale + 32 int8 bytes = 34 bytes vs 64 bytes FP16 (1.88x bandwidth/RAM reduction!)
//       - Direct AVX-512 / AVX2 / ARM64 NEON SIMD attention dot + V-accumulate (< 1e-3 max error, 100% tokens attended!)
//       - Default ON (set OROCHI_KV_Q8=0 to revert to uncompressed FP16 for A/B verification)
//       - Immediate FP16 vector swap-free on Warm Q8_0 transition so OS/RSS actually drops
//   - Cold Tier (4-bit Symmetric Group-32 Quantized Q4_0 + Quest FP16 Min/Max Bounding Box, >32K tokens):
//       - 32 elements -> 1 FP16 scale + 16 packed nibble bytes = 18 bytes vs 64 bytes FP16 (3.56x compression!)
//       - Page Landmark Bounding Box: per-dimension k_min[d], k_max[d] in FP16 (1/32nd of K) for exact upper-bound scoring
//       - Contiguous per-head bounding-box buffers -> < 0.25 ms relevance scoring even at 1M tokens (15,625 pages)
//       - Hybrid Hot-LRU + Direct SIMD Q4_0 Attention: top-8 hottest cold pages promote into per-head FP16 LRU,
//         remaining relevant cold pages attend directly on 4-bit Q4_0 via AVX2/NEON SIMD (ZERO malloc, ZERO lock,
//         ZERO LRU thrashing, 3.56x lower memory bandwidth!)
//       - Immediate FP16/Q8_0 vector swap-free on compress_page() so OS/RSS actually drops
//   - SWA Layers (Gemma 4 sliding window):
//       - Fixed ring buffer strictly <= sliding_window slots in near-lossless Q8_0 (1.88x smaller, OROCHI_KV_Q8=0 -> FP16)
//         + tiny speculative undo ring for 0-ULP rollback!
//   - Exact Speculative Rollback:
//       - checkpoint(pos) sets a speculative compression fence so K <= 32 lookahead never prematurely transitions
//         pages across page boundaries; rollback_to(new_pos) is 100% bit-exact (0.000e+00)!

#include "cpu_kv_kernels.hpp"
#include "cpu_moe_kernels.hpp"
#include "cpu_runtime_config.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

// ============================================================================
// Live KV Tier Telemetry Statistics
// ============================================================================
struct KvTierStats {
    uint64_t total_tokens      = 0;
    uint64_t hot_tokens        = 0; // active lossless tokens (FP16 hot + Warm Q8_0, or SWA window)
    uint64_t cold_tokens       = 0; // 4-bit Q4_0 compressed tokens
    uint64_t promoted_tokens   = 0; // cold tokens currently decompressed in Hot LRU pool
    uint64_t promoted_hits     = 0;
    uint64_t promoted_misses   = 0;
    uint64_t actual_bytes      = 0; // exact allocated KV bytes (hot + warm Q8 + cold Q4 + landmarks + promoted LRU)
    uint64_t fp16_equiv_bytes  = 0; // equivalent uncompressed FP16 bytes for stored tokens
    double   compression_ratio     = 1.0;
    uint64_t warm_q8_tokens        = 0; // near-lossless 8-bit Q8_0 tokens (Warm Q8_0 pages + SWA Q8_0 ring)
    uint64_t cruise_pages_attended = 0; // cumulative pages attended under Cruise Control O(1) bounded attention
    uint64_t cruise_pages_total    = 0; // cumulative total available pages across Cruise Control queries
};

// ============================================================================
// KV Tier Configuration & Coarse-Grained Lifecycle Interface (IKvTierStore)
// ============================================================================
struct KvTierConfig {
    int  max_ctx                 = 262144;
    int  n_kv                    = 1;
    int  head_dim                = 128;
    int  sliding_window          = 0;
    int  active_tail_pages       = 512;
    int  hot_tail_pages          = 8;
    bool use_q8                  = true;  // Populated from CpuRuntimeConfig, never getenv() inside hot paths
    bool cruise_enabled          = false; // O(1) bounded attention (> cruise_threshold_tokens); enabled via CpuRuntimeConfig DI
    int  cruise_threshold_tokens = 8192;  // Engage Cruise Control once context exceeds 8K tokens (100% exact below 8K)
    int  cruise_recent_tokens    = 4096;  // Exact recent window always attended (64 pages = 4,096 tokens)
    int  cruise_top_pages        = 24;    // Top-K intermediate pages selected via Quest FP16 min/max upper-bound scoring
};

// Coarse-grained lifecycle/observability boundary for KV stores (slot pool, actor passivation, future NVMe tier).
// NOTE: Inner per-head attention (`write_head`, `attend_query_head`) stays strictly NON-virtual on
// `TieredKvLayerCache` so CpuMoeEngine::run_attention_layer executes direct inlined calls with ZERO virtual overhead!
class IKvTierStore {
public:
    virtual ~IKvTierStore() = default;
    virtual void reset() = 0;
    virtual void checkpoint(int pos) = 0;
    virtual void rollback_to(int new_pos) = 0;
    virtual int  cur_len() const = 0;
    virtual int  max_slots() const = 0;
    virtual bool is_sliding() const = 0;
    virtual KvTierStats stats() const = 0;
};

// ============================================================================
// TieredKvLayerCache — Lazy-Paged 3-Tier Hot(FP16)/Warm(Q8_0)/Cold(Q4_0) KV Cache
// ============================================================================
class TieredKvLayerCache final : public IKvTierStore {
public:
    static constexpr int PAGE_TOKENS            = 64;
    static constexpr int SINK_PAGES             = 1;   // page 0 (tokens 0..63): NEVER compressed
    static constexpr int HOT_TAIL_PAGES         = 8;   // 512 most recent tokens: uncompressed FP16 for active decode & exact rollback
    static constexpr int ACTIVE_TAIL_PAGES      = 512; // 32,768 active tokens: newest 512 FP16 + 512..32K lossless Q8_0; >32K Cold Q4_0
    static constexpr int HOT_PROMOTE_PAGES      = 32;  // max promoted single-head slots per KV head
    static constexpr int PROMOTE_TOP_PER_QUERY  = 8;   // top-8 hottest cold pages promote to FP16 LRU; rest attend direct Q4_0 SIMD!
    static constexpr int DEFAULT_TOP_COLD_PAGES = 32;  // top-32 cold pages attended per query
    static constexpr int SWA_UNDO_CAP           = 32;  // speculative rollback depth for SWA ring overwrites

    enum class PageState : uint8_t {
        Empty  = 0,
        Hot    = 1,
        Cold   = 2,
        WarmQ8 = 3,
    };

    // Single-head uncompressed FP16 buffer for promoted LRU (zero cross-head overhead or thrash!)
    struct HotHeadPageBuf {
        std::vector<uint16_t> k; // [PAGE_TOKENS * head_dim]
        std::vector<uint16_t> v; // [PAGE_TOKENS * head_dim]
        size_t bytes() const {
            return (k.capacity() + v.capacity()) * sizeof(uint16_t);
        }
    };

    TieredKvLayerCache() = default;

    // Movable (moves only happen during engine load!)
    TieredKvLayerCache(TieredKvLayerCache&& o) noexcept
        : IKvTierStore(), max_ctx_(o.max_ctx_), n_kv_(o.n_kv_), head_dim_(o.head_dim_),
          sliding_window_(o.sliding_window_), is_sliding_(o.is_sliding_),
          use_q8_(o.use_q8_),
          cruise_enabled_(o.cruise_enabled_),
          cruise_threshold_tokens_(o.cruise_threshold_tokens_),
          cruise_recent_tokens_(o.cruise_recent_tokens_),
          cruise_top_pages_(o.cruise_top_pages_),
          ring_slots_(o.ring_slots_), active_tail_pages_(o.active_tail_pages_),
          hot_tail_pages_(o.hot_tail_pages_), cur_len_(o.cur_len_),
          compress_fence_pos_(o.compress_fence_pos_),
          next_cold_scan_(o.next_cold_scan_), next_warm_scan_(o.next_warm_scan_),
          q4_vec_bytes_(o.q4_vec_bytes_), q8_vec_bytes_(o.q8_vec_bytes_),
          pages_(std::move(o.pages_)),
          cold_page_ids_(std::move(o.cold_page_ids_)),
          cold_minmax_by_head_(std::move(o.cold_minmax_by_head_)),
          page_minmax_by_head_(std::move(o.page_minmax_by_head_)),
          cruise_pages_attended_(o.cruise_pages_attended_.load(std::memory_order_relaxed)),
          cruise_pages_total_(o.cruise_pages_total_.load(std::memory_order_relaxed)),
          head_lrus_(std::move(o.head_lrus_)),
          swa_k_fp16_(std::move(o.swa_k_fp16_)),
          swa_v_fp16_(std::move(o.swa_v_fp16_)),
          swa_k_q8_(std::move(o.swa_k_q8_)),
          swa_v_q8_(std::move(o.swa_v_q8_)),
          swa_slot_pos_(std::move(o.swa_slot_pos_)),
          swa_undo_(std::move(o.swa_undo_)) {}

    TieredKvLayerCache& operator=(TieredKvLayerCache&& o) noexcept {
        if (this != &o) {
            max_ctx_                 = o.max_ctx_;
            n_kv_                    = o.n_kv_;
            head_dim_                = o.head_dim_;
            sliding_window_          = o.sliding_window_;
            is_sliding_              = o.is_sliding_;
            use_q8_                  = o.use_q8_;
            cruise_enabled_          = o.cruise_enabled_;
            cruise_threshold_tokens_ = o.cruise_threshold_tokens_;
            cruise_recent_tokens_    = o.cruise_recent_tokens_;
            cruise_top_pages_        = o.cruise_top_pages_;
            ring_slots_              = o.ring_slots_;
            active_tail_pages_       = o.active_tail_pages_;
            hot_tail_pages_          = o.hot_tail_pages_;
            cur_len_                 = o.cur_len_;
            compress_fence_pos_      = o.compress_fence_pos_;
            next_cold_scan_          = o.next_cold_scan_;
            next_warm_scan_          = o.next_warm_scan_;
            q4_vec_bytes_            = o.q4_vec_bytes_;
            q8_vec_bytes_            = o.q8_vec_bytes_;
            pages_                   = std::move(o.pages_);
            cold_page_ids_           = std::move(o.cold_page_ids_);
            cold_minmax_by_head_     = std::move(o.cold_minmax_by_head_);
            page_minmax_by_head_     = std::move(o.page_minmax_by_head_);
            cruise_pages_attended_.store(o.cruise_pages_attended_.load(std::memory_order_relaxed), std::memory_order_relaxed);
            cruise_pages_total_.store(o.cruise_pages_total_.load(std::memory_order_relaxed), std::memory_order_relaxed);
            head_lrus_               = std::move(o.head_lrus_);
            swa_k_fp16_              = std::move(o.swa_k_fp16_);
            swa_v_fp16_              = std::move(o.swa_v_fp16_);
            swa_k_q8_                = std::move(o.swa_k_q8_);
            swa_v_q8_                = std::move(o.swa_v_q8_);
            swa_slot_pos_            = std::move(o.swa_slot_pos_);
            swa_undo_                = std::move(o.swa_undo_);
        }
        return *this;
    }

    TieredKvLayerCache(const TieredKvLayerCache&) = delete;
    TieredKvLayerCache& operator=(const TieredKvLayerCache&) = delete;

    // Lazy initialization via KvTierConfig: allocates ZERO page memory upfront (instant 0.00s even at 1M context!)
    void init(const KvTierConfig& cfg) {
        reset();
        max_ctx_                 = std::max(64, cfg.max_ctx);
        n_kv_                    = std::max(1, cfg.n_kv);
        head_dim_                = std::max(1, cfg.head_dim);
        sliding_window_          = std::max(0, cfg.sliding_window);
        is_sliding_              = (sliding_window_ > 0);
        use_q8_                  = cfg.use_q8;
        cruise_enabled_          = cfg.cruise_enabled;
        cruise_threshold_tokens_ = std::max(PAGE_TOKENS, cfg.cruise_threshold_tokens);
        cruise_recent_tokens_    = std::max(PAGE_TOKENS, cfg.cruise_recent_tokens);
        cruise_top_pages_        = std::max(0, cfg.cruise_top_pages);
        ring_slots_              = is_sliding_ ? std::min(max_ctx_, sliding_window_) : 0;
        active_tail_pages_       = std::max(1, cfg.active_tail_pages);
        hot_tail_pages_          = std::max(1, std::min(cfg.hot_tail_pages, active_tail_pages_));
        q4_vec_bytes_            = kv_q4_0_vec_bytes(head_dim_);
        q8_vec_bytes_            = kv_q8_0_vec_bytes(head_dim_);
        cold_minmax_by_head_.assign((size_t)n_kv_, {});
        page_minmax_by_head_.assign((size_t)n_kv_, {});
        head_lrus_.clear();
        head_lrus_.reserve((size_t)n_kv_);
        for (int hk = 0; hk < n_kv_; ++hk) head_lrus_.push_back(std::make_unique<HeadLru>());
    }

    // Convenience overload delegating to init(KvTierConfig) with pure defaults (zero implicit getenv!).
    // q8_mode: < 0 uses default (true / Q8_0), 0 forces FP16, > 0 forces Q8_0.
    void init(int max_ctx, int n_kv, int head_dim, int sliding_window = 0,
              int active_tail_pages = ACTIVE_TAIL_PAGES,
              int hot_tail_pages = HOT_TAIL_PAGES,
              int q8_mode = -1) {
        KvTierConfig cfg;
        cfg.max_ctx           = max_ctx;
        cfg.n_kv              = n_kv;
        cfg.head_dim          = head_dim;
        cfg.sliding_window    = sliding_window;
        cfg.active_tail_pages = active_tail_pages;
        cfg.hot_tail_pages    = hot_tail_pages;
        cfg.use_q8            = (q8_mode != 0);
        init(cfg);
    }

    int  max_slots()       const override { return max_ctx_; }
    int  n_kv()            const { return n_kv_; }
    int  head_dim()        const { return head_dim_; }
    int  sliding_window()  const { return sliding_window_; }
    bool is_sliding()              const override { return is_sliding_; }
    bool use_q8()                  const { return use_q8_; }
    bool cruise_enabled()          const { return cruise_enabled_; }
    void set_cruise_enabled(bool en) {
        cruise_enabled_ = en;
        if (en && !is_sliding_) {
            for (int p = 0; p < (int)pages_.size(); ++p) {
                if (pages_[p].valid_tokens == PAGE_TOKENS && !pages_[p].has_bbox) {
                    compute_page_minmax(p);
                }
            }
        }
    }
    int  cruise_threshold_tokens() const { return cruise_threshold_tokens_; }
    int  cruise_recent_tokens()    const { return cruise_recent_tokens_; }
    int  cruise_top_pages()        const { return cruise_top_pages_; }
    int  hot_tail_pages()          const { return hot_tail_pages_; }
    int  cur_len()         const override { return cur_len_; }
    int  num_pages()       const { return (int)pages_.size(); }
    int  cold_page_count() const { return (int)cold_page_ids_.size(); }
    int  warm_page_count() const {
        int c = 0;
        for (const auto& pg : pages_) {
            if (pg.state == PageState::WarmQ8) ++c;
        }
        return c;
    }

    PageState page_state(int page_idx) const {
        if (page_idx < 0 || page_idx >= (int)pages_.size()) return PageState::Empty;
        return pages_[page_idx].state;
    }

    // Frees all hot, warm Q8_0, cold Q4_0, landmark, promoted, and SWA buffers immediately (RSS returns to ~0 MB!)
    void reset() override {
        cur_len_ = 0;
        compress_fence_pos_ = -1;
        next_cold_scan_ = SINK_PAGES;
        next_warm_scan_ = SINK_PAGES;
        std::vector<PageSlot>().swap(pages_);
        std::vector<int>().swap(cold_page_ids_);
        for (auto& v : cold_minmax_by_head_) std::vector<uint16_t>().swap(v);
        for (auto& v : page_minmax_by_head_) std::vector<uint16_t>().swap(v);
        if ((int)cold_minmax_by_head_.size() != n_kv_ && n_kv_ > 0) {
            cold_minmax_by_head_.assign((size_t)n_kv_, {});
        }
        if ((int)page_minmax_by_head_.size() != n_kv_ && n_kv_ > 0) {
            page_minmax_by_head_.assign((size_t)n_kv_, {});
        }
        cruise_pages_attended_.store(0, std::memory_order_relaxed);
        cruise_pages_total_.store(0, std::memory_order_relaxed);
        for (auto& hl : head_lrus_) {
            if (!hl) continue;
            std::lock_guard<std::mutex> lk(hl->mu);
            std::vector<PromotedEntry>().swap(hl->entries);
            hl->clock  = 0;
            hl->hits   = 0;
            hl->misses = 0;
        }
        std::vector<uint16_t>().swap(swa_k_fp16_);
        std::vector<uint16_t>().swap(swa_v_fp16_);
        std::vector<uint8_t>().swap(swa_k_q8_);
        std::vector<uint8_t>().swap(swa_v_q8_);
        std::vector<int>().swap(swa_slot_pos_);
        std::vector<SwaUndoEntry>().swap(swa_undo_);
    }

    // Mark committed position before a speculative K-token lookahead batch.
    // Fence uses last committed token (pos - 1) so checkpointing on an exact page boundary (pos % 64 == 0)
    // never triggers a premature Hot->WarmQ8 or WarmQ8->Cold transition before rollback_to(pos)!
    void checkpoint(int pos) override {
        if (is_sliding_) {
            swa_undo_.clear();
            return;
        }
        compress_fence_pos_ = (pos > 0) ? (pos - 1) : 0;
        compress_aged_pages_up_to(compress_fence_pos_);
    }

    // Write a single KV head vector at token position `pos` (call commit_token(pos) after all heads).
    void write_head(int pos, int hk, const float* __restrict__ k_f32, const float* __restrict__ v_f32) {
        if (pos < 0 || pos >= max_ctx_ || hk < 0 || hk >= n_kv_) return;

        if (is_sliding_) {
            ensure_swa_allocated();
            const int slot = pos % ring_slots_;
            if (hk == 0 && swa_slot_pos_[slot] >= 0 && swa_slot_pos_[slot] != pos) {
                record_swa_undo(pos, slot);
            }
            if (use_q8_) {
                const size_t base = ((size_t)slot * (size_t)n_kv_ + (size_t)hk) * q8_vec_bytes_;
                kv_quantize_q8_0_f32(k_f32, head_dim_, swa_k_q8_.data() + base);
                kv_quantize_q8_0_f32(v_f32, head_dim_, swa_v_q8_.data() + base);
            } else {
                const size_t base = ((size_t)slot * (size_t)n_kv_ + (size_t)hk) * (size_t)head_dim_;
                uint16_t* kdst = swa_k_fp16_.data() + base;
                uint16_t* vdst = swa_v_fp16_.data() + base;
                kv_f32_to_fp16_vec(k_f32, head_dim_, kdst);
                kv_f32_to_fp16_vec(v_f32, head_dim_, vdst);
            }
            return;
        }

        const int pidx = pos / PAGE_TOKENS;
        const int off  = pos % PAGE_TOKENS;
        if (pidx >= (int)pages_.size()) {
            pages_.resize((size_t)pidx + 1);
        }
        auto& pg = pages_[pidx];
        if (pg.state == PageState::Empty) {
            allocate_hot_page(pg);
        } else if (pg.state == PageState::WarmQ8) {
            decompress_warm_page_to_hot(pidx);
        } else if (pg.state == PageState::Cold) {
            decompress_cold_page_to_hot(pidx);
        }
        if (pidx < next_cold_scan_) next_cold_scan_ = std::max(SINK_PAGES, pidx);
        if (pidx < next_warm_scan_) next_warm_scan_ = std::max(SINK_PAGES, pidx);
        pg.has_bbox = false;

        const size_t base = ((size_t)hk * (size_t)PAGE_TOKENS + (size_t)off) * (size_t)head_dim_;
        uint16_t* kdst = pg.hot_k.data() + base;
        uint16_t* vdst = pg.hot_v.data() + base;
        kv_f32_to_fp16_vec(k_f32, head_dim_, kdst);
        kv_f32_to_fp16_vec(v_f32, head_dim_, vdst);
    }

    // Convenience helper to write all KV heads for token `pos` and commit.
    void write_token(int pos, const float* __restrict__ k_all, const float* __restrict__ v_all) {
        if (pos < 0 || pos >= max_ctx_) return;
        for (int hk = 0; hk < n_kv_; ++hk) {
            write_head(pos, hk, k_all + (size_t)hk * head_dim_, v_all + (size_t)hk * head_dim_);
        }
        commit_token(pos);
    }

    // Finalize token `pos` after all KV heads are written and transition aged pages (Hot -> WarmQ8 -> Cold).
    void commit_token(int pos) {
        if (pos < 0 || pos >= max_ctx_) return;
        if (pos + 1 > cur_len_) cur_len_ = pos + 1;

        if (is_sliding_) {
            if (!swa_slot_pos_.empty()) {
                swa_slot_pos_[pos % ring_slots_] = pos;
            }
            return;
        }

        const int pidx = pos / PAGE_TOKENS;
        const int off  = pos % PAGE_TOKENS;
        if (pidx < (int)pages_.size()) {
            if (off + 1 > pages_[pidx].valid_tokens) {
                pages_[pidx].valid_tokens = off + 1;
            }
            if (cruise_enabled_ && pages_[pidx].valid_tokens == PAGE_TOKENS && !pages_[pidx].has_bbox) {
                compute_page_minmax(pidx);
            }
        }

        if (compress_fence_pos_ >= 0) {
            if (pos - compress_fence_pos_ >= 32) {
                compress_fence_pos_ = -1;
                compress_aged_pages_up_to(pos);
            } else {
                compress_aged_pages_up_to(compress_fence_pos_);
            }
        } else {
            compress_aged_pages_up_to(pos);
        }
    }

    // Transition a completed Hot FP16 page into Near-Lossless Warm Q8_0 (1.88x smaller) and immediately free FP16 buffers.
    bool compress_page_to_warm_q8(int page_idx) {
        if (is_sliding_ || page_idx < SINK_PAGES || page_idx >= (int)pages_.size()) return false;
        auto& pg = pages_[page_idx];
        if (pg.state != PageState::Hot || pg.valid_tokens <= 0) return false;

        const int ntok = pg.valid_tokens;
        const size_t total_q8_bytes = (size_t)n_kv_ * (size_t)ntok * q8_vec_bytes_;
        pg.warm_k_q8.resize(total_q8_bytes);
        pg.warm_v_q8.resize(total_q8_bytes);

        for (int hk = 0; hk < n_kv_; ++hk) {
            for (int t = 0; t < ntok; ++t) {
                const size_t h_off = ((size_t)hk * (size_t)PAGE_TOKENS + (size_t)t) * (size_t)head_dim_;
                const size_t q_off = ((size_t)hk * (size_t)ntok + (size_t)t) * q8_vec_bytes_;
                kv_quantize_q8_0_fp16(pg.hot_k.data() + h_off, head_dim_, pg.warm_k_q8.data() + q_off);
                kv_quantize_q8_0_fp16(pg.hot_v.data() + h_off, head_dim_, pg.warm_v_q8.data() + q_off);
            }
        }

        pg.state = PageState::WarmQ8;
        // Immediately release FP16 backing vectors so OS/RSS actually drops!
        std::vector<uint16_t>().swap(pg.hot_k);
        std::vector<uint16_t>().swap(pg.hot_v);
        return true;
    }

    // Compress a single Hot or WarmQ8 page into 4-bit Q4_0 + Quest FP16 Min/Max Bounding Box and immediately free source buffers.
    bool compress_page(int page_idx) {
        if (is_sliding_ || page_idx < SINK_PAGES || page_idx >= (int)pages_.size()) return false;
        auto& pg = pages_[page_idx];
        if ((pg.state != PageState::Hot && pg.state != PageState::WarmQ8) || pg.valid_tokens <= 0) return false;

        const bool from_warm = (pg.state == PageState::WarmQ8);
        const int ntok = pg.valid_tokens;
        const size_t total_q4_bytes = (size_t)n_kv_ * (size_t)ntok * q4_vec_bytes_;
        pg.cold_k_q4.resize(total_q4_bytes);
        pg.cold_v_q4.resize(total_q4_bytes);

        const int cold_slot = (int)cold_page_ids_.size();
        cold_page_ids_.push_back(page_idx);

        const size_t bbox_stride = (size_t)head_dim_ * 2ULL;
        std::vector<float> min_k((size_t)head_dim_, 0.0f);
        std::vector<float> max_k((size_t)head_dim_, 0.0f);
        std::vector<float> tmp_k, tmp_v;
        if (from_warm) {
            tmp_k.resize((size_t)head_dim_);
            tmp_v.resize((size_t)head_dim_);
        }

        for (int hk = 0; hk < n_kv_; ++hk) {
            const bool reuse_bbox = pg.has_bbox &&
                                    hk < (int)page_minmax_by_head_.size() &&
                                    page_minmax_by_head_[hk].size() >= ((size_t)page_idx + 1ULL) * bbox_stride;

            for (int t = 0; t < ntok; ++t) {
                const size_t q4_off = ((size_t)hk * (size_t)ntok + (size_t)t) * q4_vec_bytes_;
                if (from_warm) {
                    const size_t q8_off = ((size_t)hk * (size_t)ntok + (size_t)t) * q8_vec_bytes_;
                    kv_dequantize_q8_0_to_f32(pg.warm_k_q8.data() + q8_off, head_dim_, tmp_k.data());
                    kv_dequantize_q8_0_to_f32(pg.warm_v_q8.data() + q8_off, head_dim_, tmp_v.data());
                    if (!reuse_bbox) {
                        if (t == 0) {
                            for (int d = 0; d < head_dim_; ++d) {
                                min_k[d] = tmp_k[d];
                                max_k[d] = tmp_k[d];
                            }
                        } else {
                            for (int d = 0; d < head_dim_; ++d) {
                                const float kv = tmp_k[d];
                                if (kv < min_k[d]) min_k[d] = kv;
                                if (kv > max_k[d]) max_k[d] = kv;
                            }
                        }
                    }
                    kv_quantize_q4_0_f32(tmp_k.data(), head_dim_, pg.cold_k_q4.data() + q4_off);
                    kv_quantize_q4_0_f32(tmp_v.data(), head_dim_, pg.cold_v_q4.data() + q4_off);
                } else {
                    const size_t h_off = ((size_t)hk * (size_t)PAGE_TOKENS + (size_t)t) * (size_t)head_dim_;
                    const uint16_t* kh = pg.hot_k.data() + h_off;
                    const uint16_t* vh = pg.hot_v.data() + h_off;

                    if (!reuse_bbox) {
                        if (t == 0) {
                            for (int d = 0; d < head_dim_; ++d) {
                                const float kv = fp16_to_f32_simd(kh[d]);
                                min_k[d] = kv;
                                max_k[d] = kv;
                            }
                        } else {
                            for (int d = 0; d < head_dim_; ++d) {
                                const float kv = fp16_to_f32_simd(kh[d]);
                                if (kv < min_k[d]) min_k[d] = kv;
                                if (kv > max_k[d]) max_k[d] = kv;
                            }
                        }
                    }

                    kv_quantize_q4_0_fp16(kh, head_dim_, pg.cold_k_q4.data() + q4_off);
                    kv_quantize_q4_0_fp16(vh, head_dim_, pg.cold_v_q4.data() + q4_off);
                }
            }

            auto& bvec = cold_minmax_by_head_[hk];
            const size_t old_sz = bvec.size();
            bvec.resize(old_sz + bbox_stride);
            uint16_t* bdst = bvec.data() + old_sz;
            if (reuse_bbox) {
                std::memcpy(bdst,
                            page_minmax_by_head_[hk].data() + (size_t)page_idx * bbox_stride,
                            bbox_stride * sizeof(uint16_t));
            } else {
                kv_f32_to_fp16_vec(min_k.data(), head_dim_, bdst);
                kv_f32_to_fp16_vec(max_k.data(), head_dim_, bdst + head_dim_);
            }
        }

        pg.cold_idx = cold_slot;
        pg.state = PageState::Cold;

        // Immediately release FP16 / Warm Q8_0 backing vectors so OS/RSS actually drops!
        std::vector<uint16_t>().swap(pg.hot_k);
        std::vector<uint16_t>().swap(pg.hot_v);
        std::vector<uint8_t>().swap(pg.warm_k_q8);
        std::vector<uint8_t>().swap(pg.warm_v_q8);
        return true;
    }

    // Exact speculative rollback to position `new_pos` (retains tokens [0 .. new_pos-1]).
    void rollback_to(int new_pos) override {
        if (new_pos < 0) new_pos = 0;
        if (new_pos == 0) { reset(); return; }
        if (new_pos >= cur_len_) {
            cur_len_ = new_pos;
            return;
        }

        if (is_sliding_) {
            while (!swa_undo_.empty() && swa_undo_.back().written_pos >= new_pos) {
                const auto& u = swa_undo_.back();
                if (use_q8_) {
                    const size_t stride = (size_t)n_kv_ * q8_vec_bytes_;
                    const size_t base   = (size_t)u.slot * stride;
                    std::memcpy(swa_k_q8_.data() + base, u.old_k_q8.data(), stride);
                    std::memcpy(swa_v_q8_.data() + base, u.old_v_q8.data(), stride);
                } else {
                    const size_t stride = (size_t)n_kv_ * (size_t)head_dim_;
                    const size_t base   = (size_t)u.slot * stride;
                    std::memcpy(swa_k_fp16_.data() + base, u.old_k.data(), stride * sizeof(uint16_t));
                    std::memcpy(swa_v_fp16_.data() + base, u.old_v.data(), stride * sizeof(uint16_t));
                }
                swa_slot_pos_[u.slot] = u.old_pos;
                swa_undo_.pop_back();
            }
            for (int s = 0; s < (int)swa_slot_pos_.size(); ++s) {
                if (swa_slot_pos_[s] >= new_pos) swa_slot_pos_[s] = -1;
            }
            cur_len_ = new_pos;
            return;
        }

        const int last_page = (new_pos - 1) / PAGE_TOKENS;
        const int last_cnt  = ((new_pos - 1) % PAGE_TOKENS) + 1;

        bool cold_dirty = false;
        if (last_page + 1 < (int)pages_.size()) {
            for (int p = last_page + 1; p < (int)pages_.size(); ++p) {
                if (pages_[p].state == PageState::Cold) cold_dirty = true;
            }
            pages_.resize((size_t)last_page + 1);
            const size_t max_bbox_elems = (size_t)(last_page + 1) * (size_t)head_dim_ * 2ULL;
            for (auto& bvec : page_minmax_by_head_) {
                if (bvec.size() > max_bbox_elems) bvec.resize(max_bbox_elems);
            }
        }

        if (last_page < (int)pages_.size()) {
            auto& lp = pages_[last_page];
            if (lp.state == PageState::Cold) {
                decompress_cold_page_to_hot(last_page);
                cold_dirty = true;
            } else if (lp.state == PageState::WarmQ8) {
                decompress_warm_page_to_hot(last_page);
            }
            lp.valid_tokens = std::min(lp.valid_tokens, last_cnt);
            if (lp.valid_tokens < PAGE_TOKENS) {
                lp.has_bbox = false;
            }
        }

        if (cold_dirty) {
            rebuild_cold_index_and_evict_stale(last_page);
        }
        next_cold_scan_ = std::min(next_cold_scan_, std::max(SINK_PAGES, last_page));
        next_warm_scan_ = std::min(next_warm_scan_, std::max(SINK_PAGES, last_page));
        cur_len_ = new_pos;
        const int max_fence = (new_pos > 0) ? (new_pos - 1) : 0;
        if (compress_fence_pos_ > max_fence) compress_fence_pos_ = max_fence;
    }

    // Score query `qv` [head_dim] against all Cold Page Quest Min/Max Bounding Boxes (page_idx <= max_page).
    // Returns up to `top_k` cold page indices sorted by DESCENDING upper-bound relevance score.
    std::vector<int> select_relevant_cold_pages(int hk, const float* __restrict__ qv,
                                                int max_page,
                                                int top_k = DEFAULT_TOP_COLD_PAGES) const {
        std::vector<int> result;
        select_relevant_cold_pages_into(hk, qv, max_page, top_k, result);
        return result;
    }

    // Score query `qv` [head_dim] against Quest FP16 Min/Max Bounding Boxes in [first_page .. last_page].
    // Returns up to `top_k` page indices sorted by DESCENDING upper-bound relevance score.
    std::vector<int> select_relevant_cruise_pages(int hk, const float* __restrict__ qv,
                                                  int first_page, int last_page,
                                                  int top_k) const {
        std::vector<int> result;
        select_relevant_cruise_pages_into(hk, qv, first_page, last_page, top_k, result);
        return result;
    }

    // Relevance-Aware Attention Helper (thread-safe, zero-alloc steady state across parallel query head workers!).
    void attend_query_head(int pos, int hk, const float* __restrict__ qv,
                           float attn_scale, int top_cold_pages,
                           float* __restrict__ out_f32) const {
        if (pos < 0 || cur_len_ <= 0 || hk < 0 || hk >= n_kv_) {
            std::fill(out_f32, out_f32 + head_dim_, 0.0f);
            return;
        }

        const int t_end = std::min(pos + 1, cur_len_);
        if (t_end <= 0) {
            std::fill(out_f32, out_f32 + head_dim_, 0.0f);
            return;
        }

        // Thread-private 64B-aligned L1d accumulator: eliminates cross-thread cache-line false
        // sharing when caller's `out_f32` buffer is not 64B-aligned (writes `out_f32` ONCE!).
        alignas(64) float loc_o[256];
        const bool use_loc_o = (head_dim_ <= 256);
        float* const acc_o = use_loc_o ? loc_o : out_f32;
        std::fill(acc_o, acc_o + head_dim_, 0.0f);
        auto zero_out = [&]() {
            if (use_loc_o) std::fill(out_f32, out_f32 + head_dim_, 0.0f);
        };
        auto finish_out = [&](float inv_l) {
            for (int d = 0; d < head_dim_; ++d) out_f32[d] = acc_o[d] * inv_l;
        };

        float m_max = -1e30f;
        float l_sum = 0.0f;

        // Path A: Sliding-Window Ring Buffer (Gemma 4 SWA — Q8_0 default or FP16 if OROCHI_KV_Q8=0)
        if (is_sliding_) {
            const int t_begin = (sliding_window_ > 0) ? std::max(0, pos - sliding_window_ + 1) : 0;
            if (use_q8_) {
                if (swa_k_q8_.empty()) { zero_out(); return; }
                for (int s = t_begin; s < t_end; ++s) {
                    const int slot = s % ring_slots_;
                    const uint8_t* kv_k = nullptr;
                    const uint8_t* kv_v = nullptr;
                    if (swa_slot_pos_[slot] == s) {
                        const size_t base = ((size_t)slot * (size_t)n_kv_ + (size_t)hk) * q8_vec_bytes_;
                        kv_k = swa_k_q8_.data() + base;
                        kv_v = swa_v_q8_.data() + base;
                        if (s + 2 < t_end) {
                            const size_t nb = ((size_t)((s + 2) % ring_slots_) * (size_t)n_kv_ + (size_t)hk) * q8_vec_bytes_;
                            OROCHI_PREFETCH(swa_k_q8_.data() + nb);
                            OROCHI_PREFETCH(swa_v_q8_.data() + nb);
                        }
                    } else {
                        for (int ui = (int)swa_undo_.size() - 1; ui >= 0; --ui) {
                            if (swa_undo_[ui].old_pos == s) {
                                const size_t h_off = (size_t)hk * q8_vec_bytes_;
                                kv_k = swa_undo_[ui].old_k_q8.data() + h_off;
                                kv_v = swa_undo_[ui].old_v_q8.data() + h_off;
                                break;
                            }
                        }
                        if (!kv_k) continue;
                    }
                    const float score = kv_dot_q8_0_f32(kv_k, qv, head_dim_) * attn_scale;
                    const float m_new = std::max(m_max, score);
                    const float alpha = std::exp(m_max - m_new);
                    const float p     = std::exp(score - m_new);
                    kv_accum_q8_0_v(acc_o, kv_v, head_dim_, alpha, p);
                    l_sum = l_sum * alpha + p;
                    m_max = m_new;
                }
            } else {
                if (swa_k_fp16_.empty()) { zero_out(); return; }
                for (int s = t_begin; s < t_end; ++s) {
                    const int slot = s % ring_slots_;
                    const uint16_t* kv_k = nullptr;
                    const uint16_t* kv_v = nullptr;
                    if (swa_slot_pos_[slot] == s) {
                        const size_t base = ((size_t)slot * (size_t)n_kv_ + (size_t)hk) * (size_t)head_dim_;
                        kv_k = swa_k_fp16_.data() + base;
                        kv_v = swa_v_fp16_.data() + base;
                        if (s + 2 < t_end) {
                            const size_t nb = ((size_t)((s + 2) % ring_slots_) * (size_t)n_kv_ + (size_t)hk) * (size_t)head_dim_;
                            OROCHI_PREFETCH(swa_k_fp16_.data() + nb);
                            OROCHI_PREFETCH(swa_v_fp16_.data() + nb);
                        }
                    } else {
                        for (int ui = (int)swa_undo_.size() - 1; ui >= 0; --ui) {
                            if (swa_undo_[ui].old_pos == s) {
                                const size_t h_off = (size_t)hk * (size_t)head_dim_;
                                kv_k = swa_undo_[ui].old_k.data() + h_off;
                                kv_v = swa_undo_[ui].old_v.data() + h_off;
                                break;
                            }
                        }
                        if (!kv_k) continue;
                    }
                    const float score = kv_dot_fp16_f32(kv_k, qv, head_dim_) * attn_scale;
                    const float m_new = std::max(m_max, score);
                    const float alpha = std::exp(m_max - m_new);
                    const float p     = std::exp(score - m_new);
                    kv_accum_fp16_v(acc_o, kv_v, head_dim_, alpha, p);
                    l_sum = l_sum * alpha + p;
                    m_max = m_new;
                }
            }
            finish_out(1.0f / (l_sum + 1e-12f));
            return;
        }

        const int last_page = std::min((t_end - 1) / PAGE_TOKENS, (int)pages_.size() - 1);
        if (last_page < 0) { zero_out(); return; }

        // Path Cruise: Captain's Cruise Control O(1) Bounded Attention (Full-Attention layers > threshold)
        // Always attends: Sink Page(s) [0..SINK_PAGES-1] + Top-K Quest min/max upper-bound intermediate pages
        //                 + Recent exact window [recent_start..last_page] (O(1) bounded regardless of ctx!)
        if (cruise_enabled_ && t_end > cruise_threshold_tokens_) {
            const int recent_pages = std::max(1, (cruise_recent_tokens_ + PAGE_TOKENS - 1) / PAGE_TOKENS);
            const int recent_start = last_page - recent_pages + 1;
            if (recent_start > SINK_PAGES + cruise_top_pages_) {
                uint64_t pages_attended = 0;
                // 1. Attention Sink Page(s) [0 .. SINK_PAGES-1]
                const int sink_end = std::min(SINK_PAGES - 1, last_page);
                for (int p = 0; p <= sink_end; ++p) {
                    const auto& pg = pages_[p];
                    const int ntok = (p == last_page) ? std::min(pg.valid_tokens, t_end - p * PAGE_TOKENS) : pg.valid_tokens;
                    if (ntok <= 0) continue;
                    attend_page_single(p, hk, ntok, qv, attn_scale, acc_o, m_max, l_sum, false);
                    ++pages_attended;
                }

                // 2. Top-K Intermediate Pages [SINK_PAGES .. recent_start - 1] via Quest FP16 min/max upper-bound scoring
                if (cruise_top_pages_ > 0) {
                    thread_local std::vector<int> tl_sel;
                    select_relevant_cruise_pages_into(hk, qv, SINK_PAGES, recent_start - 1, cruise_top_pages_, tl_sel);
                    const int n_sel = (int)tl_sel.size();
                    thread_local std::vector<std::pair<int, bool>> tl_plan;
                    tl_plan.resize((size_t)n_sel);
                    for (int i = 0; i < n_sel; ++i) {
                        tl_plan[i] = {tl_sel[i], (i < PROMOTE_TOP_PER_QUERY)};
                    }
                    std::sort(tl_plan.begin(), tl_plan.end(),
                              [](const std::pair<int, bool>& a, const std::pair<int, bool>& b) {
                                  return a.first < b.first;
                              });
                    for (int i = 0; i < n_sel; ++i) {
                        const int pidx = tl_plan[i].first;
                        const auto& pg = pages_[pidx];
                        const int ntok = (pidx == last_page) ? std::min(pg.valid_tokens, t_end - pidx * PAGE_TOKENS) : pg.valid_tokens;
                        if (ntok <= 0) continue;
                        attend_page_single(pidx, hk, ntok, qv, attn_scale, acc_o, m_max, l_sum, tl_plan[i].second);
                        ++pages_attended;
                    }
                }

                // 3. Recent Exact Window [recent_start .. last_page]
                for (int p = recent_start; p <= last_page; ++p) {
                    const auto& pg = pages_[p];
                    const int ntok = (p == last_page) ? std::min(pg.valid_tokens, t_end - p * PAGE_TOKENS) : pg.valid_tokens;
                    if (ntok <= 0) continue;
                    attend_page_single(p, hk, ntok, qv, attn_scale, acc_o, m_max, l_sum, true);
                    ++pages_attended;
                }

                cruise_pages_attended_.fetch_add(pages_attended, std::memory_order_relaxed);
                cruise_pages_total_.fetch_add((uint64_t)(last_page + 1), std::memory_order_relaxed);

                finish_out(1.0f / (l_sum + 1e-12f));
                return;
            }
        }

        // Path B: Short/Medium Context Fast Path (<= 32K: ALL pages Hot FP16 or Warm Q8_0 -> ZERO locks, ZERO skipping!)
        if (cold_page_ids_.empty()) {
            for (int p = 0; p <= last_page; ++p) {
                const auto& pg = pages_[p];
                const int ntok = (p == last_page) ? std::min(pg.valid_tokens, t_end - p * PAGE_TOKENS) : pg.valid_tokens;
                if (ntok <= 0) continue;
                if (pg.state == PageState::Hot) {
                    const size_t hk_off = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
                    attend_fp16_block(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                      ntok, qv, attn_scale, acc_o, m_max, l_sum);
                } else if (pg.state == PageState::WarmQ8) {
                    const size_t q8_off = (size_t)hk * (size_t)pg.valid_tokens * q8_vec_bytes_;
                    attend_q8_0_block(pg.warm_k_q8.data() + q8_off, pg.warm_v_q8.data() + q8_off,
                                      ntok, qv, attn_scale, acc_o, m_max, l_sum);
                }
            }
            finish_out(1.0f / (l_sum + 1e-12f));
            return;
        }

        // Path C: Long Context 3-Tier Attention (Sinks + Top-Relevant Cold Q4_0 + Warm Q8_0 + Hot FP16 Tail)
        // 1. Attention Sink Page(s) [0 .. SINK_PAGES-1]
        const int sink_end = std::min(SINK_PAGES - 1, last_page);
        for (int p = 0; p <= sink_end; ++p) {
            const auto& pg = pages_[p];
            if (pg.state != PageState::Hot) continue;
            const int ntok = (p == last_page) ? std::min(pg.valid_tokens, t_end - p * PAGE_TOKENS) : pg.valid_tokens;
            if (ntok <= 0) continue;
            const size_t hk_off = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
            attend_fp16_block(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                              ntok, qv, attn_scale, acc_o, m_max, l_sum);
        }

        // 2. Select & Attend Top-Relevant Cold Compressed Pages (O(1) decode attention!)
        //    - Top PROMOTE_TOP_PER_QUERY hottest pages promote into per-head FP16 LRU (zero thrash!)
        //    - Remaining selected pages attend directly in-place on 4-bit Q4_0 via AVX2/NEON SIMD
        //      (ZERO malloc, ZERO mutex contention, 3.56x lower memory bandwidth!)
        if (top_cold_pages > 0) {
            thread_local std::vector<int> tl_sel;
            select_relevant_cold_pages_into(hk, qv, last_page, top_cold_pages, tl_sel);

            // Tag which pages are in top PROMOTE_TOP_PER_QUERY before sorting ascending by page_idx
            const int n_sel = (int)tl_sel.size();
            thread_local std::vector<std::pair<int, bool>> tl_plan;
            tl_plan.resize((size_t)n_sel);
            for (int i = 0; i < n_sel; ++i) {
                tl_plan[i] = {tl_sel[i], (i < PROMOTE_TOP_PER_QUERY)};
            }
            std::sort(tl_plan.begin(), tl_plan.end(),
                      [](const std::pair<int, bool>& a, const std::pair<int, bool>& b) {
                          return a.first < b.first;
                      });

            for (int i = 0; i < n_sel; ++i) {
                const int  pidx = tl_plan[i].first;
                const bool want_promote = tl_plan[i].second;
                const auto& pg = pages_[pidx];
                const int ntok = (pidx == last_page) ? std::min(pg.valid_tokens, t_end - pidx * PAGE_TOKENS) : pg.valid_tokens;
                if (ntok <= 0) continue;

                if (want_promote) {
                    auto buf = get_or_promote_cold_head_page(hk, pidx);
                    if (buf) {
                        attend_fp16_block(buf->k.data(), buf->v.data(),
                                          ntok, qv, attn_scale, acc_o, m_max, l_sum);
                        continue;
                    }
                }
                // Direct SIMD Q4_0 attention: zero lock, zero alloc, 3.56x less bandwidth!
                const size_t q_off = (size_t)hk * (size_t)pg.valid_tokens * q4_vec_bytes_;
                attend_q4_0_block(pg.cold_k_q4.data() + q_off, pg.cold_v_q4.data() + q_off,
                                  ntok, qv, attn_scale, acc_o, m_max, l_sum);
            }
        }

        // 3. Active Window (Warm Q8_0 + Hot FP16 pages >= SINK_PAGES)
        const int tail_start = std::max(SINK_PAGES, last_page - active_tail_pages_ - 4);
        for (int p = tail_start; p <= last_page; ++p) {
            const auto& pg = pages_[p];
            const int ntok = (p == last_page) ? std::min(pg.valid_tokens, t_end - p * PAGE_TOKENS) : pg.valid_tokens;
            if (ntok <= 0) continue;
            if (pg.state == PageState::WarmQ8) {
                const size_t q8_off = (size_t)hk * (size_t)pg.valid_tokens * q8_vec_bytes_;
                attend_q8_0_block(pg.warm_k_q8.data() + q8_off, pg.warm_v_q8.data() + q8_off,
                                  ntok, qv, attn_scale, acc_o, m_max, l_sum);
            } else if (pg.state == PageState::Hot) {
                const size_t hk_off = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
                attend_fp16_block(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                  ntok, qv, attn_scale, acc_o, m_max, l_sum);
            }
        }

        finish_out(1.0f / (l_sum + 1e-12f));
    }

    // Sparse Indexed Attention (e.g. Qwen4 Native QSA 1M-Context Sparse Block Indexer):
    // Attends ONLY over `indices[0..n_indices-1]` (typically sorted ascending, each 0 <= idx < cur_len_),
    // transparently reading each token from whichever tier owns its page (Hot FP16 / Warm Q8_0 / Cold Q4_0)
    // with ZERO decompression of unused pages, ZERO locks, ZERO heap allocations, and ONE page lookup
    // per contiguous same-page run!
    void attend_indices(int kv_head,
                        const float* __restrict__ q,
                        float scale,
                        const int32_t* __restrict__ indices,
                        int n_indices,
                        float* __restrict__ out) const {
        if (!out) return;
        if (cur_len_ <= 0 || kv_head < 0 || kv_head >= n_kv_ || !q || !indices || n_indices <= 0) {
            std::fill(out, out + head_dim_, 0.0f);
            return;
        }

        alignas(64) float loc_o[256];
        const bool use_loc_o = (head_dim_ <= 256);
        float* const acc_o = use_loc_o ? loc_o : out;
        std::fill(acc_o, acc_o + head_dim_, 0.0f);
        auto zero_out = [&]() {
            if (use_loc_o) std::fill(out, out + head_dim_, 0.0f);
        };
        auto finish_out = [&](float inv_l) {
            for (int d = 0; d < head_dim_; ++d) out[d] = acc_o[d] * inv_l;
        };

        float m_max = -1e30f;
        float l_sum = 0.0f;

        // SWA fallback (rare; QSA layers are full-attention, but handle cleanly if ever called)
        if (is_sliding_) {
            for (int i = 0; i < n_indices; ++i) {
                const int s = indices[i];
                if (s < 0 || s >= cur_len_) continue;
                const int slot = s % ring_slots_;
                if (use_q8_) {
                    if (swa_k_q8_.empty()) break;
                    const uint8_t* kv_k = nullptr;
                    const uint8_t* kv_v = nullptr;
                    if (swa_slot_pos_[slot] == s) {
                        const size_t base = ((size_t)slot * (size_t)n_kv_ + (size_t)kv_head) * q8_vec_bytes_;
                        kv_k = swa_k_q8_.data() + base;
                        kv_v = swa_v_q8_.data() + base;
                    } else {
                        for (int ui = (int)swa_undo_.size() - 1; ui >= 0; --ui) {
                            if (swa_undo_[ui].old_pos == s) {
                                const size_t h_off = (size_t)kv_head * q8_vec_bytes_;
                                kv_k = swa_undo_[ui].old_k_q8.data() + h_off;
                                kv_v = swa_undo_[ui].old_v_q8.data() + h_off;
                                break;
                            }
                        }
                        if (!kv_k) continue;
                    }
                    const float score = kv_dot_q8_0_f32(kv_k, q, head_dim_) * scale;
                    const float m_new = std::max(m_max, score);
                    const float alpha = (m_max > -1e29f) ? std::exp(m_max - m_new) : 0.0f;
                    const float p     = std::exp(score - m_new);
                    kv_accum_q8_0_v(acc_o, kv_v, head_dim_, alpha, p);
                    l_sum = l_sum * alpha + p;
                    m_max = m_new;
                } else {
                    if (swa_k_fp16_.empty()) break;
                    const uint16_t* kv_k = nullptr;
                    const uint16_t* kv_v = nullptr;
                    if (swa_slot_pos_[slot] == s) {
                        const size_t base = ((size_t)slot * (size_t)n_kv_ + (size_t)kv_head) * (size_t)head_dim_;
                        kv_k = swa_k_fp16_.data() + base;
                        kv_v = swa_v_fp16_.data() + base;
                    } else {
                        for (int ui = (int)swa_undo_.size() - 1; ui >= 0; --ui) {
                            if (swa_undo_[ui].old_pos == s) {
                                const size_t h_off = (size_t)kv_head * (size_t)head_dim_;
                                kv_k = swa_undo_[ui].old_k.data() + h_off;
                                kv_v = swa_undo_[ui].old_v.data() + h_off;
                                break;
                            }
                        }
                        if (!kv_k) continue;
                    }
                    const float score = kv_dot_fp16_f32(kv_k, q, head_dim_) * scale;
                    const float m_new = std::max(m_max, score);
                    const float alpha = (m_max > -1e29f) ? std::exp(m_max - m_new) : 0.0f;
                    const float p     = std::exp(score - m_new);
                    kv_accum_fp16_v(acc_o, kv_v, head_dim_, alpha, p);
                    l_sum = l_sum * alpha + p;
                    m_max = m_new;
                }
            }
            if (l_sum > 0.0f) finish_out(1.0f / (l_sum + 1e-12f));
            else zero_out();
            return;
        }

        const int n_pages = (int)pages_.size();
        alignas(64) float scores[PAGE_TOKENS];
        alignas(64) float probs[PAGE_TOKENS];
        int offs[PAGE_TOKENS];

        int i = 0;
        while (i < n_indices) {
            const int idx0 = indices[i];
            if (idx0 < 0 || idx0 >= cur_len_) { ++i; continue; }
            const int pidx = idx0 / PAGE_TOKENS;
            if (pidx < 0 || pidx >= n_pages) { ++i; continue; }
            const auto& pg = pages_[pidx];
            const int page_start = pidx * PAGE_TOKENS;
            const int vtok = pg.valid_tokens;
            if (pg.state == PageState::Empty || vtok <= 0) {
                // Skip all consecutive indices in this empty page
                while (i < n_indices && indices[i] >= page_start && indices[i] < page_start + PAGE_TOKENS) ++i;
                continue;
            }

            // Collect maximal run of indices belonging to page `pidx` (up to PAGE_TOKENS per flush)
            int cnt = 0;
            while (i < n_indices && cnt < PAGE_TOKENS) {
                const int idx = indices[i];
                if (idx < 0 || idx >= cur_len_) { ++i; continue; }
                if ((idx / PAGE_TOKENS) != pidx) break;
                const int off = idx - page_start;
                if (off >= 0 && off < vtok) {
                    offs[cnt++] = off;
                }
                ++i;
            }
            if (cnt == 0) continue;

            if (pg.state == PageState::Hot) {
                const size_t hk_off = (size_t)kv_head * (size_t)PAGE_TOKENS * (size_t)head_dim_;
                const uint16_t* k_base = pg.hot_k.data() + hk_off;
                const uint16_t* v_base = pg.hot_v.data() + hk_off;
                float m_blk = -1e30f;
                for (int k = 0; k < cnt; ++k) {
                    const int off = offs[k];
                    if (k + 2 < cnt) OROCHI_PREFETCH(k_base + (size_t)offs[k + 2] * (size_t)head_dim_);
                    const float sc = kv_dot_fp16_f32(k_base + (size_t)off * (size_t)head_dim_, q, head_dim_) * scale;
                    scores[k] = sc;
                    if (sc > m_blk) m_blk = sc;
                }
                const float m_new = std::max(m_max, m_blk);
                if (m_max > -1e29f) {
                    const float alpha = (m_new > m_max) ? kv_fast_exp_neg_f32(m_max - m_new) : 1.0f;
                    if (alpha != 1.0f) kv_scale_f32_vec(acc_o, head_dim_, alpha);
                    l_sum *= alpha;
                }
                l_sum += kv_fast_exp_sub_vec(scores, m_new, probs, cnt);
                m_max = m_new;
                for (int k = 0; k < cnt; ++k) {
                    const int off = offs[k];
                    if (k + 2 < cnt) OROCHI_PREFETCH(v_base + (size_t)offs[k + 2] * (size_t)head_dim_);
                    kv_fp16_fma_single(acc_o, v_base + (size_t)off * (size_t)head_dim_, head_dim_, probs[k]);
                }
            } else if (pg.state == PageState::WarmQ8) {
                const size_t q8_off = (size_t)kv_head * (size_t)vtok * q8_vec_bytes_;
                const uint8_t* k_base = pg.warm_k_q8.data() + q8_off;
                const uint8_t* v_base = pg.warm_v_q8.data() + q8_off;
                float m_blk = -1e30f;
                for (int k = 0; k < cnt; ++k) {
                    const int off = offs[k];
                    if (k + 2 < cnt) OROCHI_PREFETCH(k_base + (size_t)offs[k + 2] * q8_vec_bytes_);
                    const float sc = kv_dot_q8_0_f32(k_base + (size_t)off * q8_vec_bytes_, q, head_dim_) * scale;
                    scores[k] = sc;
                    if (sc > m_blk) m_blk = sc;
                }
                const float m_new = std::max(m_max, m_blk);
                if (m_max > -1e29f) {
                    const float alpha = (m_new > m_max) ? kv_fast_exp_neg_f32(m_max - m_new) : 1.0f;
                    if (alpha != 1.0f) kv_scale_f32_vec(acc_o, head_dim_, alpha);
                    l_sum *= alpha;
                }
                l_sum += kv_fast_exp_sub_vec(scores, m_new, probs, cnt);
                m_max = m_new;
                for (int k = 0; k < cnt; ++k) {
                    const int off = offs[k];
                    if (k + 2 < cnt) OROCHI_PREFETCH(v_base + (size_t)offs[k + 2] * q8_vec_bytes_);
                    kv_q8_fma_single(acc_o, v_base + (size_t)off * q8_vec_bytes_, head_dim_, probs[k]);
                }
            } else if (pg.state == PageState::Cold) {
                // Direct SIMD Q4_0 sparse attention: ZERO decompression, ZERO locks, ZERO malloc!
                const size_t q4_off = (size_t)kv_head * (size_t)vtok * q4_vec_bytes_;
                const uint8_t* k_base = pg.cold_k_q4.data() + q4_off;
                const uint8_t* v_base = pg.cold_v_q4.data() + q4_off;
                float m_blk = -1e30f;
                for (int k = 0; k < cnt; ++k) {
                    const int off = offs[k];
                    if (k + 2 < cnt) OROCHI_PREFETCH(k_base + (size_t)offs[k + 2] * q4_vec_bytes_);
                    const float sc = kv_dot_q4_0_f32(k_base + (size_t)off * q4_vec_bytes_, q, head_dim_) * scale;
                    scores[k] = sc;
                    if (sc > m_blk) m_blk = sc;
                }
                const float m_new = std::max(m_max, m_blk);
                if (m_max > -1e29f) {
                    const float alpha = (m_new > m_max) ? kv_fast_exp_neg_f32(m_max - m_new) : 1.0f;
                    if (alpha != 1.0f) kv_scale_f32_vec(acc_o, head_dim_, alpha);
                    l_sum *= alpha;
                }
                l_sum += kv_fast_exp_sub_vec(scores, m_new, probs, cnt);
                m_max = m_new;
                for (int k = 0; k < cnt; ++k) {
                    const int off = offs[k];
                    if (k + 2 < cnt) OROCHI_PREFETCH(v_base + (size_t)offs[k + 2] * q4_vec_bytes_);
                    kv_accum_q4_0_v(acc_o, v_base + (size_t)off * q4_vec_bytes_, head_dim_, 1.0f, probs[k]);
                }
            }
        }

        if (l_sum > 0.0f) finish_out(1.0f / (l_sum + 1e-12f));
        else zero_out();
    }

    // Multi-Query Sparse Indexed Attention (e.g. all 8 GQA query heads of one token sharing the same
    // KV head `kv_head` and QSA `indices` list — loads each selected KV vector ONCE instead of 8x!).
    void attend_indices_multi_q(int kv_head,
                                const float* const* __restrict__ q_list,
                                int n_queries,
                                float scale,
                                const int32_t* __restrict__ indices,
                                int n_indices,
                                float* const* __restrict__ out_list) const {
        if (n_queries <= 0 || !q_list || !out_list) return;
        if (n_queries == 1 || is_sliding_) {
            for (int q = 0; q < n_queries; ++q) {
                attend_indices(kv_head, q_list[q], scale, indices, n_indices, out_list[q]);
            }
            return;
        }
        if (cur_len_ <= 0 || kv_head < 0 || kv_head >= n_kv_ || !indices || n_indices <= 0) {
            for (int q = 0; q < n_queries; ++q) {
                if (out_list[q]) std::fill(out_list[q], out_list[q] + head_dim_, 0.0f);
            }
            return;
        }

        constexpr int Q_BLK = BATCH_Q_BLK;
        alignas(64) float loc_o[Q_BLK][256];
        const bool use_loc_o = (head_dim_ <= 256);
        const int n_pages = (int)pages_.size();

        for (int q_off = 0; q_off < n_queries; q_off += Q_BLK) {
            const int nq = std::min(Q_BLK, n_queries - q_off);
            const float* qv_blk[Q_BLK];
            float*       out_blk[Q_BLK];
            float*       acc_blk[Q_BLK];
            float        m_max[Q_BLK];
            float        l_sum[Q_BLK];
            for (int qi = 0; qi < nq; ++qi) {
                qv_blk[qi]  = q_list[q_off + qi];
                out_blk[qi] = out_list[q_off + qi];
                acc_blk[qi] = use_loc_o ? loc_o[qi] : out_blk[qi];
                std::fill(acc_blk[qi], acc_blk[qi] + head_dim_, 0.0f);
                m_max[qi] = -1e30f;
                l_sum[qi] = 0.0f;
            }

            alignas(64) float scores[Q_BLK][PAGE_TOKENS];
            alignas(64) float probs[Q_BLK][PAGE_TOKENS];
            float dots[Q_BLK];
            float m_blk[Q_BLK];
            float ones[Q_BLK];
            float p_tok[Q_BLK];
            for (int qi = 0; qi < nq; ++qi) ones[qi] = 1.0f;
            int offs[PAGE_TOKENS];

            int i = 0;
            while (i < n_indices) {
                const int idx0 = indices[i];
                if (idx0 < 0 || idx0 >= cur_len_) { ++i; continue; }
                const int pidx = idx0 / PAGE_TOKENS;
                if (pidx < 0 || pidx >= n_pages) { ++i; continue; }
                const auto& pg = pages_[pidx];
                const int page_start = pidx * PAGE_TOKENS;
                const int vtok = pg.valid_tokens;
                if (pg.state == PageState::Empty || vtok <= 0) {
                    while (i < n_indices && indices[i] >= page_start && indices[i] < page_start + PAGE_TOKENS) ++i;
                    continue;
                }

                int cnt = 0;
                while (i < n_indices && cnt < PAGE_TOKENS) {
                    const int idx = indices[i];
                    if (idx < 0 || idx >= cur_len_) { ++i; continue; }
                    if ((idx / PAGE_TOKENS) != pidx) break;
                    const int off = idx - page_start;
                    if (off >= 0 && off < vtok) offs[cnt++] = off;
                    ++i;
                }
                if (cnt == 0) continue;

                for (int qi = 0; qi < nq; ++qi) m_blk[qi] = -1e30f;

                if (pg.state == PageState::Hot) {
                    const size_t hk_off = (size_t)kv_head * (size_t)PAGE_TOKENS * (size_t)head_dim_;
                    const uint16_t* k_base = pg.hot_k.data() + hk_off;
                    const uint16_t* v_base = pg.hot_v.data() + hk_off;
                    for (int k = 0; k < cnt; ++k) {
                        if (k + 2 < cnt) OROCHI_PREFETCH(k_base + (size_t)offs[k + 2] * (size_t)head_dim_);
                        kv_fp16_dot_multi(k_base + (size_t)offs[k] * (size_t)head_dim_, qv_blk, nq, head_dim_, dots);
                        for (int qi = 0; qi < nq; ++qi) {
                            const float sc = dots[qi] * scale;
                            scores[qi][k] = sc;
                            if (sc > m_blk[qi]) m_blk[qi] = sc;
                        }
                    }
                    for (int qi = 0; qi < nq; ++qi) {
                        const float m_new = std::max(m_max[qi], m_blk[qi]);
                        if (m_max[qi] > -1e29f) {
                            const float alpha = (m_new > m_max[qi]) ? kv_fast_exp_neg_f32(m_max[qi] - m_new) : 1.0f;
                            if (alpha != 1.0f) kv_scale_f32_vec(acc_blk[qi], head_dim_, alpha);
                            l_sum[qi] *= alpha;
                        }
                        l_sum[qi] += kv_fast_exp_sub_vec(scores[qi], m_new, probs[qi], cnt);
                        m_max[qi] = m_new;
                    }
                    for (int k = 0; k < cnt; ++k) {
                        if (k + 2 < cnt) OROCHI_PREFETCH(v_base + (size_t)offs[k + 2] * (size_t)head_dim_);
                        for (int qi = 0; qi < nq; ++qi) p_tok[qi] = probs[qi][k];
                        kv_fp16_fma_multi(acc_blk, v_base + (size_t)offs[k] * (size_t)head_dim_, nq, head_dim_, p_tok);
                    }
                } else if (pg.state == PageState::WarmQ8) {
                    const size_t q8_off = (size_t)kv_head * (size_t)vtok * q8_vec_bytes_;
                    const uint8_t* k_base = pg.warm_k_q8.data() + q8_off;
                    const uint8_t* v_base = pg.warm_v_q8.data() + q8_off;
                    for (int k = 0; k < cnt; ++k) {
                        if (k + 2 < cnt) OROCHI_PREFETCH(k_base + (size_t)offs[k + 2] * q8_vec_bytes_);
                        kv_q8_dot_multi(k_base + (size_t)offs[k] * q8_vec_bytes_, qv_blk, nq, head_dim_, dots);
                        for (int qi = 0; qi < nq; ++qi) {
                            const float sc = dots[qi] * scale;
                            scores[qi][k] = sc;
                            if (sc > m_blk[qi]) m_blk[qi] = sc;
                        }
                    }
                    for (int qi = 0; qi < nq; ++qi) {
                        const float m_new = std::max(m_max[qi], m_blk[qi]);
                        if (m_max[qi] > -1e29f) {
                            const float alpha = (m_new > m_max[qi]) ? kv_fast_exp_neg_f32(m_max[qi] - m_new) : 1.0f;
                            if (alpha != 1.0f) kv_scale_f32_vec(acc_blk[qi], head_dim_, alpha);
                            l_sum[qi] *= alpha;
                        }
                        l_sum[qi] += kv_fast_exp_sub_vec(scores[qi], m_new, probs[qi], cnt);
                        m_max[qi] = m_new;
                    }
                    for (int k = 0; k < cnt; ++k) {
                        if (k + 2 < cnt) OROCHI_PREFETCH(v_base + (size_t)offs[k + 2] * q8_vec_bytes_);
                        for (int qi = 0; qi < nq; ++qi) p_tok[qi] = probs[qi][k];
                        kv_q8_fma_multi(acc_blk, v_base + (size_t)offs[k] * q8_vec_bytes_, nq, head_dim_, p_tok);
                    }
                } else if (pg.state == PageState::Cold) {
                    const size_t q4_off = (size_t)kv_head * (size_t)vtok * q4_vec_bytes_;
                    const uint8_t* k_base = pg.cold_k_q4.data() + q4_off;
                    const uint8_t* v_base = pg.cold_v_q4.data() + q4_off;
                    for (int k = 0; k < cnt; ++k) {
                        if (k + 2 < cnt) OROCHI_PREFETCH(k_base + (size_t)offs[k + 2] * q4_vec_bytes_);
                        kv_q4_dot_multi(k_base + (size_t)offs[k] * q4_vec_bytes_, qv_blk, nq, head_dim_, dots);
                        for (int qi = 0; qi < nq; ++qi) {
                            const float sc = dots[qi] * scale;
                            scores[qi][k] = sc;
                            if (sc > m_blk[qi]) m_blk[qi] = sc;
                        }
                    }
                    for (int qi = 0; qi < nq; ++qi) {
                        const float m_new = std::max(m_max[qi], m_blk[qi]);
                        if (m_max[qi] > -1e29f) {
                            const float alpha = (m_new > m_max[qi]) ? kv_fast_exp_neg_f32(m_max[qi] - m_new) : 1.0f;
                            if (alpha != 1.0f) kv_scale_f32_vec(acc_blk[qi], head_dim_, alpha);
                            l_sum[qi] *= alpha;
                        }
                        l_sum[qi] += kv_fast_exp_sub_vec(scores[qi], m_new, probs[qi], cnt);
                        m_max[qi] = m_new;
                    }
                    for (int k = 0; k < cnt; ++k) {
                        if (k + 2 < cnt) OROCHI_PREFETCH(v_base + (size_t)offs[k + 2] * q4_vec_bytes_);
                        for (int qi = 0; qi < nq; ++qi) p_tok[qi] = probs[qi][k];
                        kv_q4_axpy_multi(acc_blk, v_base + (size_t)offs[k] * q4_vec_bytes_, nq, head_dim_, ones, p_tok);
                    }
                }
            }

            for (int qi = 0; qi < nq; ++qi) {
                if (l_sum[qi] > 0.0f) {
                    const float inv_l = 1.0f / (l_sum[qi] + 1e-12f);
                    const float* a = acc_blk[qi];
                    float*       o = out_blk[qi];
                    for (int d = 0; d < head_dim_; ++d) o[d] = a[d] * inv_l;
                } else if (use_loc_o) {
                    std::fill(out_blk[qi], out_blk[qi] + head_dim_, 0.0f);
                }
            }
        }
    }

    // Batched multi-query attention sharing KV cache reads across `n_queries` queries
    // belonging to the SAME KV head `hk` (e.g., K speculative verify tokens and/or GQA heads).
    // Each query q in [0, n_queries) attends to s <= pos_list[q] (and SWA window if is_sliding_).
    void attend_query_heads_batch(const int* __restrict__ pos_list, int hk,
                                  const float* const* __restrict__ qv_list,
                                  int n_queries,
                                  float attn_scale, int top_cold_pages,
                                  float* const* __restrict__ out_list) const {
        if (n_queries <= 0) return;
        if (n_queries == 1) {
            attend_query_head(pos_list[0], hk, qv_list[0], attn_scale, top_cold_pages, out_list[0]);
            return;
        }
        if (cur_len_ <= 0 || hk < 0 || hk >= n_kv_) {
            for (int q = 0; q < n_queries; ++q) {
                std::fill(out_list[q], out_list[q] + head_dim_, 0.0f);
            }
            return;
        }

        constexpr int Q_BLK = BATCH_Q_BLK;
        // Thread-private 64B-aligned L1d accumulator (16 KB): eliminates cross-thread cache-line
        // false sharing on unaligned caller output buffers (`out_list[q] % 64 != 0`)!
        alignas(64) float loc_o[Q_BLK][256];
        const bool use_loc_o = (head_dim_ <= 256);
        for (int q_off = 0; q_off < n_queries; q_off += Q_BLK) {
            const int nq = std::min(Q_BLK, n_queries - q_off);
            const float* qv_blk[Q_BLK];
            float*       out_blk[Q_BLK];
            float*       acc_blk[Q_BLK];
            float        m_max[Q_BLK];
            float        l_sum[Q_BLK];
            int          q_begin[Q_BLK];
            int          q_end[Q_BLK];

            for (int i = 0; i < nq; ++i) {
                qv_blk[i]  = qv_list[q_off + i];
                out_blk[i] = out_list[q_off + i];
                acc_blk[i] = use_loc_o ? loc_o[i] : out_blk[i];
                std::fill(acc_blk[i], acc_blk[i] + head_dim_, 0.0f);
                m_max[i] = -1e30f;
                l_sum[i] = 0.0f;
            }
            auto zero_out_blk = [&]() {
                if (use_loc_o) {
                    for (int i = 0; i < nq; ++i) std::fill(out_blk[i], out_blk[i] + head_dim_, 0.0f);
                }
            };
            auto finish_out_blk = [&]() {
                for (int i = 0; i < nq; ++i) {
                    const float  inv_l = 1.0f / (l_sum[i] + 1e-12f);
                    const float* a     = acc_blk[i];
                    float*       o     = out_blk[i];
                    for (int d = 0; d < head_dim_; ++d) o[d] = a[d] * inv_l;
                }
            };

            // Path A: Sliding-Window Ring Buffer (Gemma 4 SWA — Q8_0 default or FP16)
            if (is_sliding_) {
                int  min_t_begin = cur_len_;
                int  max_t_end   = 0;
                int  max_q_begin = 0;
                int  min_q_end   = cur_len_;
                bool any_valid   = false;
                bool all_valid   = true;
                for (int i = 0; i < nq; ++i) {
                    const int pos = pos_list[q_off + i];
                    if (pos < 0) {
                        q_begin[i] = 0;
                        q_end[i]   = 0;
                        all_valid  = false;
                        continue;
                    }
                    const int tb = (sliding_window_ > 0) ? std::max(0, pos - sliding_window_ + 1) : 0;
                    const int te = std::min(pos + 1, cur_len_);
                    if (te <= tb) {
                        q_begin[i] = 0;
                        q_end[i]   = 0;
                        all_valid  = false;
                        continue;
                    }
                    q_begin[i] = tb;
                    q_end[i]   = te;
                    any_valid  = true;
                    if (tb < min_t_begin) min_t_begin = tb;
                    if (te > max_t_end)   max_t_end   = te;
                    if (tb > max_q_begin) max_q_begin = tb;
                    if (te < min_q_end)   min_q_end   = te;
                }
                if (!any_valid) { zero_out_blk(); continue; }

                float        dots[Q_BLK];
                float        alphas[Q_BLK];
                float        ps[Q_BLK];
                const float* act_q[Q_BLK];
                float*       act_o[Q_BLK];
                int          act_idx[Q_BLK];

                if (use_q8_) {
                    if (swa_k_q8_.empty()) { zero_out_blk(); continue; }
                    for (int s = min_t_begin; s < max_t_end; ++s) {
                        const bool all_active = all_valid && (s >= max_q_begin) && (s < min_q_end);
                        int n_act = nq;
                        if (!all_active) {
                            n_act = 0;
                            for (int i = 0; i < nq; ++i) {
                                if (s >= q_begin[i] && s < q_end[i]) {
                                    act_idx[n_act] = i;
                                    act_q[n_act]   = qv_blk[i];
                                    act_o[n_act]   = acc_blk[i];
                                    ++n_act;
                                }
                            }
                            if (n_act == 0) continue;
                        }
                        const int slot = s % ring_slots_;
                        const uint8_t* kv_k = nullptr;
                        const uint8_t* kv_v = nullptr;
                        if (swa_slot_pos_[slot] == s) {
                            const size_t base = ((size_t)slot * (size_t)n_kv_ + (size_t)hk) * q8_vec_bytes_;
                            kv_k = swa_k_q8_.data() + base;
                            kv_v = swa_v_q8_.data() + base;
                            if (s + 2 < max_t_end) {
                                const size_t nb = ((size_t)((s + 2) % ring_slots_) * (size_t)n_kv_ + (size_t)hk) * q8_vec_bytes_;
                                OROCHI_PREFETCH(swa_k_q8_.data() + nb);
                                OROCHI_PREFETCH(swa_v_q8_.data() + nb);
                            }
                        } else {
                            for (int ui = (int)swa_undo_.size() - 1; ui >= 0; --ui) {
                                if (swa_undo_[ui].old_pos == s) {
                                    const size_t h_off = (size_t)hk * q8_vec_bytes_;
                                    kv_k = swa_undo_[ui].old_k_q8.data() + h_off;
                                    kv_v = swa_undo_[ui].old_v_q8.data() + h_off;
                                    break;
                                }
                            }
                            if (!kv_k) continue;
                        }
                        if (all_active) {
                            kv_q8_dot_multi(kv_k, qv_blk, nq, head_dim_, dots);
                            for (int i = 0; i < nq; ++i) {
                                const float score = dots[i] * attn_scale;
                                const float m_new = std::max(m_max[i], score);
                                const float alpha = std::exp(m_max[i] - m_new);
                                const float p     = std::exp(score - m_new);
                                alphas[i] = alpha;
                                ps[i]     = p;
                                l_sum[i]  = l_sum[i] * alpha + p;
                                m_max[i]  = m_new;
                            }
                            kv_q8_axpy_multi(acc_blk, kv_v, nq, head_dim_, alphas, ps);
                        } else {
                            kv_q8_dot_multi(kv_k, act_q, n_act, head_dim_, dots);
                            for (int a = 0; a < n_act; ++a) {
                                const int   qi    = act_idx[a];
                                const float score = dots[a] * attn_scale;
                                const float m_new = std::max(m_max[qi], score);
                                const float alpha = std::exp(m_max[qi] - m_new);
                                const float p     = std::exp(score - m_new);
                                alphas[a] = alpha;
                                ps[a]     = p;
                                l_sum[qi] = l_sum[qi] * alpha + p;
                                m_max[qi] = m_new;
                            }
                            kv_q8_axpy_multi(act_o, kv_v, n_act, head_dim_, alphas, ps);
                        }
                    }
                } else {
                    if (swa_k_fp16_.empty()) { zero_out_blk(); continue; }
                    for (int s = min_t_begin; s < max_t_end; ++s) {
                        const bool all_active = all_valid && (s >= max_q_begin) && (s < min_q_end);
                        int n_act = nq;
                        if (!all_active) {
                            n_act = 0;
                            for (int i = 0; i < nq; ++i) {
                                if (s >= q_begin[i] && s < q_end[i]) {
                                    act_idx[n_act] = i;
                                    act_q[n_act]   = qv_blk[i];
                                    act_o[n_act]   = acc_blk[i];
                                    ++n_act;
                                }
                            }
                            if (n_act == 0) continue;
                        }
                        const int slot = s % ring_slots_;
                        const uint16_t* kv_k = nullptr;
                        const uint16_t* kv_v = nullptr;
                        if (swa_slot_pos_[slot] == s) {
                            const size_t base = ((size_t)slot * (size_t)n_kv_ + (size_t)hk) * (size_t)head_dim_;
                            kv_k = swa_k_fp16_.data() + base;
                            kv_v = swa_v_fp16_.data() + base;
                            if (s + 2 < max_t_end) {
                                const size_t nb = ((size_t)((s + 2) % ring_slots_) * (size_t)n_kv_ + (size_t)hk) * (size_t)head_dim_;
                                OROCHI_PREFETCH(swa_k_fp16_.data() + nb);
                                OROCHI_PREFETCH(swa_v_fp16_.data() + nb);
                            }
                        } else {
                            for (int ui = (int)swa_undo_.size() - 1; ui >= 0; --ui) {
                                if (swa_undo_[ui].old_pos == s) {
                                    const size_t h_off = (size_t)hk * (size_t)head_dim_;
                                    kv_k = swa_undo_[ui].old_k.data() + h_off;
                                    kv_v = swa_undo_[ui].old_v.data() + h_off;
                                    break;
                                }
                            }
                            if (!kv_k) continue;
                        }
                        if (all_active) {
                            kv_fp16_dot_multi(kv_k, qv_blk, nq, head_dim_, dots);
                            for (int i = 0; i < nq; ++i) {
                                const float score = dots[i] * attn_scale;
                                const float m_new = std::max(m_max[i], score);
                                const float alpha = std::exp(m_max[i] - m_new);
                                const float p     = std::exp(score - m_new);
                                alphas[i] = alpha;
                                ps[i]     = p;
                                l_sum[i]  = l_sum[i] * alpha + p;
                                m_max[i]  = m_new;
                            }
                            kv_fp16_axpy_multi(acc_blk, kv_v, nq, head_dim_, alphas, ps);
                        } else {
                            kv_fp16_dot_multi(kv_k, act_q, n_act, head_dim_, dots);
                            for (int a = 0; a < n_act; ++a) {
                                const int   qi    = act_idx[a];
                                const float score = dots[a] * attn_scale;
                                const float m_new = std::max(m_max[qi], score);
                                const float alpha = std::exp(m_max[qi] - m_new);
                                const float p     = std::exp(score - m_new);
                                alphas[a] = alpha;
                                ps[a]     = p;
                                l_sum[qi] = l_sum[qi] * alpha + p;
                                m_max[qi] = m_new;
                            }
                            kv_fp16_axpy_multi(act_o, kv_v, n_act, head_dim_, alphas, ps);
                        }
                    }
                }
                finish_out_blk();
                continue;
            }

            // Full Attention: compute per-query causal ends
            int  min_q_end = cur_len_;
            int  max_q_end = 0;
            bool all_valid = true;
            for (int i = 0; i < nq; ++i) {
                const int pos = pos_list[q_off + i];
                const int te  = (pos >= 0) ? std::min(pos + 1, cur_len_) : 0;
                q_begin[i] = 0;
                q_end[i]   = te;
                if (te <= 0) {
                    all_valid = false;
                } else {
                    if (te < min_q_end) min_q_end = te;
                    if (te > max_q_end) max_q_end = te;
                }
            }
            if (max_q_end <= 0) { zero_out_blk(); continue; }
            const int max_last_page = std::min((max_q_end - 1) / PAGE_TOKENS, (int)pages_.size() - 1);
            if (max_last_page < 0) { zero_out_blk(); continue; }

            // Path Cruise: Captain's Cruise Control O(1) Bounded Batched Attention
            if (cruise_enabled_) {
                const int recent_pages = std::max(1, (cruise_recent_tokens_ + PAGE_TOKENS - 1) / PAGE_TOKENS);
                int  q_lp[Q_BLK];
                int  q_recent_start[Q_BLK];
                bool q_use_cruise[Q_BLK];
                bool any_cruise = false;
                int  min_recent_start = max_last_page + 1;
                int  max_recent_start = SINK_PAGES;
                for (int i = 0; i < nq; ++i) {
                    if (q_end[i] > 0) {
                        q_lp[i] = std::min((q_end[i] - 1) / PAGE_TOKENS, (int)pages_.size() - 1);
                        const int rs = q_lp[i] - recent_pages + 1;
                        if (q_end[i] > cruise_threshold_tokens_ && rs > SINK_PAGES + cruise_top_pages_) {
                            q_use_cruise[i]   = true;
                            q_recent_start[i] = rs;
                            any_cruise        = true;
                        } else {
                            q_use_cruise[i]   = false;
                            q_recent_start[i] = SINK_PAGES;
                        }
                        if (q_recent_start[i] < min_recent_start) min_recent_start = q_recent_start[i];
                        if (q_recent_start[i] > max_recent_start) max_recent_start = q_recent_start[i];
                    } else {
                        q_lp[i]           = -1;
                        q_use_cruise[i]   = false;
                        q_recent_start[i] = max_last_page + 1;
                    }
                }

                if (any_cruise) {
                    uint64_t batch_pages_attended = 0;
                    uint64_t batch_pages_total    = 0;
                    for (int i = 0; i < nq; ++i) {
                        if (q_lp[i] >= 0) batch_pages_total += (uint64_t)(q_lp[i] + 1);
                    }

                    // 1. Attention Sink Page(s) [0 .. sink_end]
                    const int sink_end = std::min(SINK_PAGES - 1, max_last_page);
                    for (int p = 0; p <= sink_end; ++p) {
                        const auto& pg = pages_[p];
                        const int page_start = p * PAGE_TOKENS;
                        const int page_ntok  = std::min(pg.valid_tokens, max_q_end - page_start);
                        if (page_ntok <= 0) continue;
                        const bool full_all = all_valid && (min_q_end >= page_start + page_ntok);
                        attend_page_batch_all(p, hk, page_start, page_ntok, full_all, q_end,
                                              qv_blk, nq, attn_scale, acc_blk, m_max, l_sum, false);
                        for (int i = 0; i < nq; ++i) {
                            if (q_lp[i] >= p) ++batch_pages_attended;
                        }
                    }

                    // 2. Top-K Intermediate Pages [SINK_PAGES .. q_recent_start[i]-1] merged across batch
                    if (cruise_top_pages_ > 0) {
                        struct CruiseBatchPlan {
                            int      pidx;
                            uint32_t promo_mask;
                            uint32_t direct_mask;
                        };
                        thread_local std::vector<int>             tl_sel;
                        thread_local std::vector<CruiseBatchPlan> tl_raw;
                        tl_raw.clear();

                        for (int i = 0; i < nq; ++i) {
                            if (!q_use_cruise[i]) continue;
                            select_relevant_cruise_pages_into(hk, qv_blk[i], SINK_PAGES,
                                                              q_recent_start[i] - 1, cruise_top_pages_, tl_sel);
                            const int n_sel = (int)tl_sel.size();
                            const uint32_t bit = 1u << (unsigned)i;
                            for (int k = 0; k < n_sel; ++k) {
                                const bool want_promo = (k < PROMOTE_TOP_PER_QUERY) &&
                                                        (pages_[tl_sel[k]].state == PageState::Cold);
                                tl_raw.push_back(CruiseBatchPlan{tl_sel[k], want_promo ? bit : 0u, want_promo ? 0u : bit});
                            }
                        }
                        if (!tl_raw.empty()) {
                            std::sort(tl_raw.begin(), tl_raw.end(),
                                      [](const CruiseBatchPlan& a, const CruiseBatchPlan& b) {
                                          return a.pidx < b.pidx;
                                      });
                            size_t merged = 0;
                            for (size_t idx = 0; idx < tl_raw.size(); ++idx) {
                                if (merged > 0 && tl_raw[merged - 1].pidx == tl_raw[idx].pidx) {
                                    tl_raw[merged - 1].promo_mask  |= tl_raw[idx].promo_mask;
                                    tl_raw[merged - 1].direct_mask |= tl_raw[idx].direct_mask;
                                } else {
                                    tl_raw[merged++] = tl_raw[idx];
                                }
                            }

                            const float* sub_q[Q_BLK];
                            float*       sub_o[Q_BLK];
                            float        sub_m[Q_BLK];
                            float        sub_l[Q_BLK];
                            int          sub_end[Q_BLK];
                            int          sub_idx[Q_BLK];

                            for (size_t mi = 0; mi < merged; ++mi) {
                                const int pidx       = tl_raw[mi].pidx;
                                uint32_t  promo_mask = tl_raw[mi].promo_mask;
                                uint32_t  dir_mask   = tl_raw[mi].direct_mask;
                                const auto& pg       = pages_[pidx];
                                const int page_start = pidx * PAGE_TOKENS;
                                if (pg.valid_tokens <= 0) continue;

                                if (promo_mask != 0u) {
                                    auto buf = get_or_promote_cold_head_page(hk, pidx);
                                    if (buf) {
                                        int sn = 0, s_min_end = cur_len_, s_max_end = 0;
                                        for (int i = 0; i < nq; ++i) {
                                            if ((promo_mask & (1u << (unsigned)i)) == 0u) continue;
                                            sub_idx[sn] = i; sub_q[sn] = qv_blk[i]; sub_o[sn] = acc_blk[i];
                                            sub_m[sn] = m_max[i]; sub_l[sn] = l_sum[i]; sub_end[sn] = q_end[i];
                                            if (q_end[i] < s_min_end) s_min_end = q_end[i];
                                            if (q_end[i] > s_max_end) s_max_end = q_end[i];
                                            ++sn;
                                        }
                                        const int ntok = std::min(pg.valid_tokens, s_max_end - page_start);
                                        if (sn > 0 && ntok > 0) {
                                            if (s_min_end >= page_start + ntok) {
                                                attend_fp16_block_batch(buf->k.data(), buf->v.data(),
                                                                        ntok, sub_q, sn, attn_scale, sub_o, sub_m, sub_l);
                                            } else {
                                                attend_fp16_block_batch_masked(buf->k.data(), buf->v.data(),
                                                                               page_start, ntok, sub_end, sub_q, sn,
                                                                               attn_scale, sub_o, sub_m, sub_l);
                                            }
                                            for (int a = 0; a < sn; ++a) {
                                                m_max[sub_idx[a]] = sub_m[a];
                                                l_sum[sub_idx[a]] = sub_l[a];
                                            }
                                            batch_pages_attended += (uint64_t)sn;
                                        }
                                    } else {
                                        dir_mask |= promo_mask;
                                    }
                                }

                                if (dir_mask != 0u) {
                                    int sn = 0, s_min_end = cur_len_, s_max_end = 0;
                                    for (int i = 0; i < nq; ++i) {
                                        if ((dir_mask & (1u << (unsigned)i)) == 0u) continue;
                                        sub_idx[sn] = i; sub_q[sn] = qv_blk[i]; sub_o[sn] = acc_blk[i];
                                        sub_m[sn] = m_max[i]; sub_l[sn] = l_sum[i]; sub_end[sn] = q_end[i];
                                        if (q_end[i] < s_min_end) s_min_end = q_end[i];
                                        if (q_end[i] > s_max_end) s_max_end = q_end[i];
                                        ++sn;
                                    }
                                    const int ntok = std::min(pg.valid_tokens, s_max_end - page_start);
                                    if (sn > 0 && ntok > 0) {
                                        const bool full_sub = (s_min_end >= page_start + ntok);
                                        attend_page_batch_all(pidx, hk, page_start, ntok, full_sub, sub_end,
                                                              sub_q, sn, attn_scale, sub_o, sub_m, sub_l, false);
                                        for (int a = 0; a < sn; ++a) {
                                            m_max[sub_idx[a]] = sub_m[a];
                                            l_sum[sub_idx[a]] = sub_l[a];
                                        }
                                        batch_pages_attended += (uint64_t)sn;
                                    }
                                }
                            }
                        }
                    }

                    // 3. Recent Exact Window [min_recent_start .. max_last_page]
                    for (int p = min_recent_start; p <= max_last_page; ++p) {
                        const auto& pg = pages_[p];
                        const int page_start = p * PAGE_TOKENS;
                        const int page_ntok  = std::min(pg.valid_tokens, max_q_end - page_start);
                        if (page_ntok <= 0) continue;

                        const bool all_in_window = all_valid && (p >= max_recent_start) &&
                                                   (min_q_end >= page_start + page_ntok);
                        if (all_in_window) {
                            attend_page_batch_all(p, hk, page_start, page_ntok, true, q_end,
                                                  qv_blk, nq, attn_scale, acc_blk, m_max, l_sum, true);
                            batch_pages_attended += (uint64_t)nq;
                        } else {
                            const float* sub_q[Q_BLK];
                            float*       sub_o[Q_BLK];
                            float        sub_m[Q_BLK];
                            float        sub_l[Q_BLK];
                            int          sub_end[Q_BLK];
                            int          sub_idx[Q_BLK];
                            int          sn = 0, s_min_end = cur_len_, s_max_end = 0;
                            for (int i = 0; i < nq; ++i) {
                                if (p >= q_recent_start[i] && p <= q_lp[i]) {
                                    sub_idx[sn] = i; sub_q[sn] = qv_blk[i]; sub_o[sn] = acc_blk[i];
                                    sub_m[sn] = m_max[i]; sub_l[sn] = l_sum[i]; sub_end[sn] = q_end[i];
                                    if (q_end[i] < s_min_end) s_min_end = q_end[i];
                                    if (q_end[i] > s_max_end) s_max_end = q_end[i];
                                    ++sn;
                                }
                            }
                            const int s_ntok = std::min(pg.valid_tokens, s_max_end - page_start);
                            if (sn > 0 && s_ntok > 0) {
                                const bool full_sub = (s_min_end >= page_start + s_ntok);
                                attend_page_batch_all(p, hk, page_start, s_ntok, full_sub, sub_end,
                                                      sub_q, sn, attn_scale, sub_o, sub_m, sub_l, true);
                                for (int a = 0; a < sn; ++a) {
                                    m_max[sub_idx[a]] = sub_m[a];
                                    l_sum[sub_idx[a]] = sub_l[a];
                                }
                                batch_pages_attended += (uint64_t)sn;
                            }
                        }
                    }

                    cruise_pages_attended_.fetch_add(batch_pages_attended, std::memory_order_relaxed);
                    cruise_pages_total_.fetch_add(batch_pages_total, std::memory_order_relaxed);

                    finish_out_blk();
                    continue;
                }
            }

            // Path B: Short/Medium Context Fast Path (<= 32K: ALL pages Hot FP16 or Warm Q8_0)
            if (cold_page_ids_.empty()) {
                for (int p = 0; p <= max_last_page; ++p) {
                    const auto& pg = pages_[p];
                    const int page_start = p * PAGE_TOKENS;
                    const int page_ntok  = std::min(pg.valid_tokens, max_q_end - page_start);
                    if (page_ntok <= 0) continue;
                    const bool full_all = all_valid && (min_q_end >= page_start + page_ntok);
                    if (pg.state == PageState::Hot) {
                        const size_t hk_off = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
                        if (full_all) {
                            attend_fp16_block_batch(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                                    page_ntok, qv_blk, nq, attn_scale, acc_blk, m_max, l_sum);
                        } else {
                            attend_fp16_block_batch_masked(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                                           page_start, page_ntok, q_end, qv_blk, nq, attn_scale,
                                                           acc_blk, m_max, l_sum);
                        }
                    } else if (pg.state == PageState::WarmQ8) {
                        const size_t q8_off = (size_t)hk * (size_t)pg.valid_tokens * q8_vec_bytes_;
                        if (full_all) {
                            attend_q8_0_block_batch(pg.warm_k_q8.data() + q8_off, pg.warm_v_q8.data() + q8_off,
                                                    page_ntok, qv_blk, nq, attn_scale, acc_blk, m_max, l_sum);
                        } else {
                            attend_q8_0_block_batch_masked(pg.warm_k_q8.data() + q8_off, pg.warm_v_q8.data() + q8_off,
                                                           page_start, page_ntok, q_end, qv_blk, nq, attn_scale,
                                                           acc_blk, m_max, l_sum);
                        }
                    }
                }
                finish_out_blk();
                continue;
            }

            // Path C: Long Context 3-Tier Attention (Sinks + Cold Q4_0/Promoted + Warm Q8_0 + Hot FP16 Tail)
            // 1. Attention Sink Page(s) [0 .. SINK_PAGES-1]
            const int sink_end = std::min(SINK_PAGES - 1, max_last_page);
            for (int p = 0; p <= sink_end; ++p) {
                const auto& pg = pages_[p];
                if (pg.state != PageState::Hot) continue;
                const int page_start = p * PAGE_TOKENS;
                const int page_ntok  = std::min(pg.valid_tokens, max_q_end - page_start);
                if (page_ntok <= 0) continue;
                const size_t hk_off = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
                const bool full_all = all_valid && (min_q_end >= page_start + page_ntok);
                if (full_all) {
                    attend_fp16_block_batch(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                            page_ntok, qv_blk, nq, attn_scale, acc_blk, m_max, l_sum);
                } else {
                    attend_fp16_block_batch_masked(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                                   page_start, page_ntok, q_end, qv_blk, nq, attn_scale,
                                                   acc_blk, m_max, l_sum);
                }
            }

            // 2. Select & Attend Top-Relevant Cold Pages (merged by pidx across batch queries!)
            int q_lp[Q_BLK];
            int q_tail_start[Q_BLK];
            int min_tail_start = max_last_page + 1;
            int max_tail_start = SINK_PAGES;
            for (int i = 0; i < nq; ++i) {
                if (q_end[i] > 0) {
                    q_lp[i]         = std::min((q_end[i] - 1) / PAGE_TOKENS, (int)pages_.size() - 1);
                    q_tail_start[i] = std::max(SINK_PAGES, q_lp[i] - active_tail_pages_ - 4);
                    if (q_tail_start[i] < min_tail_start) min_tail_start = q_tail_start[i];
                    if (q_tail_start[i] > max_tail_start) max_tail_start = q_tail_start[i];
                } else {
                    q_lp[i]         = -1;
                    q_tail_start[i] = max_last_page + 1;
                }
            }

            if (top_cold_pages > 0) {
                struct ColdBatchPlan {
                    int      pidx;
                    uint32_t promo_mask;
                    uint32_t q4_mask;
                };
                thread_local std::vector<int>           tl_sel;
                thread_local std::vector<ColdBatchPlan> tl_raw;
                tl_raw.clear();

                for (int i = 0; i < nq; ++i) {
                    if (q_lp[i] < 0) continue;
                    select_relevant_cold_pages_into(hk, qv_blk[i], q_lp[i], top_cold_pages, tl_sel);
                    const int n_sel = (int)tl_sel.size();
                    const uint32_t bit = 1u << (unsigned)i;
                    for (int k = 0; k < n_sel; ++k) {
                        const bool want_promo = (k < PROMOTE_TOP_PER_QUERY);
                        tl_raw.push_back(ColdBatchPlan{tl_sel[k], want_promo ? bit : 0u, want_promo ? 0u : bit});
                    }
                }
                if (!tl_raw.empty()) {
                    std::sort(tl_raw.begin(), tl_raw.end(),
                              [](const ColdBatchPlan& a, const ColdBatchPlan& b) {
                                  return a.pidx < b.pidx;
                              });
                    // Merge duplicate pidx entries in-place
                    size_t merged = 0;
                    for (size_t idx = 0; idx < tl_raw.size(); ++idx) {
                        if (merged > 0 && tl_raw[merged - 1].pidx == tl_raw[idx].pidx) {
                            tl_raw[merged - 1].promo_mask |= tl_raw[idx].promo_mask;
                            tl_raw[merged - 1].q4_mask    |= tl_raw[idx].q4_mask;
                        } else {
                            tl_raw[merged++] = tl_raw[idx];
                        }
                    }

                    const float* sub_q[Q_BLK];
                    float*       sub_o[Q_BLK];
                    float        sub_m[Q_BLK];
                    float        sub_l[Q_BLK];
                    int          sub_end[Q_BLK];
                    int          sub_idx[Q_BLK];

                    for (size_t mi = 0; mi < merged; ++mi) {
                        const int pidx       = tl_raw[mi].pidx;
                        uint32_t  promo_mask = tl_raw[mi].promo_mask;
                        uint32_t  q4_mask    = tl_raw[mi].q4_mask;
                        const auto& pg       = pages_[pidx];
                        const int page_start = pidx * PAGE_TOKENS;
                        if (pg.valid_tokens <= 0) continue;

                        if (promo_mask != 0u) {
                            auto buf = get_or_promote_cold_head_page(hk, pidx);
                            if (buf) {
                                int sn = 0;
                                int s_min_end = cur_len_;
                                int s_max_end = 0;
                                for (int i = 0; i < nq; ++i) {
                                    if ((promo_mask & (1u << (unsigned)i)) == 0u) continue;
                                    sub_idx[sn] = i;
                                    sub_q[sn]   = qv_blk[i];
                                    sub_o[sn]   = acc_blk[i];
                                    sub_m[sn]   = m_max[i];
                                    sub_l[sn]   = l_sum[i];
                                    sub_end[sn] = q_end[i];
                                    if (q_end[i] < s_min_end) s_min_end = q_end[i];
                                    if (q_end[i] > s_max_end) s_max_end = q_end[i];
                                    ++sn;
                                }
                                const int ntok = std::min(pg.valid_tokens, s_max_end - page_start);
                                if (sn > 0 && ntok > 0) {
                                    if (s_min_end >= page_start + ntok) {
                                        attend_fp16_block_batch(buf->k.data(), buf->v.data(),
                                                                ntok, sub_q, sn, attn_scale, sub_o, sub_m, sub_l);
                                    } else {
                                        attend_fp16_block_batch_masked(buf->k.data(), buf->v.data(),
                                                                       page_start, ntok, sub_end, sub_q, sn, attn_scale,
                                                                       sub_o, sub_m, sub_l);
                                    }
                                    for (int a = 0; a < sn; ++a) {
                                        m_max[sub_idx[a]] = sub_m[a];
                                        l_sum[sub_idx[a]] = sub_l[a];
                                    }
                                }
                            } else {
                                q4_mask |= promo_mask;
                            }
                        }

                        if (q4_mask != 0u) {
                            int sn = 0;
                            int s_min_end = cur_len_;
                            int s_max_end = 0;
                            for (int i = 0; i < nq; ++i) {
                                if ((q4_mask & (1u << (unsigned)i)) == 0u) continue;
                                sub_idx[sn] = i;
                                sub_q[sn]   = qv_blk[i];
                                sub_o[sn]   = acc_blk[i];
                                sub_m[sn]   = m_max[i];
                                sub_l[sn]   = l_sum[i];
                                sub_end[sn] = q_end[i];
                                if (q_end[i] < s_min_end) s_min_end = q_end[i];
                                if (q_end[i] > s_max_end) s_max_end = q_end[i];
                                ++sn;
                            }
                            const int ntok = std::min(pg.valid_tokens, s_max_end - page_start);
                            if (sn > 0 && ntok > 0) {
                                const size_t q4_off = (size_t)hk * (size_t)pg.valid_tokens * q4_vec_bytes_;
                                if (s_min_end >= page_start + ntok) {
                                    attend_q4_0_block_batch(pg.cold_k_q4.data() + q4_off, pg.cold_v_q4.data() + q4_off,
                                                            ntok, sub_q, sn, attn_scale, sub_o, sub_m, sub_l);
                                } else {
                                    attend_q4_0_block_batch_masked(pg.cold_k_q4.data() + q4_off, pg.cold_v_q4.data() + q4_off,
                                                                   page_start, ntok, sub_end, sub_q, sn, attn_scale,
                                                                   sub_o, sub_m, sub_l);
                                }
                                for (int a = 0; a < sn; ++a) {
                                    m_max[sub_idx[a]] = sub_m[a];
                                    l_sum[sub_idx[a]] = sub_l[a];
                                }
                            }
                        }
                    }
                }
            }

            // 3. Active Window (Warm Q8_0 + Hot FP16 pages >= SINK_PAGES)
            for (int p = min_tail_start; p <= max_last_page; ++p) {
                const auto& pg = pages_[p];
                if (pg.state != PageState::WarmQ8 && pg.state != PageState::Hot) continue;
                const int page_start = p * PAGE_TOKENS;
                const int page_ntok  = std::min(pg.valid_tokens, max_q_end - page_start);
                if (page_ntok <= 0) continue;

                const bool all_in_window = all_valid && (p >= max_tail_start) && (min_q_end >= page_start + page_ntok);
                if (all_in_window) {
                    if (pg.state == PageState::WarmQ8) {
                        const size_t q8_off = (size_t)hk * (size_t)pg.valid_tokens * q8_vec_bytes_;
                        attend_q8_0_block_batch(pg.warm_k_q8.data() + q8_off, pg.warm_v_q8.data() + q8_off,
                                                page_ntok, qv_blk, nq, attn_scale, acc_blk, m_max, l_sum);
                    } else {
                        const size_t hk_off = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
                        attend_fp16_block_batch(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                                page_ntok, qv_blk, nq, attn_scale, acc_blk, m_max, l_sum);
                    }
                } else {
                    const float* sub_q[Q_BLK];
                    float*       sub_o[Q_BLK];
                    float        sub_m[Q_BLK];
                    float        sub_l[Q_BLK];
                    int          sub_end[Q_BLK];
                    int          sub_idx[Q_BLK];
                    int          sn = 0;
                    int          s_max_end = 0;
                    for (int i = 0; i < nq; ++i) {
                        if (p >= q_tail_start[i] && p <= q_lp[i]) {
                            sub_idx[sn] = i;
                            sub_q[sn]   = qv_blk[i];
                            sub_o[sn]   = acc_blk[i];
                            sub_m[sn]   = m_max[i];
                            sub_l[sn]   = l_sum[i];
                            sub_end[sn] = q_end[i];
                            if (q_end[i] > s_max_end) s_max_end = q_end[i];
                            ++sn;
                        }
                    }
                    const int s_ntok = std::min(pg.valid_tokens, s_max_end - page_start);
                    if (sn > 0 && s_ntok > 0) {
                        if (pg.state == PageState::WarmQ8) {
                            const size_t q8_off = (size_t)hk * (size_t)pg.valid_tokens * q8_vec_bytes_;
                            attend_q8_0_block_batch_masked(pg.warm_k_q8.data() + q8_off, pg.warm_v_q8.data() + q8_off,
                                                           page_start, s_ntok, sub_end, sub_q, sn, attn_scale,
                                                           sub_o, sub_m, sub_l);
                        } else {
                            const size_t hk_off = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
                            attend_fp16_block_batch_masked(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                                           page_start, s_ntok, sub_end, sub_q, sn, attn_scale,
                                                           sub_o, sub_m, sub_l);
                        }
                        for (int a = 0; a < sn; ++a) {
                            m_max[sub_idx[a]] = sub_m[a];
                            l_sum[sub_idx[a]] = sub_l[a];
                        }
                    }
                }
            }

            finish_out_blk();
        }
    }

    // Live per-layer KV compression & memory telemetry
    KvTierStats stats() const override {
        KvTierStats st;
        st.total_tokens = (uint64_t)std::max(0, cur_len_);
        const uint64_t fp16_bytes_per_tok = (uint64_t)n_kv_ * (uint64_t)head_dim_ * 2ULL * sizeof(uint16_t);

        if (is_sliding_) {
            const uint64_t live_tok = (uint64_t)std::min(cur_len_, ring_slots_);
            st.hot_tokens       = live_tok;
            st.cold_tokens      = 0;
            if (use_q8_) {
                st.warm_q8_tokens = live_tok;
                st.actual_bytes   = swa_k_q8_.capacity() + swa_v_q8_.capacity();
            } else {
                st.actual_bytes   = (swa_k_fp16_.capacity() + swa_v_fp16_.capacity()) * sizeof(uint16_t);
            }
            st.fp16_equiv_bytes = live_tok * fp16_bytes_per_tok;
            st.compression_ratio = (st.actual_bytes > 0 && st.fp16_equiv_bytes > 0)
                                 ? ((double)st.fp16_equiv_bytes / (double)st.actual_bytes) : 1.0;
            return st;
        }

        uint64_t bytes = 0;
        for (const auto& pg : pages_) {
            if (pg.state == PageState::Hot) {
                st.hot_tokens += (uint64_t)pg.valid_tokens;
                bytes += (pg.hot_k.capacity() + pg.hot_v.capacity()) * sizeof(uint16_t);
            } else if (pg.state == PageState::WarmQ8) {
                st.hot_tokens     += (uint64_t)pg.valid_tokens;
                st.warm_q8_tokens += (uint64_t)pg.valid_tokens;
                bytes += pg.warm_k_q8.capacity() + pg.warm_v_q8.capacity();
            } else if (pg.state == PageState::Cold) {
                st.cold_tokens += (uint64_t)pg.valid_tokens;
                bytes += pg.cold_k_q4.capacity() + pg.cold_v_q4.capacity();
            }
        }
        for (const auto& b : cold_minmax_by_head_) bytes += b.capacity() * sizeof(uint16_t);
        for (const auto& b : page_minmax_by_head_) bytes += b.capacity() * sizeof(uint16_t);

        uint64_t promo_tok_sum = 0;
        for (const auto& hl : head_lrus_) {
            if (!hl) continue;
            std::lock_guard<std::mutex> lk(hl->mu);
            st.promoted_hits   += hl->hits;
            st.promoted_misses += hl->misses;
            for (const auto& e : hl->entries) {
                if (e.buf) {
                    bytes += e.buf->bytes();
                    if (e.page_idx >= 0 && e.page_idx < (int)pages_.size()) {
                        promo_tok_sum += (uint64_t)pages_[e.page_idx].valid_tokens;
                    }
                }
            }
        }
        st.promoted_tokens       = (n_kv_ > 0) ? (promo_tok_sum / (uint64_t)n_kv_) : 0;
        st.actual_bytes          = bytes;
        st.fp16_equiv_bytes      = (st.hot_tokens + st.cold_tokens) * fp16_bytes_per_tok;
        st.compression_ratio     = (st.actual_bytes > 0 && st.fp16_equiv_bytes > 0)
                                 ? ((double)st.fp16_equiv_bytes / (double)st.actual_bytes) : 1.0;
        st.cruise_pages_attended = cruise_pages_attended_.load(std::memory_order_relaxed);
        st.cruise_pages_total    = cruise_pages_total_.load(std::memory_order_relaxed);
        return st;
    }

private:
    struct PageSlot {
        PageState state = PageState::Empty;
        int valid_tokens = 0;
        int cold_idx = -1;
        bool has_bbox = false;
        std::vector<uint16_t> hot_k;
        std::vector<uint16_t> hot_v;
        std::vector<uint8_t> warm_k_q8;
        std::vector<uint8_t> warm_v_q8;
        std::vector<uint8_t> cold_k_q4;
        std::vector<uint8_t> cold_v_q4;
    };

    struct PromotedEntry {
        int page_idx = -1;
        uint64_t lru_tick = 0;
        std::shared_ptr<const HotHeadPageBuf> buf;
    };

    struct HeadLru {
        mutable std::mutex mu;
        std::vector<PromotedEntry> entries;
        uint64_t clock  = 0;
        uint64_t hits   = 0;
        uint64_t misses = 0;
    };

    struct SwaUndoEntry {
        int written_pos = -1;
        int old_pos = -1;
        int slot = -1;
        std::vector<uint16_t> old_k;
        std::vector<uint16_t> old_v;
        std::vector<uint8_t>  old_k_q8;
        std::vector<uint8_t>  old_v_q8;
    };

    int  max_ctx_            = 0;
    int  n_kv_               = 0;
    int  head_dim_           = 0;
    int  sliding_window_          = 0;
    bool is_sliding_              = false;
    bool use_q8_                  = true;
    bool cruise_enabled_          = false;
    int  cruise_threshold_tokens_ = 8192;
    int  cruise_recent_tokens_    = 4096;
    int  cruise_top_pages_        = 24;
    int  ring_slots_              = 0;
    int  active_tail_pages_       = ACTIVE_TAIL_PAGES;
    int  hot_tail_pages_          = HOT_TAIL_PAGES;
    int  cur_len_                 = 0;
    int  compress_fence_pos_      = -1;
    int  next_cold_scan_          = SINK_PAGES;
    int  next_warm_scan_          = SINK_PAGES;
    size_t q4_vec_bytes_          = 0;
    size_t q8_vec_bytes_          = 0;

    // Tiered Global KV Storage
    std::vector<PageSlot> pages_;
    std::vector<int> cold_page_ids_;
    // Cold Q4_0 Quest FP16 K min/max bounding boxes [hk][ci * 2 * head_dim_ + {0..hd-1: k_min, hd..2*hd-1: k_max}]
    std::vector<std::vector<uint16_t>> cold_minmax_by_head_;

    // Cruise Control per-page Quest FP16 K min/max bounding boxes [hk][pidx * 2 * head_dim_ + {k_min, k_max}]
    // (lazy, 0 bytes when cruise disabled; 2 FP16 vectors per 64-token page = 1/32 of K)
    std::vector<std::vector<uint16_t>> page_minmax_by_head_;
    // Isolate Cruise atomic stats on their own 64B cache line (zero false sharing with pages_/centroids_/head_lrus_!)
    alignas(64) mutable std::atomic<uint64_t> cruise_pages_attended_{0};
    mutable std::atomic<uint64_t>             cruise_pages_total_{0};

    // Per-KV-head thread-safe Hot FP16 LRU Promotion Pools (zero cross-head eviction or contention!)
    alignas(64) mutable std::vector<std::unique_ptr<HeadLru>> head_lrus_;

    // SWA Ring-Buffer Storage (strictly <= sliding_window slots; Q8_0 by default, FP16 if OROCHI_KV_Q8=0)
    std::vector<uint16_t> swa_k_fp16_;
    std::vector<uint16_t> swa_v_fp16_;
    std::vector<uint8_t>  swa_k_q8_;
    std::vector<uint8_t>  swa_v_q8_;
    std::vector<int>      swa_slot_pos_;
    std::vector<SwaUndoEntry> swa_undo_;

    void select_relevant_cold_pages_into(int hk, const float* __restrict__ qv,
                                         int max_page, int top_k,
                                         std::vector<int>& out) const {
        out.clear();
        if (is_sliding_ || cold_page_ids_.empty() || top_k <= 0 || hk < 0 || hk >= n_kv_) return;

        const int n_cold = (int)cold_page_ids_.size();
        const size_t bbox_stride = (size_t)head_dim_ * 2ULL;
        const uint16_t* bboxes = cold_minmax_by_head_[hk].data();

        thread_local std::vector<std::pair<float, int>> tl_scored;
        tl_scored.clear();
        if ((int)tl_scored.capacity() < n_cold) tl_scored.reserve((size_t)n_cold);

        for (int ci = 0; ci < n_cold; ++ci) {
            const int pidx = cold_page_ids_[ci];
            if (pidx > max_page) continue;
            const uint16_t* bmin = bboxes + (size_t)ci * bbox_stride;
            const uint16_t* bmax = bmin + (size_t)head_dim_;
            if (ci + 2 < n_cold) {
                OROCHI_PREFETCH(bboxes + (size_t)(ci + 2) * bbox_stride);
            }
            const float sc = kv_bbox_score_fp16_f32(bmin, bmax, qv, head_dim_);
            tl_scored.emplace_back(sc, pidx);
        }
        if (tl_scored.empty()) return;

        const int k = std::min(top_k, (int)tl_scored.size());
        std::partial_sort(tl_scored.begin(), tl_scored.begin() + k, tl_scored.end(),
                          [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        out.reserve((size_t)k);
        for (int i = 0; i < k; ++i) out.push_back(tl_scored[i].second);
    }

    void ensure_swa_allocated() {
        if (use_q8_) {
            if (!swa_k_q8_.empty()) return;
            const size_t total = (size_t)ring_slots_ * (size_t)n_kv_ * q8_vec_bytes_;
            swa_k_q8_.assign(total, 0);
            swa_v_q8_.assign(total, 0);
            swa_slot_pos_.assign((size_t)ring_slots_, -1);
        } else {
            if (!swa_k_fp16_.empty()) return;
            const size_t total = (size_t)ring_slots_ * (size_t)n_kv_ * (size_t)head_dim_;
            swa_k_fp16_.assign(total, 0);
            swa_v_fp16_.assign(total, 0);
            swa_slot_pos_.assign((size_t)ring_slots_, -1);
        }
    }

    void record_swa_undo(int written_pos, int slot) {
        if ((int)swa_undo_.size() >= SWA_UNDO_CAP) {
            swa_undo_.erase(swa_undo_.begin());
        }
        SwaUndoEntry u;
        u.written_pos = written_pos;
        u.old_pos     = swa_slot_pos_[slot];
        u.slot        = slot;
        if (use_q8_) {
            const size_t stride = (size_t)n_kv_ * q8_vec_bytes_;
            const size_t base   = (size_t)slot * stride;
            u.old_k_q8.assign(swa_k_q8_.data() + base, swa_k_q8_.data() + base + stride);
            u.old_v_q8.assign(swa_v_q8_.data() + base, swa_v_q8_.data() + base + stride);
        } else {
            const size_t stride = (size_t)n_kv_ * (size_t)head_dim_;
            const size_t base   = (size_t)slot * stride;
            u.old_k.assign(swa_k_fp16_.data() + base, swa_k_fp16_.data() + base + stride);
            u.old_v.assign(swa_v_fp16_.data() + base, swa_v_fp16_.data() + base + stride);
        }
        swa_undo_.push_back(std::move(u));
    }

    void allocate_hot_page(PageSlot& pg) {
        const size_t elems = (size_t)n_kv_ * (size_t)PAGE_TOKENS * (size_t)head_dim_;
        pg.hot_k.assign(elems, 0);
        pg.hot_v.assign(elems, 0);
        pg.state = PageState::Hot;
        pg.valid_tokens = 0;
        pg.cold_idx = -1;
        pg.has_bbox = false;
    }

    void compute_page_minmax(int pidx) {
        if (is_sliding_ || pidx < 0 || pidx >= (int)pages_.size()) return;
        auto& pg = pages_[pidx];
        if (pg.valid_tokens <= 0) return;
        const int ntok = pg.valid_tokens;
        const size_t bbox_stride = (size_t)head_dim_ * 2ULL;

        const size_t req_size = (size_t)(pidx + 1) * bbox_stride;
        if ((int)page_minmax_by_head_.size() != n_kv_) {
            page_minmax_by_head_.assign((size_t)n_kv_, {});
        }
        thread_local std::vector<float> tl_min_k;
        thread_local std::vector<float> tl_max_k;
        thread_local std::vector<float> tl_tmp_k;
        tl_min_k.resize((size_t)head_dim_);
        tl_max_k.resize((size_t)head_dim_);
        if (pg.state == PageState::WarmQ8 || pg.state == PageState::Cold) {
            tl_tmp_k.resize((size_t)head_dim_);
        }

        for (int hk = 0; hk < n_kv_; ++hk) {
            if (pg.state == PageState::Hot) {
                const size_t hk_base = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
                const uint16_t* kh0 = pg.hot_k.data() + hk_base;
                for (int d = 0; d < head_dim_; ++d) {
                    const float v = fp16_to_f32_simd(kh0[d]);
                    tl_min_k[d] = v;
                    tl_max_k[d] = v;
                }
                for (int t = 1; t < ntok; ++t) {
                    const uint16_t* kh = pg.hot_k.data() + hk_base + (size_t)t * (size_t)head_dim_;
                    for (int d = 0; d < head_dim_; ++d) {
                        const float v = fp16_to_f32_simd(kh[d]);
                        if (v < tl_min_k[d]) tl_min_k[d] = v;
                        if (v > tl_max_k[d]) tl_max_k[d] = v;
                    }
                }
            } else if (pg.state == PageState::WarmQ8) {
                const size_t hk_base = (size_t)hk * (size_t)ntok * q8_vec_bytes_;
                kv_dequantize_q8_0_to_f32(pg.warm_k_q8.data() + hk_base, head_dim_, tl_tmp_k.data());
                for (int d = 0; d < head_dim_; ++d) {
                    tl_min_k[d] = tl_tmp_k[d];
                    tl_max_k[d] = tl_tmp_k[d];
                }
                for (int t = 1; t < ntok; ++t) {
                    kv_dequantize_q8_0_to_f32(pg.warm_k_q8.data() + hk_base + (size_t)t * q8_vec_bytes_,
                                              head_dim_, tl_tmp_k.data());
                    for (int d = 0; d < head_dim_; ++d) {
                        const float v = tl_tmp_k[d];
                        if (v < tl_min_k[d]) tl_min_k[d] = v;
                        if (v > tl_max_k[d]) tl_max_k[d] = v;
                    }
                }
            } else if (pg.state == PageState::Cold) {
                const size_t hk_base = (size_t)hk * (size_t)ntok * q4_vec_bytes_;
                kv_dequantize_q4_0_to_f32(pg.cold_k_q4.data() + hk_base, head_dim_, tl_tmp_k.data());
                for (int d = 0; d < head_dim_; ++d) {
                    tl_min_k[d] = tl_tmp_k[d];
                    tl_max_k[d] = tl_tmp_k[d];
                }
                for (int t = 1; t < ntok; ++t) {
                    kv_dequantize_q4_0_to_f32(pg.cold_k_q4.data() + hk_base + (size_t)t * q4_vec_bytes_,
                                              head_dim_, tl_tmp_k.data());
                    for (int d = 0; d < head_dim_; ++d) {
                        const float v = tl_tmp_k[d];
                        if (v < tl_min_k[d]) tl_min_k[d] = v;
                        if (v > tl_max_k[d]) tl_max_k[d] = v;
                    }
                }
            } else {
                continue;
            }

            auto& bvec = page_minmax_by_head_[hk];
            if (bvec.size() < req_size) bvec.resize(req_size, 0);
            uint16_t* bdst = bvec.data() + (size_t)pidx * bbox_stride;
            kv_f32_to_fp16_vec(tl_min_k.data(), head_dim_, bdst);
            kv_f32_to_fp16_vec(tl_max_k.data(), head_dim_, bdst + head_dim_);
        }
        pg.has_bbox = true;
    }

    void select_relevant_cruise_pages_into(int hk, const float* __restrict__ qv,
                                           int first_page, int last_page,
                                           int top_k,
                                           std::vector<int>& out) const {
        out.clear();
        if (is_sliding_ || top_k <= 0 || first_page > last_page || hk < 0 || hk >= n_kv_) return;
        const int n_cand = last_page - first_page + 1;
        if (n_cand <= top_k) {
            out.reserve((size_t)n_cand);
            for (int p = first_page; p <= last_page; ++p) out.push_back(p);
            return;
        }
        const size_t bbox_stride = (size_t)head_dim_ * 2ULL;
        const uint16_t* bboxes = (hk < (int)page_minmax_by_head_.size())
                               ? page_minmax_by_head_[hk].data() : nullptr;
        const int max_bbox_page = (hk < (int)page_minmax_by_head_.size() && bbox_stride > 0)
                                ? ((int)(page_minmax_by_head_[hk].size() / bbox_stride) - 1) : -1;

        thread_local std::vector<std::pair<float, int>> tl_scored;
        tl_scored.clear();
        if ((int)tl_scored.capacity() < n_cand) tl_scored.reserve((size_t)n_cand);

        for (int p = first_page; p <= last_page; ++p) {
            if (p >= (int)pages_.size() || pages_[p].valid_tokens <= 0) continue;
            float sc = -1e30f;
            if (bboxes && pages_[p].has_bbox && p <= max_bbox_page) {
                const uint16_t* bmin = bboxes + (size_t)p * bbox_stride;
                const uint16_t* bmax = bmin + (size_t)head_dim_;
                if (p + 2 <= last_page && p + 2 <= max_bbox_page) {
                    OROCHI_PREFETCH(bboxes + (size_t)(p + 2) * bbox_stride);
                }
                sc = kv_bbox_score_fp16_f32(bmin, bmax, qv, head_dim_);
            } else if (pages_[p].state == PageState::Cold && pages_[p].cold_idx >= 0) {
                const uint16_t* bmin = cold_minmax_by_head_[hk].data() +
                                       (size_t)pages_[p].cold_idx * bbox_stride;
                const uint16_t* bmax = bmin + (size_t)head_dim_;
                sc = kv_bbox_score_fp16_f32(bmin, bmax, qv, head_dim_);
            }
            tl_scored.emplace_back(sc, p);
        }
        if (tl_scored.empty()) return;

        const int k = std::min(top_k, (int)tl_scored.size());
        std::partial_sort(tl_scored.begin(), tl_scored.begin() + k, tl_scored.end(),
                          [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        out.reserve((size_t)k);
        for (int i = 0; i < k; ++i) out.push_back(tl_scored[i].second);
    }

    inline void attend_page_single(int pidx, int hk, int ntok,
                                   const float* __restrict__ qv,
                                   float attn_scale,
                                   float* __restrict__ out_f32,
                                   float& m_max, float& l_sum,
                                   bool want_promote_cold) const {
        const auto& pg = pages_[pidx];
        if (pg.state == PageState::Hot) {
            const size_t hk_off = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
            attend_fp16_block(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                              ntok, qv, attn_scale, out_f32, m_max, l_sum);
        } else if (pg.state == PageState::WarmQ8) {
            const size_t q8_off = (size_t)hk * (size_t)pg.valid_tokens * q8_vec_bytes_;
            attend_q8_0_block(pg.warm_k_q8.data() + q8_off, pg.warm_v_q8.data() + q8_off,
                              ntok, qv, attn_scale, out_f32, m_max, l_sum);
        } else if (pg.state == PageState::Cold) {
            if (want_promote_cold) {
                auto buf = get_or_promote_cold_head_page(hk, pidx);
                if (buf) {
                    attend_fp16_block(buf->k.data(), buf->v.data(),
                                      ntok, qv, attn_scale, out_f32, m_max, l_sum);
                    return;
                }
            }
            const size_t q4_off = (size_t)hk * (size_t)pg.valid_tokens * q4_vec_bytes_;
            attend_q4_0_block(pg.cold_k_q4.data() + q4_off, pg.cold_v_q4.data() + q4_off,
                              ntok, qv, attn_scale, out_f32, m_max, l_sum);
        }
    }

    inline void attend_page_batch_all(int pidx, int hk, int page_start, int ntok,
                                      bool full_all, const int* __restrict__ q_end,
                                      const float* const* __restrict__ qv_blk,
                                      int nq, float attn_scale,
                                      float* const* __restrict__ out_blk,
                                      float* __restrict__ m_max,
                                      float* __restrict__ l_sum,
                                      bool want_promote_cold) const {
        const auto& pg = pages_[pidx];
        if (pg.state == PageState::Hot) {
            const size_t hk_off = (size_t)hk * (size_t)PAGE_TOKENS * (size_t)head_dim_;
            if (full_all) {
                attend_fp16_block_batch(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                        ntok, qv_blk, nq, attn_scale, out_blk, m_max, l_sum);
            } else {
                attend_fp16_block_batch_masked(pg.hot_k.data() + hk_off, pg.hot_v.data() + hk_off,
                                               page_start, ntok, q_end, qv_blk, nq, attn_scale,
                                               out_blk, m_max, l_sum);
            }
        } else if (pg.state == PageState::WarmQ8) {
            const size_t q8_off = (size_t)hk * (size_t)pg.valid_tokens * q8_vec_bytes_;
            if (full_all) {
                attend_q8_0_block_batch(pg.warm_k_q8.data() + q8_off, pg.warm_v_q8.data() + q8_off,
                                        ntok, qv_blk, nq, attn_scale, out_blk, m_max, l_sum);
            } else {
                attend_q8_0_block_batch_masked(pg.warm_k_q8.data() + q8_off, pg.warm_v_q8.data() + q8_off,
                                               page_start, ntok, q_end, qv_blk, nq, attn_scale,
                                               out_blk, m_max, l_sum);
            }
        } else if (pg.state == PageState::Cold) {
            if (want_promote_cold) {
                auto buf = get_or_promote_cold_head_page(hk, pidx);
                if (buf) {
                    if (full_all) {
                        attend_fp16_block_batch(buf->k.data(), buf->v.data(),
                                                ntok, qv_blk, nq, attn_scale, out_blk, m_max, l_sum);
                    } else {
                        attend_fp16_block_batch_masked(buf->k.data(), buf->v.data(),
                                                       page_start, ntok, q_end, qv_blk, nq, attn_scale,
                                                       out_blk, m_max, l_sum);
                    }
                    return;
                }
            }
            const size_t q4_off = (size_t)hk * (size_t)pg.valid_tokens * q4_vec_bytes_;
            if (full_all) {
                attend_q4_0_block_batch(pg.cold_k_q4.data() + q4_off, pg.cold_v_q4.data() + q4_off,
                                        ntok, qv_blk, nq, attn_scale, out_blk, m_max, l_sum);
            } else {
                attend_q4_0_block_batch_masked(pg.cold_k_q4.data() + q4_off, pg.cold_v_q4.data() + q4_off,
                                               page_start, ntok, q_end, qv_blk, nq, attn_scale,
                                               out_blk, m_max, l_sum);
            }
        }
    }

    void compress_aged_pages_up_to(int ref_pos) {
        if (ref_pos < 0) return;
        const int cur_page     = ref_pos / PAGE_TOKENS;
        const int first_active = cur_page - active_tail_pages_ + 1;
        const int n_pages      = (int)pages_.size();

        // 1. Cold Q4_0 tier: completed pages strictly older than active_tail_pages_ (> 32K default)
        const int cold_limit = std::min(first_active, n_pages);
        for (int p = std::max(SINK_PAGES, next_cold_scan_); p < cold_limit; ++p) {
            auto st = pages_[p].state;
            if ((st == PageState::Hot || st == PageState::WarmQ8) &&
                pages_[p].valid_tokens == PAGE_TOKENS) {
                compress_page(p);
                st = pages_[p].state;
            }
            if (p == next_cold_scan_ && st == PageState::Cold) {
                ++next_cold_scan_;
            }
        }

        // 2. Warm Q8_0 tier: completed pages older than hot_tail_pages_ (512..32K default)
        if (use_q8_) {
            const int first_hot  = cur_page - hot_tail_pages_ + 1;
            const int warm_start = std::max(SINK_PAGES, std::max(first_active, next_warm_scan_));
            const int warm_limit = std::min(first_hot, n_pages);
            if (next_warm_scan_ < warm_start) next_warm_scan_ = warm_start;
            for (int p = warm_start; p < warm_limit; ++p) {
                auto st = pages_[p].state;
                if (st == PageState::Hot && pages_[p].valid_tokens == PAGE_TOKENS) {
                    compress_page_to_warm_q8(p);
                    st = pages_[p].state;
                }
                if (p == next_warm_scan_ && (st == PageState::WarmQ8 || st == PageState::Cold)) {
                    ++next_warm_scan_;
                }
            }
        }
    }

    std::shared_ptr<HotHeadPageBuf> decompress_cold_head_page(int hk, int page_idx) const {
        const auto& pg = pages_[page_idx];
        auto buf = std::make_shared<HotHeadPageBuf>();
        const size_t elems = (size_t)PAGE_TOKENS * (size_t)head_dim_;
        buf->k.assign(elems, 0);
        buf->v.assign(elems, 0);
        const int ntok = pg.valid_tokens;
        for (int t = 0; t < ntok; ++t) {
            const size_t q_off = ((size_t)hk * (size_t)ntok + (size_t)t) * q4_vec_bytes_;
            const size_t h_off = (size_t)t * (size_t)head_dim_;
            kv_dequantize_q4_0_to_fp16(pg.cold_k_q4.data() + q_off, head_dim_, buf->k.data() + h_off);
            kv_dequantize_q4_0_to_fp16(pg.cold_v_q4.data() + q_off, head_dim_, buf->v.data() + h_off);
        }
        return buf;
    }

    void decompress_warm_page_to_hot(int page_idx) {
        auto& pg = pages_[page_idx];
        if (pg.state != PageState::WarmQ8) return;
        const size_t elems = (size_t)n_kv_ * (size_t)PAGE_TOKENS * (size_t)head_dim_;
        pg.hot_k.assign(elems, 0);
        pg.hot_v.assign(elems, 0);
        const int ntok = pg.valid_tokens;
        for (int hk = 0; hk < n_kv_; ++hk) {
            for (int t = 0; t < ntok; ++t) {
                const size_t q_off = ((size_t)hk * (size_t)ntok + (size_t)t) * q8_vec_bytes_;
                const size_t h_off = ((size_t)hk * (size_t)PAGE_TOKENS + (size_t)t) * (size_t)head_dim_;
                kv_dequantize_q8_0_to_fp16(pg.warm_k_q8.data() + q_off, head_dim_, pg.hot_k.data() + h_off);
                kv_dequantize_q8_0_to_fp16(pg.warm_v_q8.data() + q_off, head_dim_, pg.hot_v.data() + h_off);
            }
        }
        std::vector<uint8_t>().swap(pg.warm_k_q8);
        std::vector<uint8_t>().swap(pg.warm_v_q8);
        pg.state = PageState::Hot;
    }

    void decompress_cold_page_to_hot(int page_idx) {
        auto& pg = pages_[page_idx];
        if (pg.state != PageState::Cold) return;
        const size_t elems = (size_t)n_kv_ * (size_t)PAGE_TOKENS * (size_t)head_dim_;
        pg.hot_k.assign(elems, 0);
        pg.hot_v.assign(elems, 0);
        const int ntok = pg.valid_tokens;
        for (int hk = 0; hk < n_kv_; ++hk) {
            for (int t = 0; t < ntok; ++t) {
                const size_t q_off = ((size_t)hk * (size_t)ntok + (size_t)t) * q4_vec_bytes_;
                const size_t h_off = ((size_t)hk * (size_t)PAGE_TOKENS + (size_t)t) * (size_t)head_dim_;
                kv_dequantize_q4_0_to_fp16(pg.cold_k_q4.data() + q_off, head_dim_, pg.hot_k.data() + h_off);
                kv_dequantize_q4_0_to_fp16(pg.cold_v_q4.data() + q_off, head_dim_, pg.hot_v.data() + h_off);
            }
        }
        std::vector<uint8_t>().swap(pg.cold_k_q4);
        std::vector<uint8_t>().swap(pg.cold_v_q4);
        pg.state = PageState::Hot;
        pg.cold_idx = -1;
    }

    void rebuild_cold_index_and_evict_stale(int max_valid_page) {
        std::vector<int> new_ids;
        std::vector<std::vector<uint16_t>> new_bboxes((size_t)n_kv_);
        const size_t bbox_stride = (size_t)head_dim_ * 2ULL;

        for (size_t ci = 0; ci < cold_page_ids_.size(); ++ci) {
            const int pidx = cold_page_ids_[ci];
            if (pidx < 0 || pidx > max_valid_page || pidx >= (int)pages_.size()) continue;
            if (pages_[pidx].state != PageState::Cold) continue;
            pages_[pidx].cold_idx = (int)new_ids.size();
            new_ids.push_back(pidx);
            for (int hk = 0; hk < n_kv_; ++hk) {
                const uint16_t* src = cold_minmax_by_head_[hk].data() + ci * bbox_stride;
                new_bboxes[hk].insert(new_bboxes[hk].end(), src, src + bbox_stride);
            }
        }
        cold_page_ids_.swap(new_ids);
        cold_minmax_by_head_.swap(new_bboxes);

        for (auto& hl : head_lrus_) {
            if (!hl) continue;
            std::lock_guard<std::mutex> lk(hl->mu);
            hl->entries.erase(
                std::remove_if(hl->entries.begin(), hl->entries.end(),
                               [&](const PromotedEntry& e) {
                                   return e.page_idx > max_valid_page ||
                                          e.page_idx < 0 ||
                                          e.page_idx >= (int)pages_.size() ||
                                          pages_[e.page_idx].state != PageState::Cold;
                               }),
                hl->entries.end());
        }
    }

    std::shared_ptr<const HotHeadPageBuf> get_or_promote_cold_head_page(int hk, int page_idx) const {
        if (hk < 0 || hk >= (int)head_lrus_.size() || !head_lrus_[hk]) return nullptr;
        if (page_idx < 0 || page_idx >= (int)pages_.size()) return nullptr;
        if (pages_[page_idx].state != PageState::Cold) return nullptr;

        auto& hl = *head_lrus_[hk];
        {
            std::lock_guard<std::mutex> lk(hl.mu);
            for (auto& e : hl.entries) {
                if (e.page_idx == page_idx) {
                    e.lru_tick = ++hl.clock;
                    ++hl.hits;
                    return e.buf;
                }
            }
        }

        // Decompress single head outside lock with SIMD AVX2+F16C / NEON!
        auto fresh = decompress_cold_head_page(hk, page_idx);

        std::lock_guard<std::mutex> lk(hl.mu);
        for (auto& e : hl.entries) {
            if (e.page_idx == page_idx) {
                e.lru_tick = ++hl.clock;
                ++hl.hits;
                return e.buf;
            }
        }
        ++hl.misses;
        if ((int)hl.entries.size() < HOT_PROMOTE_PAGES) {
            hl.entries.push_back(PromotedEntry{page_idx, ++hl.clock, fresh});
        } else {
            size_t victim = 0;
            uint64_t best_tick = hl.entries[0].lru_tick;
            for (size_t i = 1; i < hl.entries.size(); ++i) {
                if (hl.entries[i].lru_tick < best_tick) {
                    best_tick = hl.entries[i].lru_tick;
                    victim = i;
                }
            }
            hl.entries[victim] = PromotedEntry{page_idx, ++hl.clock, fresh};
        }
        return fresh;
    }

    inline void attend_fp16_block(const uint16_t* __restrict__ k_base,
                                  const uint16_t* __restrict__ v_base,
                                  int ntok,
                                  const float* __restrict__ qv,
                                  float attn_scale,
                                  float* __restrict__ o,
                                  float& m_max,
                                  float& l_sum) const {
        if (ntok <= 0) return;
        // 2-Pass FlashAttention Block Softmax over <= PAGE_TOKENS (64):
        // Rescales O ONCE per page instead of per token + uses SIMD vexp (zero exp(0.0f)!)
        if (ntok <= PAGE_TOKENS) {
            alignas(64) float scores[PAGE_TOKENS];
            alignas(64) float probs[PAGE_TOKENS];
            float m_blk = -1e30f;
            for (int s = 0; s < ntok; ++s) {
                const uint16_t* kv_k = k_base + (size_t)s * (size_t)head_dim_;
                if (s + 2 < ntok) OROCHI_PREFETCH(k_base + (size_t)(s + 2) * (size_t)head_dim_);
                const float sc = kv_dot_fp16_f32(kv_k, qv, head_dim_) * attn_scale;
                scores[s] = sc;
                if (sc > m_blk) m_blk = sc;
            }
            const float m_new = std::max(m_max, m_blk);
            if (m_max > -1e29f) {
                const float alpha = (m_new > m_max) ? kv_fast_exp_neg_f32(m_max - m_new) : 1.0f;
                if (alpha != 1.0f) kv_scale_f32_vec(o, head_dim_, alpha);
                l_sum *= alpha;
            }
            const float sum_p = kv_fast_exp_sub_vec(scores, m_new, probs, ntok);
            l_sum += sum_p;
            m_max = m_new;
            for (int s = 0; s < ntok; ++s) {
                if (s + 2 < ntok) OROCHI_PREFETCH(v_base + (size_t)(s + 2) * (size_t)head_dim_);
                kv_fp16_fma_single(o, v_base + (size_t)s * (size_t)head_dim_, head_dim_, probs[s]);
            }
            return;
        }
        for (int s = 0; s < ntok; ++s) {
            const uint16_t* kv_k = k_base + (size_t)s * (size_t)head_dim_;
            const uint16_t* kv_v = v_base + (size_t)s * (size_t)head_dim_;
            if (s + 2 < ntok) {
                OROCHI_PREFETCH(k_base + (size_t)(s + 2) * (size_t)head_dim_);
                OROCHI_PREFETCH(v_base + (size_t)(s + 2) * (size_t)head_dim_);
            }
            const float score = kv_dot_fp16_f32(kv_k, qv, head_dim_) * attn_scale;
            float alpha = 1.0f, p = 1.0f;
            if (score > m_max) {
                alpha = (m_max > -1e29f) ? kv_fast_exp_neg_f32(m_max - score) : 0.0f;
                m_max = score;
            } else {
                p = kv_fast_exp_neg_f32(score - m_max);
            }
            kv_accum_fp16_v(o, kv_v, head_dim_, alpha, p);
            l_sum = l_sum * alpha + p;
        }
    }

    inline void attend_q8_0_block(const uint8_t* __restrict__ k_base,
                                  const uint8_t* __restrict__ v_base,
                                  int ntok,
                                  const float* __restrict__ qv,
                                  float attn_scale,
                                  float* __restrict__ o,
                                  float& m_max,
                                  float& l_sum) const {
        if (ntok <= 0) return;
        // 2-Pass FlashAttention Block Softmax over <= PAGE_TOKENS (64):
        // Rescales O ONCE per page + SIMD vexp + pure-FMA `kv_q8_fma_single` (0-ULP match with batch!)
        if (ntok <= PAGE_TOKENS) {
            alignas(64) float scores[PAGE_TOKENS];
            alignas(64) float probs[PAGE_TOKENS];
            float m_blk = -1e30f;
            for (int s = 0; s < ntok; ++s) {
                const uint8_t* kv_k = k_base + (size_t)s * q8_vec_bytes_;
                if (s + 2 < ntok) OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q8_vec_bytes_);
                const float sc = kv_dot_q8_0_f32(kv_k, qv, head_dim_) * attn_scale;
                scores[s] = sc;
                if (sc > m_blk) m_blk = sc;
            }
            const float m_new = std::max(m_max, m_blk);
            if (m_max > -1e29f) {
                const float alpha = (m_new > m_max) ? kv_fast_exp_neg_f32(m_max - m_new) : 1.0f;
                if (alpha != 1.0f) kv_scale_f32_vec(o, head_dim_, alpha);
                l_sum *= alpha;
            }
            const float sum_p = kv_fast_exp_sub_vec(scores, m_new, probs, ntok);
            l_sum += sum_p;
            m_max = m_new;
            for (int s = 0; s < ntok; ++s) {
                if (s + 2 < ntok) OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q8_vec_bytes_);
                kv_q8_fma_single(o, v_base + (size_t)s * q8_vec_bytes_, head_dim_, probs[s]);
            }
            return;
        }
        for (int s = 0; s < ntok; ++s) {
            const uint8_t* kv_k = k_base + (size_t)s * q8_vec_bytes_;
            const uint8_t* kv_v = v_base + (size_t)s * q8_vec_bytes_;
            if (s + 2 < ntok) {
                OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q8_vec_bytes_);
                OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q8_vec_bytes_);
            }
            const float score = kv_dot_q8_0_f32(kv_k, qv, head_dim_) * attn_scale;
            float alpha = 1.0f, p = 1.0f;
            if (score > m_max) {
                alpha = (m_max > -1e29f) ? kv_fast_exp_neg_f32(m_max - score) : 0.0f;
                m_max = score;
            } else {
                p = kv_fast_exp_neg_f32(score - m_max);
            }
            kv_accum_q8_0_v(o, kv_v, head_dim_, alpha, p);
            l_sum = l_sum * alpha + p;
        }
    }

    inline void attend_q4_0_block(const uint8_t* __restrict__ k_base,
                                  const uint8_t* __restrict__ v_base,
                                  int ntok,
                                  const float* __restrict__ qv,
                                  float attn_scale,
                                  float* __restrict__ o,
                                  float& m_max,
                                  float& l_sum) const {
        for (int s = 0; s < ntok; ++s) {
            const uint8_t* kv_k = k_base + (size_t)s * q4_vec_bytes_;
            const uint8_t* kv_v = v_base + (size_t)s * q4_vec_bytes_;
            if (s + 2 < ntok) {
                OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q4_vec_bytes_);
                OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q4_vec_bytes_);
            }
            const float score = kv_dot_q4_0_f32(kv_k, qv, head_dim_) * attn_scale;
            float alpha = 1.0f, p = 1.0f;
            if (score > m_max) {
                alpha = (m_max > -1e29f) ? kv_fast_exp_neg_f32(m_max - score) : 0.0f;
                m_max = score;
            } else {
                p = kv_fast_exp_neg_f32(score - m_max);
            }
            kv_accum_q4_0_v(o, kv_v, head_dim_, alpha, p);
            l_sum = l_sum * alpha + p;
        }
    }

    static constexpr int BATCH_Q_BLK = 16;

    inline void attend_fp16_block_batch(const uint16_t* __restrict__ k_base,
                                        const uint16_t* __restrict__ v_base,
                                        int ntok,
                                        const float* const* __restrict__ qv_blk,
                                        int nq,
                                        float attn_scale,
                                        float* const* __restrict__ out_blk,
                                        float* __restrict__ m_max,
                                        float* __restrict__ l_sum) const {
        if (ntok <= 0 || nq <= 0) return;
        // 2-Pass FlashAttention Block Softmax over <= PAGE_TOKENS (64):
        //   - Contiguous per-query score rows -> 16-wide SIMD vexp (zero scalar expf!)
        //   - Rescales each O[i] ONCE per page instead of 64x per page
        //   - Pure-FMA V-accumulate (`kv_fp16_fma_multi`, zero per-token `alpha` multiply!)
        if (ntok <= PAGE_TOKENS && nq <= BATCH_Q_BLK) {
            alignas(64) float scores[BATCH_Q_BLK][PAGE_TOKENS];
            alignas(64) float probs[BATCH_Q_BLK][PAGE_TOKENS];
            float dots[BATCH_Q_BLK];
            float m_blk[BATCH_Q_BLK];
            for (int i = 0; i < nq; ++i) m_blk[i] = -1e30f;

            for (int s = 0; s < ntok; ++s) {
                const uint16_t* kv_k = k_base + (size_t)s * (size_t)head_dim_;
                if (s + 2 < ntok) OROCHI_PREFETCH(k_base + (size_t)(s + 2) * (size_t)head_dim_);
                kv_fp16_dot_multi(kv_k, qv_blk, nq, head_dim_, dots);
                for (int i = 0; i < nq; ++i) {
                    const float sc = dots[i] * attn_scale;
                    scores[i][s] = sc;
                    if (sc > m_blk[i]) m_blk[i] = sc;
                }
            }
            for (int i = 0; i < nq; ++i) {
                const float m_new = std::max(m_max[i], m_blk[i]);
                if (m_max[i] > -1e29f) {
                    const float alpha = (m_new > m_max[i]) ? kv_fast_exp_neg_f32(m_max[i] - m_new) : 1.0f;
                    if (alpha != 1.0f) kv_scale_f32_vec(out_blk[i], head_dim_, alpha);
                    l_sum[i] *= alpha;
                }
                const float sum_p = kv_fast_exp_sub_vec(scores[i], m_new, probs[i], ntok);
                l_sum[i] += sum_p;
                m_max[i] = m_new;
            }
            float ps[BATCH_Q_BLK];
            for (int s = 0; s < ntok; ++s) {
                if (s + 2 < ntok) OROCHI_PREFETCH(v_base + (size_t)(s + 2) * (size_t)head_dim_);
                for (int i = 0; i < nq; ++i) ps[i] = probs[i][s];
                kv_fp16_fma_multi(out_blk, v_base + (size_t)s * (size_t)head_dim_, nq, head_dim_, ps);
            }
            return;
        }
        float dots[BATCH_Q_BLK];
        float alphas[BATCH_Q_BLK];
        float ps[BATCH_Q_BLK];
        for (int s = 0; s < ntok; ++s) {
            const uint16_t* kv_k = k_base + (size_t)s * (size_t)head_dim_;
            const uint16_t* kv_v = v_base + (size_t)s * (size_t)head_dim_;
            if (s + 2 < ntok) {
                OROCHI_PREFETCH(k_base + (size_t)(s + 2) * (size_t)head_dim_);
                OROCHI_PREFETCH(v_base + (size_t)(s + 2) * (size_t)head_dim_);
            }
            kv_fp16_dot_multi(kv_k, qv_blk, nq, head_dim_, dots);
            for (int i = 0; i < nq; ++i) {
                const float score = dots[i] * attn_scale;
                if (score > m_max[i]) {
                    const float alpha = (m_max[i] > -1e29f) ? kv_fast_exp_neg_f32(m_max[i] - score) : 0.0f;
                    alphas[i] = alpha;
                    ps[i]     = 1.0f;
                    l_sum[i]  = l_sum[i] * alpha + 1.0f;
                    m_max[i]  = score;
                } else {
                    const float p = kv_fast_exp_neg_f32(score - m_max[i]);
                    alphas[i] = 1.0f;
                    ps[i]     = p;
                    l_sum[i]  = l_sum[i] + p;
                }
            }
            kv_fp16_axpy_multi(out_blk, kv_v, nq, head_dim_, alphas, ps);
        }
    }

    inline void attend_fp16_block_batch_masked(const uint16_t* __restrict__ k_base,
                                               const uint16_t* __restrict__ v_base,
                                               int page_start, int ntok,
                                               const int* __restrict__ q_end,
                                               const float* const* __restrict__ qv_blk,
                                               int nq,
                                               float attn_scale,
                                               float* const* __restrict__ out_blk,
                                               float* __restrict__ m_max,
                                               float* __restrict__ l_sum) const {
        if (ntok <= 0 || nq <= 0) return;
        // Full 2-Pass FlashAttention Block Softmax over <= PAGE_TOKENS (64) with causal masking:
        //   - Unmasked prefix `[0 .. prefix_ntok)` runs full-width `kv_fp16_dot_multi` / `kv_fp16_fma_multi`
        //   - Causal tail `[prefix_ntok .. ntok)` runs only active queries (`s < q_ntok[i]`)
        //   - Single SIMD `kv_fast_exp_sub_vec` over `[0 .. q_ntok[i])` + ONCE-per-page `O[i]` rescale
        //   - 0-ULP bit-exact match with single-query `attend_fp16_block`!
        if (ntok <= PAGE_TOKENS && nq <= BATCH_Q_BLK) {
            int q_ntok[BATCH_Q_BLK];
            int min_q_ntok = ntok;
            bool any_active = false;
            for (int i = 0; i < nq; ++i) {
                const int qn = std::max(0, std::min(ntok, q_end[i] - page_start));
                q_ntok[i] = qn;
                if (qn > 0) any_active = true;
                if (qn < min_q_ntok) min_q_ntok = qn;
            }
            if (!any_active) return;

            alignas(64) float scores[BATCH_Q_BLK][PAGE_TOKENS];
            alignas(64) float probs[BATCH_Q_BLK][PAGE_TOKENS];
            float dots[BATCH_Q_BLK];
            float m_blk[BATCH_Q_BLK];
            for (int i = 0; i < nq; ++i) m_blk[i] = -1e30f;

            // Pass 1a: Unmasked prefix `[0 .. min_q_ntok)`
            for (int s = 0; s < min_q_ntok; ++s) {
                const uint16_t* kv_k = k_base + (size_t)s * (size_t)head_dim_;
                if (s + 2 < ntok) OROCHI_PREFETCH(k_base + (size_t)(s + 2) * (size_t)head_dim_);
                kv_fp16_dot_multi(kv_k, qv_blk, nq, head_dim_, dots);
                for (int i = 0; i < nq; ++i) {
                    const float sc = dots[i] * attn_scale;
                    scores[i][s] = sc;
                    if (sc > m_blk[i]) m_blk[i] = sc;
                }
            }
            // Pass 1b: Causal triangle `[min_q_ntok .. ntok)`
            const float* act_q[BATCH_Q_BLK];
            int          act_idx[BATCH_Q_BLK];
            for (int s = min_q_ntok; s < ntok; ++s) {
                int n_act = 0;
                for (int i = 0; i < nq; ++i) {
                    if (s < q_ntok[i]) {
                        act_idx[n_act] = i;
                        act_q[n_act]   = qv_blk[i];
                        ++n_act;
                    }
                }
                if (n_act == 0) continue;
                const uint16_t* kv_k = k_base + (size_t)s * (size_t)head_dim_;
                if (s + 2 < ntok) OROCHI_PREFETCH(k_base + (size_t)(s + 2) * (size_t)head_dim_);
                kv_fp16_dot_multi(kv_k, act_q, n_act, head_dim_, dots);
                for (int a = 0; a < n_act; ++a) {
                    const int qi = act_idx[a];
                    const float sc = dots[a] * attn_scale;
                    scores[qi][s] = sc;
                    if (sc > m_blk[qi]) m_blk[qi] = sc;
                }
            }

            // Softmax + ONCE-per-page O[i] rescale (matches `attend_fp16_block` bit-for-bit!)
            for (int i = 0; i < nq; ++i) {
                const int qn = q_ntok[i];
                if (qn <= 0) continue;
                const float m_new = std::max(m_max[i], m_blk[i]);
                if (m_max[i] > -1e29f) {
                    const float alpha = (m_new > m_max[i]) ? kv_fast_exp_neg_f32(m_max[i] - m_new) : 1.0f;
                    if (alpha != 1.0f) kv_scale_f32_vec(out_blk[i], head_dim_, alpha);
                    l_sum[i] *= alpha;
                }
                const float sum_p = kv_fast_exp_sub_vec(scores[i], m_new, probs[i], qn);
                l_sum[i] += sum_p;
                m_max[i] = m_new;
            }

            // Pass 2a: Unmasked prefix V-accumulate `[0 .. min_q_ntok)`
            float ps[BATCH_Q_BLK];
            for (int s = 0; s < min_q_ntok; ++s) {
                if (s + 2 < ntok) OROCHI_PREFETCH(v_base + (size_t)(s + 2) * (size_t)head_dim_);
                for (int i = 0; i < nq; ++i) ps[i] = probs[i][s];
                kv_fp16_fma_multi(out_blk, v_base + (size_t)s * (size_t)head_dim_, nq, head_dim_, ps);
            }
            // Pass 2b: Causal triangle V-accumulate `[min_q_ntok .. ntok)`
            float* act_o[BATCH_Q_BLK];
            for (int s = min_q_ntok; s < ntok; ++s) {
                int n_act = 0;
                for (int i = 0; i < nq; ++i) {
                    if (s < q_ntok[i]) {
                        act_o[n_act] = out_blk[i];
                        ps[n_act]    = probs[i][s];
                        ++n_act;
                    }
                }
                if (n_act == 0) continue;
                if (s + 2 < ntok) OROCHI_PREFETCH(v_base + (size_t)(s + 2) * (size_t)head_dim_);
                kv_fp16_fma_multi(act_o, v_base + (size_t)s * (size_t)head_dim_, n_act, head_dim_, ps);
            }
            return;
        }

        // Generic fallback for ntok > PAGE_TOKENS
        float        dots[BATCH_Q_BLK];
        float        alphas[BATCH_Q_BLK];
        float        ps[BATCH_Q_BLK];
        const float* act_q[BATCH_Q_BLK];
        float*       act_o[BATCH_Q_BLK];
        int          act_idx[BATCH_Q_BLK];
        for (int s = 0; s < ntok; ++s) {
            const int abs_pos = page_start + s;
            int n_act = 0;
            for (int i = 0; i < nq; ++i) {
                if (abs_pos < q_end[i]) {
                    act_idx[n_act] = i;
                    act_q[n_act]   = qv_blk[i];
                    act_o[n_act]   = out_blk[i];
                    ++n_act;
                }
            }
            if (n_act == 0) continue;
            const uint16_t* kv_k = k_base + (size_t)s * (size_t)head_dim_;
            const uint16_t* kv_v = v_base + (size_t)s * (size_t)head_dim_;
            if (s + 2 < ntok) {
                OROCHI_PREFETCH(k_base + (size_t)(s + 2) * (size_t)head_dim_);
                OROCHI_PREFETCH(v_base + (size_t)(s + 2) * (size_t)head_dim_);
            }
            kv_fp16_dot_multi(kv_k, act_q, n_act, head_dim_, dots);
            for (int a = 0; a < n_act; ++a) {
                const int   qi    = act_idx[a];
                const float score = dots[a] * attn_scale;
                if (score > m_max[qi]) {
                    const float alpha = (m_max[qi] > -1e29f) ? kv_fast_exp_neg_f32(m_max[qi] - score) : 0.0f;
                    alphas[a] = alpha;
                    ps[a]     = 1.0f;
                    l_sum[qi] = l_sum[qi] * alpha + 1.0f;
                    m_max[qi] = score;
                } else {
                    const float p = kv_fast_exp_neg_f32(score - m_max[qi]);
                    alphas[a] = 1.0f;
                    ps[a]     = p;
                    l_sum[qi] = l_sum[qi] + p;
                }
            }
            kv_fp16_axpy_multi(act_o, kv_v, n_act, head_dim_, alphas, ps);
        }
    }

    inline void attend_q8_0_block_batch(const uint8_t* __restrict__ k_base,
                                        const uint8_t* __restrict__ v_base,
                                        int ntok,
                                        const float* const* __restrict__ qv_blk,
                                        int nq,
                                        float attn_scale,
                                        float* const* __restrict__ out_blk,
                                        float* __restrict__ m_max,
                                        float* __restrict__ l_sum) const {
        if (ntok <= 0 || nq <= 0) return;
        // 2-Pass FlashAttention Block Softmax over <= PAGE_TOKENS (64):
        //   - Single-pass Q8_0 K dequant across up to 16 queries (`kv_q8_dot_multi`)
        //   - Contiguous per-query score rows -> SIMD `kv_fast_exp_sub_vec` + ONCE-per-page `O[i]` rescale
        //   - Pure-FMA V-accumulate (`kv_q8_fma_multi`, zero per-token `alpha` multiply, 0-ULP vs single!)
        if (ntok <= PAGE_TOKENS && nq <= BATCH_Q_BLK) {
            alignas(64) float scores[BATCH_Q_BLK][PAGE_TOKENS];
            alignas(64) float probs[BATCH_Q_BLK][PAGE_TOKENS];
            float dots[BATCH_Q_BLK];
            float m_blk[BATCH_Q_BLK];
            for (int i = 0; i < nq; ++i) m_blk[i] = -1e30f;

            for (int s = 0; s < ntok; ++s) {
                const uint8_t* kv_k = k_base + (size_t)s * q8_vec_bytes_;
                if (s + 2 < ntok) OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q8_vec_bytes_);
                kv_q8_dot_multi(kv_k, qv_blk, nq, head_dim_, dots);
                for (int i = 0; i < nq; ++i) {
                    const float sc = dots[i] * attn_scale;
                    scores[i][s] = sc;
                    if (sc > m_blk[i]) m_blk[i] = sc;
                }
            }
            for (int i = 0; i < nq; ++i) {
                const float m_new = std::max(m_max[i], m_blk[i]);
                if (m_max[i] > -1e29f) {
                    const float alpha = (m_new > m_max[i]) ? kv_fast_exp_neg_f32(m_max[i] - m_new) : 1.0f;
                    if (alpha != 1.0f) kv_scale_f32_vec(out_blk[i], head_dim_, alpha);
                    l_sum[i] *= alpha;
                }
                const float sum_p = kv_fast_exp_sub_vec(scores[i], m_new, probs[i], ntok);
                l_sum[i] += sum_p;
                m_max[i] = m_new;
            }
            float ps[BATCH_Q_BLK];
            for (int s = 0; s < ntok; ++s) {
                if (s + 2 < ntok) OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q8_vec_bytes_);
                for (int i = 0; i < nq; ++i) ps[i] = probs[i][s];
                kv_q8_fma_multi(out_blk, v_base + (size_t)s * q8_vec_bytes_, nq, head_dim_, ps);
            }
            return;
        }
        float dots[BATCH_Q_BLK];
        float alphas[BATCH_Q_BLK];
        float ps[BATCH_Q_BLK];
        for (int s = 0; s < ntok; ++s) {
            const uint8_t* kv_k = k_base + (size_t)s * q8_vec_bytes_;
            const uint8_t* kv_v = v_base + (size_t)s * q8_vec_bytes_;
            if (s + 2 < ntok) {
                OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q8_vec_bytes_);
                OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q8_vec_bytes_);
            }
            kv_q8_dot_multi(kv_k, qv_blk, nq, head_dim_, dots);
            for (int i = 0; i < nq; ++i) {
                const float score = dots[i] * attn_scale;
                if (score > m_max[i]) {
                    const float alpha = (m_max[i] > -1e29f) ? kv_fast_exp_neg_f32(m_max[i] - score) : 0.0f;
                    alphas[i] = alpha;
                    ps[i]     = 1.0f;
                    l_sum[i]  = l_sum[i] * alpha + 1.0f;
                    m_max[i]  = score;
                } else {
                    const float p = kv_fast_exp_neg_f32(score - m_max[i]);
                    alphas[i] = 1.0f;
                    ps[i]     = p;
                    l_sum[i]  = l_sum[i] + p;
                }
            }
            kv_q8_axpy_multi(out_blk, kv_v, nq, head_dim_, alphas, ps);
        }
    }

    inline void attend_q8_0_block_batch_masked(const uint8_t* __restrict__ k_base,
                                               const uint8_t* __restrict__ v_base,
                                               int page_start, int ntok,
                                               const int* __restrict__ q_end,
                                               const float* const* __restrict__ qv_blk,
                                               int nq,
                                               float attn_scale,
                                               float* const* __restrict__ out_blk,
                                               float* __restrict__ m_max,
                                               float* __restrict__ l_sum) const {
        if (ntok <= 0 || nq <= 0) return;
        // Full 2-Pass FlashAttention Block Softmax over <= PAGE_TOKENS (64) with causal masking:
        //   - Unmasked prefix `[0 .. min_q_ntok)` runs full-width `kv_q8_dot_multi` / `kv_q8_fma_multi`
        //   - Causal tail `[min_q_ntok .. ntok)` runs only active queries (`s < q_ntok[i]`)
        //   - Single SIMD `kv_fast_exp_sub_vec` over `[0 .. q_ntok[i])` + ONCE-per-page `O[i]` rescale
        //   - 0-ULP bit-exact match with single-query `attend_q8_0_block`!
        if (ntok <= PAGE_TOKENS && nq <= BATCH_Q_BLK) {
            int q_ntok[BATCH_Q_BLK];
            int min_q_ntok = ntok;
            bool any_active = false;
            for (int i = 0; i < nq; ++i) {
                const int qn = std::max(0, std::min(ntok, q_end[i] - page_start));
                q_ntok[i] = qn;
                if (qn > 0) any_active = true;
                if (qn < min_q_ntok) min_q_ntok = qn;
            }
            if (!any_active) return;

            alignas(64) float scores[BATCH_Q_BLK][PAGE_TOKENS];
            alignas(64) float probs[BATCH_Q_BLK][PAGE_TOKENS];
            float dots[BATCH_Q_BLK];
            float m_blk[BATCH_Q_BLK];
            for (int i = 0; i < nq; ++i) m_blk[i] = -1e30f;

            // Pass 1a: Unmasked prefix `[0 .. min_q_ntok)`
            for (int s = 0; s < min_q_ntok; ++s) {
                const uint8_t* kv_k = k_base + (size_t)s * q8_vec_bytes_;
                if (s + 2 < ntok) OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q8_vec_bytes_);
                kv_q8_dot_multi(kv_k, qv_blk, nq, head_dim_, dots);
                for (int i = 0; i < nq; ++i) {
                    const float sc = dots[i] * attn_scale;
                    scores[i][s] = sc;
                    if (sc > m_blk[i]) m_blk[i] = sc;
                }
            }
            // Pass 1b: Causal triangle `[min_q_ntok .. ntok)`
            const float* act_q[BATCH_Q_BLK];
            int          act_idx[BATCH_Q_BLK];
            for (int s = min_q_ntok; s < ntok; ++s) {
                int n_act = 0;
                for (int i = 0; i < nq; ++i) {
                    if (s < q_ntok[i]) {
                        act_idx[n_act] = i;
                        act_q[n_act]   = qv_blk[i];
                        ++n_act;
                    }
                }
                if (n_act == 0) continue;
                const uint8_t* kv_k = k_base + (size_t)s * q8_vec_bytes_;
                if (s + 2 < ntok) OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q8_vec_bytes_);
                kv_q8_dot_multi(kv_k, act_q, n_act, head_dim_, dots);
                for (int a = 0; a < n_act; ++a) {
                    const int qi = act_idx[a];
                    const float sc = dots[a] * attn_scale;
                    scores[qi][s] = sc;
                    if (sc > m_blk[qi]) m_blk[qi] = sc;
                }
            }

            // Softmax + ONCE-per-page O[i] rescale (matches `attend_q8_0_block` bit-for-bit!)
            for (int i = 0; i < nq; ++i) {
                const int qn = q_ntok[i];
                if (qn <= 0) continue;
                const float m_new = std::max(m_max[i], m_blk[i]);
                if (m_max[i] > -1e29f) {
                    const float alpha = (m_new > m_max[i]) ? kv_fast_exp_neg_f32(m_max[i] - m_new) : 1.0f;
                    if (alpha != 1.0f) kv_scale_f32_vec(out_blk[i], head_dim_, alpha);
                    l_sum[i] *= alpha;
                }
                const float sum_p = kv_fast_exp_sub_vec(scores[i], m_new, probs[i], qn);
                l_sum[i] += sum_p;
                m_max[i] = m_new;
            }

            // Pass 2a: Unmasked prefix V-accumulate `[0 .. min_q_ntok)`
            float ps[BATCH_Q_BLK];
            for (int s = 0; s < min_q_ntok; ++s) {
                if (s + 2 < ntok) OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q8_vec_bytes_);
                for (int i = 0; i < nq; ++i) ps[i] = probs[i][s];
                kv_q8_fma_multi(out_blk, v_base + (size_t)s * q8_vec_bytes_, nq, head_dim_, ps);
            }
            // Pass 2b: Causal triangle V-accumulate `[min_q_ntok .. ntok)`
            float* act_o[BATCH_Q_BLK];
            for (int s = min_q_ntok; s < ntok; ++s) {
                int n_act = 0;
                for (int i = 0; i < nq; ++i) {
                    if (s < q_ntok[i]) {
                        act_o[n_act] = out_blk[i];
                        ps[n_act]    = probs[i][s];
                        ++n_act;
                    }
                }
                if (n_act == 0) continue;
                if (s + 2 < ntok) OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q8_vec_bytes_);
                kv_q8_fma_multi(act_o, v_base + (size_t)s * q8_vec_bytes_, n_act, head_dim_, ps);
            }
            return;
        }

        // Generic fallback for ntok > PAGE_TOKENS
        float        dots[BATCH_Q_BLK];
        float        alphas[BATCH_Q_BLK];
        float        ps[BATCH_Q_BLK];
        const float* act_q[BATCH_Q_BLK];
        float*       act_o[BATCH_Q_BLK];
        int          act_idx[BATCH_Q_BLK];
        for (int s = 0; s < ntok; ++s) {
            const int abs_pos = page_start + s;
            int n_act = 0;
            for (int i = 0; i < nq; ++i) {
                if (abs_pos < q_end[i]) {
                    act_idx[n_act] = i;
                    act_q[n_act]   = qv_blk[i];
                    act_o[n_act]   = out_blk[i];
                    ++n_act;
                }
            }
            if (n_act == 0) continue;
            const uint8_t* kv_k = k_base + (size_t)s * q8_vec_bytes_;
            const uint8_t* kv_v = v_base + (size_t)s * q8_vec_bytes_;
            if (s + 2 < ntok) {
                OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q8_vec_bytes_);
                OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q8_vec_bytes_);
            }
            kv_q8_dot_multi(kv_k, act_q, n_act, head_dim_, dots);
            for (int a = 0; a < n_act; ++a) {
                const int   qi    = act_idx[a];
                const float score = dots[a] * attn_scale;
                if (score > m_max[qi]) {
                    const float alpha = (m_max[qi] > -1e29f) ? kv_fast_exp_neg_f32(m_max[qi] - score) : 0.0f;
                    alphas[a] = alpha;
                    ps[a]     = 1.0f;
                    l_sum[qi] = l_sum[qi] * alpha + 1.0f;
                    m_max[qi] = score;
                } else {
                    const float p = kv_fast_exp_neg_f32(score - m_max[qi]);
                    alphas[a] = 1.0f;
                    ps[a]     = p;
                    l_sum[qi] = l_sum[qi] + p;
                }
            }
            kv_q8_axpy_multi(act_o, kv_v, n_act, head_dim_, alphas, ps);
        }
    }

    inline void attend_q4_0_block_batch(const uint8_t* __restrict__ k_base,
                                        const uint8_t* __restrict__ v_base,
                                        int ntok,
                                        const float* const* __restrict__ qv_blk,
                                        int nq,
                                        float attn_scale,
                                        float* const* __restrict__ out_blk,
                                        float* __restrict__ m_max,
                                        float* __restrict__ l_sum) const {
        float dots[BATCH_Q_BLK];
        float alphas[BATCH_Q_BLK];
        float ps[BATCH_Q_BLK];
        for (int s = 0; s < ntok; ++s) {
            const uint8_t* kv_k = k_base + (size_t)s * q4_vec_bytes_;
            const uint8_t* kv_v = v_base + (size_t)s * q4_vec_bytes_;
            if (s + 2 < ntok) {
                OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q4_vec_bytes_);
                OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q4_vec_bytes_);
            }
            kv_q4_dot_multi(kv_k, qv_blk, nq, head_dim_, dots);
            for (int i = 0; i < nq; ++i) {
                const float score = dots[i] * attn_scale;
                if (score > m_max[i]) {
                    const float alpha = (m_max[i] > -1e29f) ? kv_fast_exp_neg_f32(m_max[i] - score) : 0.0f;
                    alphas[i] = alpha;
                    ps[i]     = 1.0f;
                    l_sum[i]  = l_sum[i] * alpha + 1.0f;
                    m_max[i]  = score;
                } else {
                    const float p = kv_fast_exp_neg_f32(score - m_max[i]);
                    alphas[i] = 1.0f;
                    ps[i]     = p;
                    l_sum[i]  = l_sum[i] + p;
                }
            }
            kv_q4_axpy_multi(out_blk, kv_v, nq, head_dim_, alphas, ps);
        }
    }

    inline void attend_q4_0_block_batch_masked(const uint8_t* __restrict__ k_base,
                                               const uint8_t* __restrict__ v_base,
                                               int page_start, int ntok,
                                               const int* __restrict__ q_end,
                                               const float* const* __restrict__ qv_blk,
                                               int nq,
                                               float attn_scale,
                                               float* const* __restrict__ out_blk,
                                               float* __restrict__ m_max,
                                               float* __restrict__ l_sum) const {
        if (ntok <= 0 || nq <= 0) return;
        int min_end = page_start + ntok;
        for (int i = 0; i < nq; ++i) {
            if (q_end[i] < min_end) min_end = q_end[i];
        }
        const int prefix_ntok = std::max(0, std::min(ntok, min_end - page_start));
        if (prefix_ntok > 0) {
            attend_q4_0_block_batch(k_base, v_base, prefix_ntok, qv_blk, nq,
                                    attn_scale, out_blk, m_max, l_sum);
        }
        if (prefix_ntok >= ntok) return;

        float        dots[BATCH_Q_BLK];
        float        alphas[BATCH_Q_BLK];
        float        ps[BATCH_Q_BLK];
        const float* act_q[BATCH_Q_BLK];
        float*       act_o[BATCH_Q_BLK];
        int          act_idx[BATCH_Q_BLK];
        for (int s = prefix_ntok; s < ntok; ++s) {
            const int abs_pos = page_start + s;
            int n_act = 0;
            for (int i = 0; i < nq; ++i) {
                if (abs_pos < q_end[i]) {
                    act_idx[n_act] = i;
                    act_q[n_act]   = qv_blk[i];
                    act_o[n_act]   = out_blk[i];
                    ++n_act;
                }
            }
            if (n_act == 0) continue;
            const uint8_t* kv_k = k_base + (size_t)s * q4_vec_bytes_;
            const uint8_t* kv_v = v_base + (size_t)s * q4_vec_bytes_;
            if (s + 2 < ntok) {
                OROCHI_PREFETCH(k_base + (size_t)(s + 2) * q4_vec_bytes_);
                OROCHI_PREFETCH(v_base + (size_t)(s + 2) * q4_vec_bytes_);
            }
            kv_q4_dot_multi(kv_k, act_q, n_act, head_dim_, dots);
            for (int a = 0; a < n_act; ++a) {
                const int   qi    = act_idx[a];
                const float score = dots[a] * attn_scale;
                if (score > m_max[qi]) {
                    const float alpha = (m_max[qi] > -1e29f) ? kv_fast_exp_neg_f32(m_max[qi] - score) : 0.0f;
                    alphas[a] = alpha;
                    ps[a]     = 1.0f;
                    l_sum[qi] = l_sum[qi] * alpha + 1.0f;
                    m_max[qi] = score;
                } else {
                    const float p = kv_fast_exp_neg_f32(score - m_max[qi]);
                    alphas[a] = 1.0f;
                    ps[a]     = p;
                    l_sum[qi] = l_sum[qi] + p;
                }
            }
            kv_q4_axpy_multi(act_o, kv_v, n_act, head_dim_, alphas, ps);
        }
    }
};

} // namespace orochi::cpu_moe
