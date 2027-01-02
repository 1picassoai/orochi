#pragma once
// cpu_slot_pool.hpp — Multi-User Lazy Slot Pool & Continuous-Batching Scheduler for OROCHI-CPU
//
// Layered architecture (ZERO Vulkan / ZERO Metal / ZERO HTTP socket dependencies):
//   1. CpuSlotState:
//      - Isolated per-user KV cache (`kv_layers`), DeltaNet recurrent state (`dn_ssm_state`,
//        `dn_conv_state`, `auto_base_snap`, `dn_replay_log`), prefix-reuse metadata (`synced_tokens`,
//        `synced_prefix_text`, `last_logits`), and LRU activity timestamp.
//      - 100% LAZY ALLOCATION: Slot 0 adopts `CpuMoeEngine`'s initial state (0 MB extra RAM for
//        a solo user!). Slots 1..(max_slots-1) allocate ZERO bytes until concurrent traffic arrives!
//   2. CpuSlotPool:
//      - O(1) pointer/vector `attach_slot` / `detach_slot` + RAII `ScopedSlotAttach`.
//      - `forward_multi_slot_step`: batches 1 decode token from N active slots into ONE shared
//        DDR5 weight pass (`CpuMoeEngine::forward_multi_slot_decode`) — 0-ULP bit-exact vs solo!
//      - LRU + longest-prefix-match slot affinity for multi-turn KV/DeltaNet reuse.
//   3. CpuContinuousBatchScheduler:
//      - Solo user (`active_slots == 1`): runs full Dynamic-K Draft/N-gram Speculative Decoding
//        with ZERO overhead (preserving peak single-user tok/s).
//      - Concurrent users (`active_slots >= 2`): true continuous batching with interleaved
//        shortest-remaining-prefill-first chunked prefill (`PF_CHUNK = 16..32`) and batched
//        multi-slot decode (`N = 2..16`).
//      - Non-blocking per-request `CpuRequestChannel` so slow/mobile clients NEVER stall the
//        scheduler or other users; instant per-request / per-slot cancellation!

#include "cpu_moe_engine.hpp"
#include "cpu_moe_speculative.hpp"
#include "cpu_session_actor.hpp"
#include "cpu_spec_drafter.hpp"
#include "cpu_vocab_shortlist.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

static constexpr int CPU_MAX_SLOTS_HARD = 16;

// ============================================================================
// Shared Generation Result (returned by both solo session and batch scheduler)
// ============================================================================
struct GenerationResult {
    int prompt_tokens = 0;
    int cached_prompt_tokens = 0;
    int generated_tokens = 0;
    double ttft_ms = 0.0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    bool hit_eos = false;
    bool stopped_by_seq = false;
    bool cancelled = false;
    int slot_id = 0;
    SpeculativeStats spec_stats;
    std::string text;
};

// ============================================================================
// Isolated Per-Slot KV + DeltaNet State (Lazy Allocated)
// ============================================================================
struct CpuSlotState {
    int slot_id = 0;

    // Isolated KV & DeltaNet recurrent state
    std::vector<TieredKvLayerCache>          kv_layers;
    std::vector<float>                       dn_ssm_state;
    std::vector<float>                       dn_conv_state;
    RecurrentSnapshot                        auto_base_snap;
    std::vector<CpuMoeEngine::DnReplayStep>  dn_replay_log;
    size_t                                   dn_replay_len = 0;
    bool                                     dn_save_pending = false;

    // Prefix reuse + Virtual Actor session state
    std::string                              session_id;
    uint64_t                                 created_seq = 0; // FIFO discovery order
    std::vector<int32_t>                     synced_tokens;
    std::string                              synced_prefix_text;
    std::vector<float>                       last_logits;
    std::vector<int32_t>                     discovered_tokens; // Persistent token bank (FIFO ring)
    std::unique_ptr<ISpecSlotState>          spec_state;        // Opaque per-slot drafter state (O(1) passivated!)

    int      cur_pos = 0;
    bool     allocated = false;
    bool     attached = false;
    bool     in_use = false;
    uint64_t last_active_ms = 0;

    void reset_state_keep_alloc() {
        cur_pos = 0;
        for (auto& kvc : kv_layers) kvc.reset();
        if (!dn_ssm_state.empty())  std::fill(dn_ssm_state.begin(), dn_ssm_state.end(), 0.0f);
        if (!dn_conv_state.empty()) std::fill(dn_conv_state.begin(), dn_conv_state.end(), 0.0f);
        if (!auto_base_snap.ssm_state.empty())  std::fill(auto_base_snap.ssm_state.begin(), auto_base_snap.ssm_state.end(), 0.0f);
        if (!auto_base_snap.conv_state.empty()) std::fill(auto_base_snap.conv_state.begin(), auto_base_snap.conv_state.end(), 0.0f);
        auto_base_snap.turn_ckpts.clear();
        auto_base_snap.pos = 0;
        dn_replay_len = 0;
        dn_save_pending = false;
        session_id.clear();
        created_seq = 0;
        synced_tokens.clear();
        synced_prefix_text.clear();
        last_logits.clear();
        discovered_tokens.clear();
        if (spec_state) spec_state->reset();
    }

    void free_memory() {
        cur_pos = 0;
        std::vector<TieredKvLayerCache>().swap(kv_layers);
        std::vector<float>().swap(dn_ssm_state);
        std::vector<float>().swap(dn_conv_state);
        std::vector<float>().swap(auto_base_snap.ssm_state);
        std::vector<float>().swap(auto_base_snap.conv_state);
        std::vector<TurnBoundaryCheckpoint>().swap(auto_base_snap.turn_ckpts);
        auto_base_snap.pos = -1;
        std::vector<CpuMoeEngine::DnReplayStep>().swap(dn_replay_log);
        dn_replay_len = 0;
        dn_save_pending = false;
        std::string().swap(session_id);
        created_seq = 0;
        std::vector<int32_t>().swap(synced_tokens);
        std::string().swap(synced_prefix_text);
        std::vector<float>().swap(last_logits);
        std::vector<int32_t>().swap(discovered_tokens);
        spec_state.reset();
        allocated = false;
        attached = false;
        in_use = false;
        last_active_ms = 0;
    }

    CpuMoeEngine::SlotStepView make_step_view(int32_t token_id, int pos) {
        CpuMoeEngine::SlotStepView v;
        v.kv_layers       = &kv_layers;
        v.dn_ssm_state    = &dn_ssm_state;
        v.dn_conv_state   = &dn_conv_state;
        v.auto_base_snap  = &auto_base_snap;
        v.dn_replay_log   = &dn_replay_log;
        v.dn_replay_len   = &dn_replay_len;
        v.dn_save_pending = &dn_save_pending;
        v.cur_pos         = &cur_pos;
        v.token_id        = token_id;
        v.pos             = pos;
        v.token_ids       = nullptr;
        v.n_tokens        = 1;
        return v;
    }

    CpuMoeEngine::SlotStepView make_step_view(const int32_t* token_ids, int n_tokens, int pos) {
        CpuMoeEngine::SlotStepView v = make_step_view(
            (token_ids && n_tokens > 0) ? token_ids[0] : 0, pos);
        v.token_ids = token_ids;
        v.n_tokens  = n_tokens;
        return v;
    }
};

// RAII O(1) attach/detach guard between CpuMoeEngine and a CpuSlotState
struct ScopedSlotAttach {
    CpuMoeEngine& engine;
    CpuSlotState& slot;
    bool did_attach = false;

    ScopedSlotAttach(CpuMoeEngine& eng, CpuSlotState& s) : engine(eng), slot(s) {
        if (!slot.attached) {
            engine.swap_slot_storage(
                slot.kv_layers, slot.dn_ssm_state, slot.dn_conv_state,
                slot.auto_base_snap, slot.dn_replay_log, slot.dn_replay_len,
                slot.dn_save_pending, slot.cur_pos);
            slot.attached = true;
            did_attach = true;
        }
    }

    ~ScopedSlotAttach() {
        if (did_attach && slot.attached) {
            engine.swap_slot_storage(
                slot.kv_layers, slot.dn_ssm_state, slot.dn_conv_state,
                slot.auto_base_snap, slot.dn_replay_log, slot.dn_replay_len,
                slot.dn_save_pending, slot.cur_pos);
            slot.attached = false;
        }
    }

    ScopedSlotAttach(const ScopedSlotAttach&) = delete;
    ScopedSlotAttach& operator=(const ScopedSlotAttach&) = delete;
};

static inline uint64_t cpu_now_ms() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ============================================================================
// CpuSlotPool — Lazy-Allocating Slot Manager + Batched Multi-Slot Step
// ============================================================================
class CpuSlotPool {
public:
    CpuSlotPool() = default;

    ~CpuSlotPool() {
        restore_slot0_to_engine();
    }

    CpuSlotPool(const CpuSlotPool&) = delete;
    CpuSlotPool& operator=(const CpuSlotPool&) = delete;

    // Initialize pool for `engine` with `max_slots` (1..16).
    // Slot 0 adopts `engine`'s existing allocated state (0 MB extra RAM for 1 solo user!).
    // Slots 1..(max_slots-1) remain unallocated (0 bytes) until concurrent users arrive!
    void init(CpuMoeEngine& engine, int max_slots = 4) {
        restore_slot0_to_engine();
        engine_ = &engine;
        max_slots_ = std::clamp(max_slots, 1, CPU_MAX_SLOTS_HARD);
        slots_.clear();
        slots_.resize((size_t)max_slots_);
        for (int i = 0; i < max_slots_; ++i) {
            slots_[(size_t)i].slot_id = i;
            slots_[(size_t)i].allocated = false;
            slots_[(size_t)i].attached = false;
            slots_[(size_t)i].in_use = false;
            slots_[(size_t)i].last_active_ms = 0;
        }
        if (engine.is_loaded()) {
            // Adopt engine's already-allocated KV/DeltaNet state into Slot 0 (zero extra allocation!)
            bool engine_has_state = !engine.kv_layers.empty() || !engine.dn_ssm_state.empty();
            if (engine_has_state) {
                engine.swap_slot_storage(
                    slots_[0].kv_layers, slots_[0].dn_ssm_state, slots_[0].dn_conv_state,
                    slots_[0].auto_base_snap, slots_[0].dn_replay_log, slots_[0].dn_replay_len,
                    slots_[0].dn_save_pending, slots_[0].cur_pos);
                slots_[0].allocated = true;
                slots_[0].reset_state_keep_alloc();
            } else {
                ensure_allocated(slots_[0]);
            }
        }
    }

    void clear() {
        restore_slot0_to_engine();
        supervisor_.clear_warm();
        for (auto& s : slots_) s.free_memory();
        slots_.clear();
        engine_ = nullptr;
    }

    int max_slots() const { return max_slots_; }

    int allocated_slots() const {
        int c = 0;
        for (const auto& s : slots_) if (s.allocated) ++c;
        return c;
    }

    int active_slots() const {
        int c = 0;
        for (const auto& s : slots_) if (s.in_use) ++c;
        return c;
    }

    CpuSlotState& slot(int idx) { return slots_[(size_t)idx]; }
    const CpuSlotState& slot(int idx) const { return slots_[(size_t)idx]; }

    // Lazily allocate slot storage on first use
    void ensure_allocated(CpuSlotState& s) {
        if (s.allocated || !engine_ || !engine_->is_loaded()) return;
        engine_->init_slot_storage(
            s.kv_layers, s.dn_ssm_state, s.dn_conv_state,
            s.auto_base_snap, s.dn_replay_len, s.dn_save_pending, s.cur_pos);
        s.dn_replay_log.clear();
        s.synced_tokens.clear();
        s.synced_prefix_text.clear();
        s.last_logits.clear();
        s.allocated = true;
    }

    // Clean O(1) attach / detach with the bound CpuMoeEngine
    void attach_slot(CpuSlotState& s) {
        if (!engine_ || s.attached) return;
        ensure_allocated(s);
        engine_->swap_slot_storage(
            s.kv_layers, s.dn_ssm_state, s.dn_conv_state,
            s.auto_base_snap, s.dn_replay_log, s.dn_replay_len,
            s.dn_save_pending, s.cur_pos);
        s.attached = true;
    }

    void detach_slot(CpuSlotState& s) {
        if (!engine_ || !s.attached) return;
        engine_->swap_slot_storage(
            s.kv_layers, s.dn_ssm_state, s.dn_conv_state,
            s.auto_base_snap, s.dn_replay_log, s.dn_replay_len,
            s.dn_save_pending, s.cur_pos);
        s.attached = false;
    }

    // Acquire an idle slot with Virtual Actor (session_id + FIFO/LRU passivation) and prefix affinity.
    // Preserves 0 MB extra RAM for solo users by reusing an already-allocated idle slot before
    // lazily allocating a fresh slot (only allocates slot s > 0 when all allocated slots are busy!).
    int acquire_slot(const std::string& formatted_prompt,
                     const std::vector<int32_t>* raw_toks = nullptr,
                     const std::string& session_id = "") {
        // 0. Virtual Actor path when explicit `session_id` is bound
        if (!session_id.empty()) {
            // 0a. Exact HOT actor hit (or busy check so same session never races itself)
            for (int i = 0; i < (int)slots_.size(); ++i) {
                auto& s = slots_[(size_t)i];
                if (s.allocated && s.session_id == session_id) {
                    if (s.in_use) return -1; // Wait cleanly for same session's in-flight turn
                    s.in_use = true;
                    s.last_active_ms = cpu_now_ms();
                    return i;
                }
            }

            // 0b. Check if session is parked in WARM passivated pool -> O(1) reactivate!
            const bool is_warm = supervisor_.has_warm_actor(session_id);
            int target_idx = -1;
            // Prefer an unallocated slot if available (keeps other HOT actors warm until slots fill)
            for (int i = 0; i < (int)slots_.size(); ++i) {
                if (!slots_[(size_t)i].in_use && !slots_[(size_t)i].allocated) {
                    target_idx = i;
                    break;
                }
            }
            // Otherwise prefer an idle allocated slot that has NO bound session_id yet
            if (target_idx < 0) {
                for (int i = 0; i < (int)slots_.size(); ++i) {
                    if (!slots_[(size_t)i].in_use && slots_[(size_t)i].allocated && slots_[(size_t)i].session_id.empty()) {
                        target_idx = i;
                        break;
                    }
                }
            }
            // Otherwise shuffle out an idle HOT actor using configured policy (default FIFO: oldest discovered first!)
            if (target_idx < 0) {
                target_idx = supervisor_.select_evict_slot(slots_);
                if (target_idx < 0) return -1; // All HOT slots currently active
                supervisor_.passivate_slot(slots_[(size_t)target_idx]);
            }

            auto& s = slots_[(size_t)target_idx];
            if (is_warm && supervisor_.try_reactivate_into_slot(session_id, s)) {
                s.in_use = true;
                s.last_active_ms = cpu_now_ms();
                return target_idx;
            }
            ensure_allocated(s);
            if (s.session_id != session_id) {
                s.reset_state_keep_alloc();
            }
            s.session_id     = session_id;
            s.created_seq    = supervisor_.next_discovery_seq();
            s.in_use         = true;
            s.last_active_ms = cpu_now_ms();
            return target_idx;
        }

        int best_prefix_idx = -1;
        size_t best_prefix_score = 0;
        int evict_alloc_idx = -1;
        uint64_t evict_key = UINT64_MAX;
        int first_unalloc_idx = -1;

        for (int i = 0; i < (int)slots_.size(); ++i) {
            const auto& s = slots_[(size_t)i];
            if (s.in_use) continue;

            if (!s.allocated) {
                if (first_unalloc_idx < 0) first_unalloc_idx = i;
                continue;
            }

            // 1. Check exact string prefix match or token LCP against idle allocated slot
            size_t score = 0;
            if (!formatted_prompt.empty() && !s.synced_prefix_text.empty()) {
                const size_t lim = std::min(formatted_prompt.size(), s.synced_prefix_text.size());
                size_t k = 0;
                while (k < lim && formatted_prompt[k] == s.synced_prefix_text[k]) ++k;
                if (k >= 16) score = k;
            } else if (raw_toks && !raw_toks->empty() && !s.synced_tokens.empty()) {
                const size_t lim = std::min(raw_toks->size(), s.synced_tokens.size());
                size_t k = 0;
                while (k < lim && (*raw_toks)[k] == s.synced_tokens[k]) ++k;
                if (k >= 4) score = k;
            }
            if (score > best_prefix_score) {
                best_prefix_score = score;
                best_prefix_idx = i;
            }
            const uint64_t k_ev = supervisor_.eviction_score(s);
            if (k_ev < evict_key) {
                evict_key = k_ev;
                evict_alloc_idx = i;
            }
        }

        int chosen = -1;
        if (best_prefix_idx >= 0) {
            chosen = best_prefix_idx;
        } else if (evict_alloc_idx >= 0) {
            chosen = evict_alloc_idx;
        } else if (first_unalloc_idx >= 0) {
            chosen = first_unalloc_idx;
        } else {
            return -1; // All slots busy
        }

        auto& s = slots_[(size_t)chosen];
        if (!s.session_id.empty()) {
            supervisor_.passivate_slot(s);
        }
        ensure_allocated(s);
        if (best_prefix_idx < 0) {
            s.reset_state_keep_alloc();
        }
        if (s.created_seq == 0) s.created_seq = supervisor_.next_discovery_seq();
        s.in_use = true;
        s.last_active_ms = cpu_now_ms();
        return chosen;
    }

    CpuSessionActorSupervisor& supervisor() { return supervisor_; }
    const CpuSessionActorSupervisor& supervisor() const { return supervisor_; }
    SessionActorMetrics actor_metrics() const { return supervisor_.metrics(slots_); }
    std::string sessions_json() const { return supervisor_.build_sessions_json(slots_); }

    void release_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= (int)slots_.size()) return;
        auto& s = slots_[(size_t)slot_id];
        if (s.attached) detach_slot(s);
        s.in_use = false;
        s.last_active_ms = cpu_now_ms();
    }

    // Reset all idle slots (or all slots if force_all=true). Frees lazily-allocated slots > 0 back to OS!
    void reset_slots(bool include_in_use = false) {
        if (include_in_use) supervisor_.clear_warm();
        for (int i = 0; i < (int)slots_.size(); ++i) {
            auto& s = slots_[(size_t)i];
            if (!include_in_use && s.in_use) continue;
            if (s.attached) detach_slot(s);
            if (i == 0) {
                s.reset_state_keep_alloc();
                s.in_use = false;
            } else {
                s.free_memory();
            }
        }
    }

    // True Batched Multi-Slot Decode Step: executes 1 next token for each of `N` slots in ONE
    // shared weight pass across DDR5! Each slot must be allocated and NOT currently attached.
    bool forward_multi_slot_step(CpuSlotState* const* active,
                                 const int32_t* token_ids,
                                 const int* pos_arr,
                                 int N,
                                 float* flat_logits_out) {
        if (!engine_ || !engine_->is_loaded() || N <= 0 || !active || !token_ids || !pos_arr) return false;
        CpuMoeEngine::SlotStepView views_stk[CPU_MAX_SLOTS_HARD];
        std::vector<CpuMoeEngine::SlotStepView> views_dyn;
        CpuMoeEngine::SlotStepView* views = views_stk;
        if (N > CPU_MAX_SLOTS_HARD) {
            views_dyn.resize((size_t)N);
            views = views_dyn.data();
        }
        for (int i = 0; i < N; ++i) {
            if (!active[i] || !active[i]->allocated || active[i]->attached) return false;
            views[i] = active[i]->make_step_view(token_ids[i], pos_arr[i]);
        }
        return engine_->forward_multi_slot_decode(views, N, flat_logits_out);
    }

    // Generalized Multi-Slot Batched Verify/Decode: executes M_b >= 1 consecutive tokens for each
    // of B active slots in ONE shared weight pass (`N = sum(M_b)` flat tokens).
    // Optional `flat_hidden_out` ([N, H]) writes final post-norm hidden states before `lm_head`.
    bool forward_multi_slot_verify(CpuSlotState* const* active,
                                   const int32_t* const* token_ids_arr,
                                   const int* n_tokens_arr,
                                   const int* pos_arr,
                                   int B,
                                   float* flat_logits_out,
                                   float* flat_hidden_out = nullptr) {
        if (!engine_ || !engine_->is_loaded() || B <= 0 || !active ||
            !token_ids_arr || !n_tokens_arr || !pos_arr) return false;
        CpuMoeEngine::SlotStepView views_stk[CPU_MAX_SLOTS_HARD];
        std::vector<CpuMoeEngine::SlotStepView> views_dyn;
        CpuMoeEngine::SlotStepView* views = views_stk;
        if (B > CPU_MAX_SLOTS_HARD) {
            views_dyn.resize((size_t)B);
            views = views_dyn.data();
        }
        for (int i = 0; i < B; ++i) {
            if (!active[i] || !active[i]->allocated || active[i]->attached) return false;
            if (!token_ids_arr[i] || n_tokens_arr[i] <= 0) return false;
            views[i] = active[i]->make_step_view(token_ids_arr[i], n_tokens_arr[i], pos_arr[i]);
        }
        return engine_->forward_multi_slot_decode(views, B, flat_logits_out, flat_hidden_out);
    }

    // Exact lossless per-slot KV + DeltaNet rollback to position `new_pos`.
    void rollback_slot(CpuSlotState& slot, int new_pos) {
        if (!engine_ || !engine_->is_loaded() || !slot.allocated) return;
        if (new_pos >= slot.cur_pos) {
            slot.cur_pos = new_pos;
            return;
        }
        ScopedSlotAttach guard(*engine_, slot);
        engine_->rollback_to(new_pos);
    }

    // Aggregate KV tier stats across all allocated slots
    KvTierStats kv_stats() const {
        KvTierStats agg;
        for (const auto& s : slots_) {
            if (!s.allocated) continue;
            const auto& kvl = (s.attached && engine_) ? engine_->kv_layers : s.kv_layers;
            bool picked_seq = false;
            uint64_t slot_total = 0, slot_hot = 0, slot_cold = 0, slot_prom = 0;
            for (const auto& kvc : kvl) {
                KvTierStats st = kvc.stats();
                agg.actual_bytes     += st.actual_bytes;
                agg.fp16_equiv_bytes += st.fp16_equiv_bytes;
                agg.promoted_hits    += st.promoted_hits;
                agg.promoted_misses  += st.promoted_misses;
                if (!picked_seq && !kvc.is_sliding()) {
                    slot_total = st.total_tokens;
                    slot_hot   = st.hot_tokens;
                    slot_cold  = st.cold_tokens;
                    slot_prom  = st.promoted_tokens;
                    picked_seq = true;
                }
            }
            if (!picked_seq && !kvl.empty()) {
                KvTierStats st = kvl[0].stats();
                slot_total = st.total_tokens;
                slot_hot   = st.hot_tokens;
                slot_cold  = st.cold_tokens;
                slot_prom  = st.promoted_tokens;
            }
            agg.total_tokens    += slot_total;
            agg.hot_tokens      += slot_hot;
            agg.cold_tokens     += slot_cold;
            agg.promoted_tokens += slot_prom;
            if (s.spec_state) {
                KvTierStats sst = s.spec_state->kv_stats();
                agg.actual_bytes     += sst.actual_bytes;
                agg.fp16_equiv_bytes += sst.fp16_equiv_bytes;
            }
        }
        agg.compression_ratio = (agg.actual_bytes > 0 && agg.fp16_equiv_bytes > 0)
                              ? ((double)agg.fp16_equiv_bytes / (double)agg.actual_bytes) : 1.0;
        return agg;
    }

private:
    void restore_slot0_to_engine() {
        if (!engine_ || slots_.empty()) return;
        for (auto& s : slots_) {
            if (s.attached) detach_slot(s);
        }
        if (engine_->is_loaded() && slots_[0].allocated &&
            engine_->kv_layers.empty() && engine_->dn_ssm_state.empty()) {
            engine_->swap_slot_storage(
                slots_[0].kv_layers, slots_[0].dn_ssm_state, slots_[0].dn_conv_state,
                slots_[0].auto_base_snap, slots_[0].dn_replay_log, slots_[0].dn_replay_len,
                slots_[0].dn_save_pending, slots_[0].cur_pos);
            slots_[0].allocated = false;
        }
    }

    CpuMoeEngine*             engine_ = nullptr;
    int                       max_slots_ = 4;
    std::vector<CpuSlotState> slots_;
    CpuSessionActorSupervisor supervisor_;
};

// ============================================================================
// Non-Blocking Per-Request Streaming Channel (Scheduler -> HTTP / Caller Thread)
// ============================================================================
struct CpuRequestEvent {
    enum class Kind : uint8_t { Prefill = 0, Token = 1, Done = 2 };
    Kind             kind = Kind::Token;
    int              pf_done = 0;
    int              pf_total = 0;
    int              pf_cached = 0;
    int32_t          token_id = 0;
    std::string      piece;
    GenerationResult result;
};

struct CpuRequestChannel {
    std::mutex                        mu;
    std::condition_variable           cv;
    std::deque<CpuRequestEvent>       events;
    std::atomic<bool>                 cancel_flag{false};
    bool                              done = false;
    std::string                       request_id;
    std::atomic<int>                  assigned_slot{-1};

    void push_prefill(int d, int tot, int cached = 0) {
        {
            std::lock_guard<std::mutex> lk(mu);
            CpuRequestEvent ev;
            ev.kind = CpuRequestEvent::Kind::Prefill;
            ev.pf_done = d;
            ev.pf_total = tot;
            ev.pf_cached = cached;
            events.push_back(std::move(ev));
        }
        cv.notify_one();
    }

    void push_token(std::string piece, int32_t tid) {
        {
            std::lock_guard<std::mutex> lk(mu);
            CpuRequestEvent ev;
            ev.kind = CpuRequestEvent::Kind::Token;
            ev.piece = std::move(piece);
            ev.token_id = tid;
            events.push_back(std::move(ev));
        }
        cv.notify_one();
    }

    void push_done(GenerationResult res) {
        {
            std::lock_guard<std::mutex> lk(mu);
            CpuRequestEvent ev;
            ev.kind = CpuRequestEvent::Kind::Done;
            ev.result = std::move(res);
            events.push_back(std::move(ev));
            done = true;
        }
        cv.notify_one();
    }
};

struct CpuBatchRequest {
    std::string                        request_id;
    std::string                        session_id;
    std::string                        formatted_prompt;
    int                                max_tokens = 256;
    float                              temp = 0.0f;
    float                              top_p = 0.95f;
    int                                top_k = 20;
    uint32_t                           rng_seed = 42;
    std::vector<std::string>           stop_seqs;
    bool                               record_token_ids = false;
    bool                               exact_attention = false;  // Disable Cruise Control for this request (e.g. compiler verification pass)
    int                                max_think_tokens = 0;     // >0: force-close </think> after N generated tokens (universal)
    std::shared_ptr<CpuRequestChannel> channel;
};

// ============================================================================
// Continuous-Batching Scheduler for OROCHI-CPU
//   - active_slots == 1 -> Full Dynamic-K Draft/N-gram Speculative Decoding!
//   - active_slots >= 2 -> Interleaved Chunked Prefill (PF_CHUNK=16..32) +
//                          True Batched Multi-Slot Decode (shared DDR5 weights!)
// ============================================================================
class CpuContinuousBatchScheduler {
public:
    struct LiveTelemetry {
        std::atomic<int>      slots_max{4};
        std::atomic<int>      slots_active{0};
        std::atomic<int>      slots_allocated{1};
        std::atomic<int>      slots_queued{0};
        std::atomic<double>   aggregate_tps{0.0};
        std::atomic<double>   last_tps{0.0};
        std::atomic<double>   last_ttft_ms{0.0};
        std::atomic<double>   last_spec_avg{1.0};
        std::atomic<uint64_t> last_kv_hot_tokens{0};
        std::atomic<uint64_t> last_kv_cold_tokens{0};
        std::atomic<double>   last_kv_mb{0.0};
        std::atomic<double>   last_kv_comp_ratio{1.0};
        std::atomic<int>      actors_hot{0};
        std::atomic<int>      actors_warm{0};
        std::atomic<uint64_t> actor_passivations{0};
        std::atomic<uint64_t> actor_reactivations{0};
        std::atomic<uint64_t> actor_evictions{0};
        std::atomic<uint64_t> discovered_tokens_held{0};
        std::atomic<int>      eviction_policy{0}; // 0=fifo, 1=lru
        std::atomic<bool>     generating{false};
    };

    LiveTelemetry telemetry;

    CpuContinuousBatchScheduler() = default;
    ~CpuContinuousBatchScheduler() { stop(); }

    CpuContinuousBatchScheduler(const CpuContinuousBatchScheduler&) = delete;
    CpuContinuousBatchScheduler& operator=(const CpuContinuousBatchScheduler&) = delete;

    // Bind trunk engine + injected ISpecDrafter strategy and start scheduler worker thread.
    void start(CpuMoeEngine* target_eng,
               ISpecDrafter* drafter,
               const bool* spec_enabled_ptr,
               const int* draft_k_ptr,
               int max_slots,
               ActiveVocabShortlist* shortlist = nullptr) {
        stop();
        target_       = target_eng;
        drafter_      = drafter;
        shortlist_    = shortlist;
        spec_enabled_ = spec_enabled_ptr;
        draft_k_      = draft_k_ptr;
        max_slots_    = std::clamp(max_slots, 1, CPU_MAX_SLOTS_HARD);

        const SessionEvictionPolicy ev_pol = (rt_cfg_.eviction_policy == 1)
                                           ? SessionEvictionPolicy::LRU
                                           : SessionEvictionPolicy::FIFO;
        pool_.supervisor().configure(ev_pol, rt_cfg_.max_warm_actors);

        if (target_ && target_->is_loaded()) {
            pool_.init(*target_, max_slots_);
        }
        telemetry.slots_max.store(max_slots_, std::memory_order_relaxed);
        telemetry.slots_active.store(0, std::memory_order_relaxed);
        telemetry.slots_allocated.store(pool_.allocated_slots(), std::memory_order_relaxed);
        telemetry.slots_queued.store(0, std::memory_order_relaxed);
        telemetry.eviction_policy.store((int)ev_pol, std::memory_order_relaxed);
        telemetry.generating.store(false, std::memory_order_relaxed);
        publish_kv_stats();

        {
            std::lock_guard<std::mutex> lk(mu_);
            running_ = true;
            paused_ = false;
            worker_paused_ = false;
        }
        worker_ = std::thread([this]() { worker_loop(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_ && !worker_.joinable()) {
                pool_.clear();
                return;
            }
            running_ = false;
            paused_ = false;
            for (auto& q : queue_) {
                if (q.channel) q.channel->cancel_flag.store(true, std::memory_order_release);
            }
            for (auto& ch : active_channels_) {
                if (ch) ch->cancel_flag.store(true, std::memory_order_release);
            }
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();

        std::deque<CpuBatchRequest> leftovers;
        {
            std::lock_guard<std::mutex> lk(mu_);
            leftovers.swap(queue_);
            active_channels_.clear();
        }
        for (auto& req : leftovers) {
            if (req.channel) {
                GenerationResult r;
                r.cancelled = true;
                req.channel->push_done(std::move(r));
            }
        }
        pool_.clear();
    }

    // Pause worker and drain active slots (used for safe hot model swap or full brain reset)
    void pause_and_drain(bool cancel_active) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!running_) return;
        if (cancel_active) {
            for (auto& q : queue_) {
                if (q.channel) q.channel->cancel_flag.store(true, std::memory_order_release);
            }
            for (auto& ch : active_channels_) {
                if (ch) ch->cancel_flag.store(true, std::memory_order_release);
            }
        }
        paused_ = true;
        cv_.notify_all();
        pause_cv_.wait(lk, [&]() { return worker_paused_ || !running_; });
    }

    // Replace injected ISpecDrafter safely while scheduler is paused (used by /api/switch)
    void set_drafter_paused(ISpecDrafter* drafter) {
        drafter_ = drafter;
    }

    // Re-initialize slot pool after model reload (must be called while paused!)
    void reinit_pool_paused(int new_max_slots = 0) {
        if (new_max_slots > 0) max_slots_ = std::clamp(new_max_slots, 1, CPU_MAX_SLOTS_HARD);
        if (drafter_) drafter_->reset();
        if (target_ && target_->is_loaded()) {
            pool_.init(*target_, max_slots_);
        } else {
            pool_.clear();
        }
        telemetry.slots_max.store(max_slots_, std::memory_order_relaxed);
        telemetry.slots_allocated.store(pool_.allocated_slots(), std::memory_order_relaxed);
        telemetry.last_spec_avg.store(1.0, std::memory_order_relaxed);
        publish_kv_stats();
    }

    // Reset idle slots immediately without blocking behind other active users!
    void reset_idle_slots() {
        if (telemetry.slots_active.load(std::memory_order_acquire) == 0) {
            pause_and_drain(/*cancel_active=*/false);
            pool_.reset_slots(/*include_in_use=*/false);
            if (drafter_) drafter_->reset();
            telemetry.slots_allocated.store(pool_.allocated_slots(), std::memory_order_relaxed);
            telemetry.last_spec_avg.store(1.0, std::memory_order_relaxed);
            publish_kv_stats();
            resume();
        } else {
            reset_idle_requested_.store(true, std::memory_order_release);
            cv_.notify_all();
        }
    }

    void resume() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            paused_ = false;
        }
        cv_.notify_all();
    }

    // Targeted cancellation by request_id or slot_id (cancels ONLY that user's slot!).
    // If both request_id is empty AND slot_id < 0, cancels all active requests (legacy /api/stop).
    int cancel_request(const std::string& request_id = "", int slot_id = -1) {
        int cancelled = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const bool match_all = (request_id.empty() && slot_id < 0);
            for (auto& q : queue_) {
                if (!q.channel) continue;
                bool hit = match_all ||
                           (!request_id.empty() && q.channel->request_id == request_id);
                if (hit) {
                    q.channel->cancel_flag.store(true, std::memory_order_release);
                    ++cancelled;
                }
            }
            for (auto& ch : active_channels_) {
                if (!ch) continue;
                bool hit = match_all ||
                           (!request_id.empty() && ch->request_id == request_id) ||
                           (slot_id >= 0 && ch->assigned_slot.load(std::memory_order_acquire) == slot_id);
                if (hit) {
                    ch->cancel_flag.store(true, std::memory_order_release);
                    ++cancelled;
                }
            }
        }
        cv_.notify_all();
        return cancelled;
    }

    // Submit a request asynchronously (caller reads events from req.channel)
    void submit(CpuBatchRequest req) {
        if (!req.channel) req.channel = std::make_shared<CpuRequestChannel>();
        req.channel->request_id = req.request_id;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) {
                GenerationResult r;
                r.cancelled = true;
                req.channel->push_done(std::move(r));
                return;
            }
            queue_.push_back(std::move(req));
            telemetry.slots_queued.store((int)queue_.size(), std::memory_order_relaxed);
        }
        cv_.notify_all();
    }

    // Synchronous helper for HTTP handlers & C++ callers:
    // Submits request to continuous batcher, streams events on the CALLER thread (zero scheduler
    // blocking on network I/O!), detects client disconnect cleanly, and returns GenerationResult!
    GenerationResult run_request(
        const std::string& formatted_prompt,
        int max_tokens,
        float temp,
        float top_p,
        int top_k,
        const std::vector<std::string>& stop_seqs,
        const std::function<bool(const std::string&, int)>& on_piece,
        std::vector<int32_t>* out_token_ids = nullptr,
        const std::function<bool(int, int)>& on_prefill_progress = nullptr,
        const std::function<bool()>& is_disconnected = nullptr,
        const std::string& request_id = "",
        uint32_t rng_seed = 42,
        std::shared_ptr<CpuRequestChannel>* out_channel = nullptr,
        const std::string& session_id = "",
        bool exact_attention = false,
        int max_think_tokens = 0,
        std::atomic<int>* live_pf_cached = nullptr)
    {
        auto chan = std::make_shared<CpuRequestChannel>();
        chan->request_id = request_id;
        if (out_channel) *out_channel = chan;

        CpuBatchRequest req;
        req.request_id       = request_id;
        req.session_id       = session_id;
        req.formatted_prompt = formatted_prompt;
        req.max_tokens       = max_tokens;
        req.temp             = temp;
        req.top_p            = top_p;
        req.top_k            = top_k;
        req.rng_seed         = rng_seed;
        req.stop_seqs        = stop_seqs;
        req.record_token_ids = (out_token_ids != nullptr);
        req.exact_attention  = exact_attention;
        req.max_think_tokens = max_think_tokens;
        req.channel          = chan;
        submit(std::move(req));

        GenerationResult final_res;
        bool got_done = false;
        while (!got_done) {
            std::deque<CpuRequestEvent> local;
            {
                std::unique_lock<std::mutex> lk(chan->mu);
                chan->cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return !chan->events.empty() || chan->done;
                });
                local.swap(chan->events);
            }
            if (is_disconnected && !chan->cancel_flag.load(std::memory_order_acquire) && is_disconnected()) {
                chan->cancel_flag.store(true, std::memory_order_release);
                cv_.notify_all();
            }
            for (auto& ev : local) {
                if (ev.kind == CpuRequestEvent::Kind::Prefill) {
                    if (live_pf_cached) {
                        live_pf_cached->store(ev.pf_cached, std::memory_order_release);
                    }
                    if (on_prefill_progress && !chan->cancel_flag.load(std::memory_order_acquire)) {
                        if (!on_prefill_progress(ev.pf_done, ev.pf_total)) {
                            chan->cancel_flag.store(true, std::memory_order_release);
                            cv_.notify_all();
                        }
                    }
                } else if (ev.kind == CpuRequestEvent::Kind::Token) {
                    if (out_token_ids) out_token_ids->push_back(ev.token_id);
                    if (on_piece && !chan->cancel_flag.load(std::memory_order_acquire)) {
                        if (!on_piece(ev.piece, ev.token_id)) {
                            chan->cancel_flag.store(true, std::memory_order_release);
                            cv_.notify_all();
                        }
                    }
                } else if (ev.kind == CpuRequestEvent::Kind::Done) {
                    final_res = std::move(ev.result);
                    got_done = true;
                }
            }
        }
        return final_res;
    }

    int max_slots() const { return max_slots_; }
    CpuSlotPool& slot_pool() { return pool_; }
    const CpuSlotPool& slot_pool() const { return pool_; }

    void set_runtime_config(const CpuRuntimeConfig& cfg) {
        rt_cfg_ = cfg;
        set_multi_spec_k(cfg.multi_spec_k);
    }
    const CpuRuntimeConfig& runtime_config() const { return rt_cfg_; }

    // Override multi-slot speculative draft length K:
    //   -1 = auto universal geometry (B=1 -> K=2; B=2..4 -> K=1; B>4 -> K=0)
    //    0 = disable multi-slot speculation (plain 1 tok/user)
    // 1..4 = explicit per-user K for B <= 4
    void set_multi_spec_k(int k) {
        multi_spec_k_override_.store(k < 0 ? -1 : std::clamp(k, 0, 4), std::memory_order_release);
    }
    int multi_spec_k() const { return multi_spec_k_override_.load(std::memory_order_acquire); }

    void set_eviction_policy(SessionEvictionPolicy p) {
        pending_policy_.store((int)p, std::memory_order_release);
        telemetry.eviction_policy.store((int)p, std::memory_order_relaxed);
        cv_.notify_all();
    }

    std::string sessions_json() const {
        std::lock_guard<std::mutex> slk(sessions_json_mu_);
        return cached_sessions_json_.empty() ? "{\"policy\":\"fifo\",\"hot_actors\":0,\"warm_actors\":0,\"sessions\":[]}" : cached_sessions_json_;
    }

private:
    enum class ActivePhase : uint8_t { Prefill = 0, Decode = 1 };

    struct ActiveJob {
        int                                slot_id = -1;
        ActivePhase                        phase = ActivePhase::Prefill;
        CpuBatchRequest                    req;
        std::vector<int32_t>               prompt_tokens;
        int                                prefill_pos = 0;
        int                                n_to_prefill = 0;
        int32_t                            next_tok = -1;
        std::mt19937                       rng{42};
        std::mt19937_64                    draft_rng{0xD8AF7123ULL};
        GenerationResult                   res;
        std::unique_ptr<SpeculativeDecoder> spec_decoder;
        bool                               spec_ready = false;
        int                                cruise_step_count = 0;
        float                              cruise_ema_accepted = 0.0f;
        int                                cruise_cap_k = 0;
        bool                               think_closed = false;
        bool                               cruise_disabled_for_job = false;

        std::chrono::steady_clock::time_point t_start{};
        std::chrono::steady_clock::time_point t_dec0{};
    };

    CpuMoeEngine*         target_       = nullptr;
    ISpecDrafter*         drafter_      = nullptr;
    ActiveVocabShortlist* shortlist_    = nullptr;
    const bool*           spec_enabled_ = nullptr;
    const int*            draft_k_      = nullptr;
    int              max_slots_    = 4;
    CpuRuntimeConfig rt_cfg_{};

    CpuSlotPool               pool_;
    std::vector<float>        batch_logits_buf_;
    std::vector<const float*> batch_tap_ptr_scratch_[CPU_MAX_SLOTS_HARD];
    std::atomic<int>          multi_spec_k_override_{-1};

    mutable std::mutex                   mu_;
    std::condition_variable              cv_;
    std::condition_variable              pause_cv_;
    std::deque<CpuBatchRequest>          queue_;
    std::vector<std::shared_ptr<CpuRequestChannel>> active_channels_;
    bool                                 running_ = false;
    bool                                 paused_ = false;
    bool                                 worker_paused_ = false;
    std::atomic<bool>                    reset_idle_requested_{false};
    std::atomic<int>                     pending_policy_{-1};
    mutable std::mutex                   sessions_json_mu_;
    std::string                          cached_sessions_json_;
    std::thread                          worker_;

    ISpecSlotState* ensure_slot_spec_state(CpuSlotState& slot) {
        if (!drafter_) return nullptr;
        if (!slot.spec_state) {
            slot.spec_state = drafter_->create_slot_state();
        }
        return slot.spec_state.get();
    }
    bool is_spec_enabled() const { return spec_enabled_ && *spec_enabled_; }
    int  get_draft_k() const { return (draft_k_ && *draft_k_ > 0) ? std::clamp(*draft_k_, 1, 8) : 5; }

    int choose_multi_slot_k(int B) const {
        if (!is_spec_enabled() || B <= 0) return 0;
        const int ov = multi_spec_k_override_.load(std::memory_order_acquire);
        if (ov == 0) return 0;
        int k = 0;
        if (ov > 0) {
            k = (B <= 4) ? std::clamp(ov, 1, 7) : 0;
        } else if (drafter_ != nullptr && std::strcmp(drafter_->mode_name(), "dflash") == 0) {
            const int dcap = std::clamp(drafter_->max_k_cap(), 1, 8);
            if (B == 1)      return dcap;
            else if (B == 2) return std::min(dcap, 5);
            else if (B <= 4) return std::min(dcap, 3);
            else             return 0;
        } else {
            // Universal multi-slot K schedule (backed by batched spec-head drafting):
            //   B == 1 (decoding while another slot prefills): K = 2 (N = 3)
            //   B == 2: K = 2 (N = 6 -> 1 batched draft head read + high accept/step)
            //   B == 3: K = 2 (N = 9 -> 1 batched draft head read + high accept/step)
            //   B == 4: K = 1 (N = 8 -> exact 4x8 VNNI + single-barrier MoE)
            //   B >  4: K = 0 (plain 1 tok/user)
            if (B >= 1 && B <= 3) k = 2;
            else if (B == 4)      k = 1;
            else                  k = 0;
        }
        return std::min(k, get_draft_k());
    }

    void publish_kv_stats() {
        if (!target_ || !target_->is_loaded()) {
            telemetry.last_kv_hot_tokens.store(0, std::memory_order_relaxed);
            telemetry.last_kv_cold_tokens.store(0, std::memory_order_relaxed);
            telemetry.last_kv_mb.store(0.0, std::memory_order_relaxed);
            telemetry.last_kv_comp_ratio.store(1.0, std::memory_order_relaxed);
            return;
        }
        KvTierStats st = pool_.kv_stats();
        uint64_t total_actual = st.actual_bytes;
        uint64_t total_fp16   = st.fp16_equiv_bytes;
        if (drafter_) {
            KvTierStats dst = drafter_->kv_stats();
            total_actual += dst.actual_bytes;
            total_fp16   += dst.fp16_equiv_bytes;
        }
        const double ratio = (total_actual > 0 && total_fp16 > 0)
                           ? ((double)total_fp16 / (double)total_actual) : 1.0;
        telemetry.last_kv_hot_tokens.store(st.hot_tokens, std::memory_order_relaxed);
        telemetry.last_kv_cold_tokens.store(st.cold_tokens, std::memory_order_relaxed);
        telemetry.last_kv_mb.store((double)total_actual / (1024.0 * 1024.0), std::memory_order_relaxed);
        telemetry.last_kv_comp_ratio.store(ratio, std::memory_order_relaxed);
        telemetry.slots_allocated.store(pool_.allocated_slots(), std::memory_order_relaxed);
        const auto am = pool_.actor_metrics();
        telemetry.actors_hot.store(am.hot_actors, std::memory_order_relaxed);
        telemetry.actors_warm.store(am.warm_actors, std::memory_order_relaxed);
        telemetry.actor_passivations.store(am.passivations, std::memory_order_relaxed);
        telemetry.actor_reactivations.store(am.reactivations, std::memory_order_relaxed);
        telemetry.actor_evictions.store(am.evictions, std::memory_order_relaxed);
        telemetry.discovered_tokens_held.store(am.discovered_tokens_held, std::memory_order_relaxed);
        telemetry.eviction_policy.store((int)am.policy, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> slk(sessions_json_mu_);
            cached_sessions_json_ = pool_.sessions_json();
        }
    }

    void update_agg_tps(int emitted_tokens, double step_sec) {
        if (emitted_tokens <= 0 || step_sec <= 1e-6) return;
        double inst = (double)emitted_tokens / step_sec;
        double prev = telemetry.aggregate_tps.load(std::memory_order_relaxed);
        double next = (prev <= 0.01) ? inst : (0.7 * prev + 0.3 * inst);
        telemetry.aggregate_tps.store(next, std::memory_order_relaxed);
    }

    static bool is_job_cancelled(const ActiveJob& job) {
        return job.req.channel && job.req.channel->cancel_flag.load(std::memory_order_acquire);
    }

    void finalize_sync_text(ActiveJob& job, CpuSlotState& slot) {
        if (slot.synced_tokens.size() >= job.prompt_tokens.size()) {
            std::string synced = job.req.formatted_prompt;
            for (size_t i = job.prompt_tokens.size(); i < slot.synced_tokens.size(); ++i) {
                synced += target_->tokenizer().decode_token(slot.synced_tokens[i]);
            }
            slot.synced_prefix_text = std::move(synced);
        } else {
            slot.synced_prefix_text.clear();
        }
    }

    // Emit a generated token into `job`, checking cancel / EOS / stop_seqs / max_tokens.
    // Returns true if generation should continue.
    bool emit_job_token(ActiveJob& job, int32_t tid) {
        if (is_job_cancelled(job)) {
            job.res.cancelled = true;
            return false;
        }
        if (target_->is_eos(tid)) {
            job.res.hit_eos = true;
            return false;
        }
        if (shortlist_ && shortlist_->prompt_extra_count < 4096) {
            shortlist_->include_active_token(tid);
        }
        std::string piece = target_->tokenizer().decode_token(tid);
        job.res.text += piece;
        job.res.generated_tokens++;

        if (!job.req.stop_seqs.empty()) {
            for (const auto& s : job.req.stop_seqs) {
                if (!s.empty() && job.res.text.size() >= s.size() &&
                    job.res.text.compare(job.res.text.size() - s.size(), s.size(), s) == 0) {
                    job.res.stopped_by_seq = true;
                    job.res.text.resize(job.res.text.size() - s.size());
                    return false;
                }
            }
        }
        if (job.req.channel) {
            job.req.channel->push_token(std::move(piece), tid);
        }
        if (job.res.generated_tokens >= job.req.max_tokens) {
            return false;
        }
        return true;
    }

    void finish_job(ActiveJob& job) {
        CpuSlotState& slot = pool_.slot(job.slot_id);
        if (job.res.generated_tokens > 1 && job.t_dec0.time_since_epoch().count() > 0) {
            double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - job.t_dec0).count();
            if (dec_s > 1e-6) {
                job.res.decode_tps = (double)(job.res.generated_tokens - 1) / dec_s;
                telemetry.last_tps.store(job.res.decode_tps, std::memory_order_relaxed);
            }
        }
        if (job.spec_decoder) {
            job.res.spec_stats = job.spec_decoder->stats();
            if (job.res.spec_stats.avg_tokens_per_step > 0.0) {
                telemetry.last_spec_avg.store(job.res.spec_stats.avg_tokens_per_step, std::memory_order_relaxed);
            }
        }
        job.res.slot_id = job.slot_id;
        // Persist all discovered tokens from this turn into the Session Actor's FIFO token bank!
        if (!slot.synced_tokens.empty()) {
            pool_.supervisor().append_discovered_tokens(
                slot.discovered_tokens, slot.synced_tokens.data(), slot.synced_tokens.size());
        }
        finalize_sync_text(job, slot);
        if (target_->has_recurrent_state() && slot.cur_pos > 0) {
            ScopedSlotAttach guard(*target_, slot);
            target_->save_turn_checkpoint();
        }
        if (job.cruise_disabled_for_job) {
            for (auto& kvc : slot.kv_layers) kvc.set_cruise_enabled(rt_cfg_.cruise_enabled);
            job.cruise_disabled_for_job = false;
        }
        pool_.release_slot(job.slot_id);

        if (job.req.channel) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                active_channels_.erase(
                    std::remove(active_channels_.begin(), active_channels_.end(), job.req.channel),
                    active_channels_.end());
                telemetry.slots_active.store((int)active_channels_.size(), std::memory_order_release);
                telemetry.generating.store(!active_channels_.empty(), std::memory_order_release);
            }
            job.req.channel->assigned_slot.store(-1, std::memory_order_release);
            job.req.channel->push_done(std::move(job.res));
        }
    }

    // Prepare a newly admitted job on its assigned slot (tokenize + LCP prefix reuse!)
    bool init_admitted_job(ActiveJob& job) {
        CpuSlotState& slot = pool_.slot(job.slot_id);
        job.rng.seed(job.req.rng_seed);
        job.t_start = std::chrono::steady_clock::now();
        job.res.slot_id = job.slot_id;

        if (!target_ || !target_->is_loaded() || job.req.max_tokens <= 0) {
            return false;
        }
        const int max_ctx = target_->max_context();
        const int V = target_->vocab_size();
        const bool add_bos = target_->tokenizer().should_add_bos();

        // Exact string-prefix fast path (zero BPE boundary mismatch on multi-turn!)
        if (!slot.synced_tokens.empty() &&
            !slot.synced_prefix_text.empty() &&
            job.req.formatted_prompt.size() >= slot.synced_prefix_text.size() &&
            job.req.formatted_prompt.compare(0, slot.synced_prefix_text.size(), slot.synced_prefix_text) == 0) {
            job.prompt_tokens = slot.synced_tokens;
            if (job.req.formatted_prompt.size() > slot.synced_prefix_text.size()) {
                auto suffix = target_->tokenizer().encode(
                    job.req.formatted_prompt.substr(slot.synced_prefix_text.size()), false);
                job.prompt_tokens.insert(job.prompt_tokens.end(), suffix.begin(), suffix.end());
            }
        } else {
            job.prompt_tokens = target_->tokenizer().encode(job.req.formatted_prompt, add_bos);
        }

        if (job.prompt_tokens.empty()) return false;
        if ((int)job.prompt_tokens.size() >= max_ctx - 1) {
            job.prompt_tokens.erase(
                job.prompt_tokens.begin(),
                job.prompt_tokens.begin() + ((int)job.prompt_tokens.size() - (max_ctx - 2)));
        }
        job.res.prompt_tokens = (int)job.prompt_tokens.size();

        // Longest Common Prefix (LCP) sync with this slot's KV + DeltaNet state
        size_t lcp = 0;
        const size_t min_sz = std::min(slot.synced_tokens.size(), job.prompt_tokens.size());
        while (lcp < min_sz && slot.synced_tokens[lcp] == job.prompt_tokens[lcp]) ++lcp;

        // If rolling back (lcp < synced_tokens.size()), last_logits will be cleared, so we MUST
        // step back 1 token when lcp == prompt_tokens.size() to re-evaluate the final prompt token!
        bool stepped_back_for_logits = false;
        if (lcp == job.prompt_tokens.size() && lcp > 0 &&
            (lcp < slot.synced_tokens.size() || slot.last_logits.size() != (size_t)V)) {
            --lcp;
            stepped_back_for_logits = true;
        }
        // When partially rolling back trunk KV with a tap-based neural drafter (MTP / EAGLE-3),
        // step back 1 extra token so trunk re-evaluates token (lcp - 1) and produces fresh h_{lcp-1}
        // while keeping drafter KV positions [0 .. lcp - 2] 100% intact!
        if (!stepped_back_for_logits &&
            lcp > 0 &&
            lcp < slot.synced_tokens.size() &&
            drafter_ && !drafter_->required_trunk_taps().empty()) {
            --lcp;
        }
        if (lcp < slot.synced_tokens.size() || (lcp == 0 && slot.cur_pos > 0)) {
            ScopedSlotAttach guard(*target_, slot);
            const int best_pos = (lcp > 0) ? target_->find_best_rollback_pos((int)lcp) : 0;
            if (best_pos > 0) {
                target_->rollback_to(best_pos);
                lcp = (size_t)best_pos;
                slot.synced_tokens.resize(lcp);
                slot.synced_prefix_text.clear();
                slot.last_logits.clear();
                if (drafter_ && slot.spec_state) {
                    drafter_->rollback_slot(slot.spec_state.get(), (int)lcp);
                }
            } else {
                target_->reset_state();
                slot.synced_tokens.clear();
                slot.synced_prefix_text.clear();
                slot.last_logits.clear();
                if (slot.spec_state) slot.spec_state->reset();
                lcp = 0;
            }
        }
        job.res.cached_prompt_tokens = (int)lcp;
        job.prefill_pos  = (int)lcp;
        job.n_to_prefill = (int)(job.prompt_tokens.size() - lcp);
        job.phase        = ActivePhase::Prefill;
        if (job.req.channel && job.n_to_prefill > 0) {
            job.req.channel->push_prefill(0, job.n_to_prefill, job.res.cached_prompt_tokens);
        }
        if (job.req.exact_attention) {
            for (auto& kvc : slot.kv_layers) kvc.set_cruise_enabled(false);
            job.cruise_disabled_for_job = true;
        }
        if (job.req.max_think_tokens > 0) {
            const auto& fp = job.req.formatted_prompt;
            // Inspect ONLY the generation prompt tail (never earlier assistant turns in multi-turn KV history!)
            const size_t tail_start = (fp.size() > 48) ? (fp.size() - 48) : 0;
            const size_t open_pos = fp.rfind("<think>");
            const size_t close_pos = fp.rfind("</think>");
            if (close_pos != std::string::npos && close_pos >= tail_start &&
                (open_pos == std::string::npos || close_pos > open_pos)) {
                job.think_closed = true;
            }
        }
        return true;
    }

    // Complete prefill -> sample first token -> transition job to Decode (or return false if finished)
    bool complete_prefill_and_emit_first(ActiveJob& job, const float* first_logits) {
        const auto t_pf_end = std::chrono::steady_clock::now();
        double pf_s = std::chrono::duration<double>(t_pf_end - job.t_start).count();
        job.res.ttft_ms = pf_s * 1000.0;
        job.res.prefill_tps = (pf_s > 1e-6 && job.n_to_prefill > 0)
                            ? ((double)job.n_to_prefill / pf_s) : 0.0;
        telemetry.last_ttft_ms.store(job.res.ttft_ms, std::memory_order_relaxed);

        const int V = target_->vocab_size();
        if (shortlist_ && !job.prompt_tokens.empty()) {
            shortlist_->update_with_prompt_span(job.prompt_tokens.data(), job.prompt_tokens.size(), 2048);
        }
        int32_t first_tok = (job.req.temp <= 1e-6f)
            ? SpeculativeDecoder::argmax(first_logits, V)
            : CpuMoeEngine::sample_token_with_rng(first_logits, V, job.req.temp, job.req.top_p, job.req.top_k, job.rng);

        job.t_dec0 = std::chrono::steady_clock::now();
        if (!emit_job_token(job, first_tok)) {
            return false;
        }
        CpuSlotState& slot = pool_.slot(job.slot_id);
        if (slot.cur_pos >= target_->max_context() - 1) {
            return false;
        }
        job.next_tok = first_tok;
        job.phase = ActivePhase::Decode;
        return true;
    }

    // Initialize per-job SpeculativeDecoder on demand (used when active_slots == 1!)
    void ensure_spec_decoder(ActiveJob& job) {
        if (job.spec_ready) return;
        const bool use_neural = (drafter_ != nullptr && drafter_->is_neural_drafter());
        SpeculativeConfig scfg;
        scfg.mode = use_neural ? DraftMode::AutoHybrid : DraftMode::NgramOnly;
        scfg.dynamic_k = rt_cfg_.spec_tuning.dynamic_k;
        const bool is_block_drafter = (drafter_ != nullptr && std::strcmp(drafter_->mode_name(), "dflash") == 0);
        if (is_block_drafter) {
            const int dcap = std::clamp(drafter_->max_k_cap(), 1, 8);
            scfg.base_draft_len         = dcap;
            scfg.min_draft_len          = std::min(4, dcap);
            scfg.max_draft_len          = dcap;
            scfg.neural_max_k           = dcap;
            scfg.prefer_ngram_match_len = 0;
        } else {
            scfg.base_draft_len = get_draft_k();
            scfg.min_draft_len  = use_neural ? std::min(2, scfg.base_draft_len) : 1;
            const auto& mcfg = target_->config();
            const bool heavy_moe = CpuRuntimeConfig::is_heavy_sparse_moe(
                mcfg.n_expert, mcfg.n_expert_used, mcfg.n_ff_exp);
            const int dyn_cap = heavy_moe ? 4 : 8;
            scfg.max_draft_len  = scfg.dynamic_k ? std::max(scfg.base_draft_len, dyn_cap) : scfg.base_draft_len;
            if (rt_cfg_.spec_tuning.draft_k_max > 0) {
                const int env_cap = rt_cfg_.draft_k_max_from_env ? 8 : dyn_cap;
                scfg.max_draft_len = std::max(scfg.base_draft_len, std::min(env_cap, rt_cfg_.spec_tuning.draft_k_max));
            }
            scfg.neural_max_k           = use_neural ? std::clamp(drafter_->max_k_cap(), 1, scfg.max_draft_len) : 0;
            scfg.prefer_ngram_match_len = rt_cfg_.spec_tuning.prefer_ngram_match_len;
        }
        scfg.draft_conf_stop        = rt_cfg_.spec_tuning.conf_stop;
        scfg.draft_conf_extend      = rt_cfg_.spec_tuning.conf_extend;
        scfg.temperature = job.req.temp;
        scfg.top_p       = job.req.top_p;
        scfg.top_k       = job.req.top_k;
        scfg.rng_seed    = 0x5EED1234ULL ^ (static_cast<uint64_t>(job.req.rng_seed) * 0x9E3779B97F4A7C15ULL);
        scfg.eos_token_ids = target_->tokenizer().eos_ids;
        job.draft_rng.seed(0xD8AF7123ULL ^ (static_cast<uint64_t>(job.req.rng_seed) * 0xBF58476D1CE4E5B9ULL));

        job.spec_decoder = std::make_unique<SpeculativeDecoder>(scfg);
        if (is_block_drafter) {
            std::vector<int> arms;
            for (int k = std::min(4, scfg.max_draft_len); k <= scfg.max_draft_len; ++k) arms.push_back(k);
            job.spec_decoder->governor().set_candidates(std::move(arms));
        }
        // Seed N-gram history with persistent discovered tokens (kept alive across turns/passivation!)
        // followed by current synced tokens + anchor `next_tok`.
        CpuSlotState& slot = pool_.slot(job.slot_id);
        if (!slot.discovered_tokens.empty()) {
            job.spec_decoder->seed_prompt(slot.discovered_tokens);
        }
        job.spec_decoder->seed_prompt(slot.synced_tokens);
        if (job.next_tok >= 0) job.spec_decoder->observe_token(job.next_tok);

        if (use_neural) {
            const int   slot_id = job.slot_id;
            const bool  dyn_k   = scfg.dynamic_k;
            const float c_stop  = scfg.draft_conf_stop;
            const float c_ext   = scfg.draft_conf_extend;
            const int   base_k  = scfg.base_draft_len;
            const int   min_k   = scfg.min_draft_len;

            if (job.req.temp <= 1e-6f) {
                job.spec_decoder->set_external_drafter(
                    [this, slot_id, dyn_k, c_stop, c_ext, base_k, min_k](const std::vector<int32_t>& ctx, int max_k) -> std::vector<int32_t> {
                        if (!drafter_ || max_k <= 0 || ctx.empty()) return {};
                        CpuSlotState& sl = pool_.slot(slot_id);
                        SpecDraftRequest dreq;
                        dreq.context_tokens = &ctx;
                        dreq.anchor_token   = ctx.back();
                        dreq.cur_pos        = sl.attached ? target_->current_pos() : sl.cur_pos;
                        dreq.max_k          = max_k;
                        dreq.conf_stop      = c_stop;
                        dreq.conf_extend    = c_ext;
                        dreq.base_k         = std::min(base_k, max_k);
                        dreq.min_k          = std::min(min_k, max_k);
                        dreq.dynamic_k      = dyn_k;
                        DraftResult dr;
                        if (!drafter_->draft_greedy(ensure_slot_spec_state(sl), dreq, dr)) return {};
                        return dr.tokens;
                    });
            } else {
                const float temp  = job.req.temp;
                const float top_p = job.req.top_p;
                const int   top_k = job.req.top_k;
                std::mt19937_64* drng = &job.draft_rng;
                job.spec_decoder->set_external_prob_drafter(
                    [this, slot_id, dyn_k, c_stop, c_ext, base_k, min_k, temp, top_p, top_k, drng](const std::vector<int32_t>& ctx, int max_k) -> DraftResult {
                        DraftResult dr;
                        if (!drafter_ || max_k <= 0 || ctx.empty()) return dr;
                        CpuSlotState& sl = pool_.slot(slot_id);
                        SpecDraftRequest dreq;
                        dreq.context_tokens = &ctx;
                        dreq.anchor_token   = ctx.back();
                        dreq.cur_pos        = sl.attached ? target_->current_pos() : sl.cur_pos;
                        dreq.max_k          = max_k;
                        dreq.conf_stop      = c_stop;
                        dreq.conf_extend    = c_ext;
                        dreq.base_k         = std::min(base_k, max_k);
                        dreq.min_k          = std::min(min_k, max_k);
                        dreq.dynamic_k      = dyn_k;
                        if (!drafter_->draft_stochastic(ensure_slot_spec_state(sl), dreq, temp, top_p, top_k, *drng, dr)) {
                            dr.tokens.clear();
                            dr.distributions.clear();
                            return dr;
                        }
                        dr.from_external = !dr.tokens.empty();
                        return dr;
                    });
            }
        }
        job.spec_ready = true;
    }

    // Execute ONE chunk of prefill for `job` (returns true if job remains active, false if done/cancelled)
    bool step_prefill_chunk(ActiveJob& job, int pf_chunk) {
        if (is_job_cancelled(job)) {
            job.res.cancelled = true;
            return false;
        }
        CpuSlotState& slot = pool_.slot(job.slot_id);
        const int V = target_->vocab_size();
        const int total_ptoks = (int)job.prompt_tokens.size();

        // Exact 100% prefix cache hit (zero tokens to prefill!)
        if (job.prefill_pos == total_ptoks && slot.last_logits.size() == (size_t)V) {
            if (job.req.channel) job.req.channel->push_prefill(0, 0, job.res.cached_prompt_tokens);
            return complete_prefill_and_emit_first(job, slot.last_logits.data());
        }

        const int pos0 = job.prefill_pos;
        const int rem = total_ptoks - pos0;
        int n = std::min(pf_chunk, rem);
        // On hybrid recurrent models, place an FP16 turn-boundary checkpoint strictly BEFORE the final
        // 6 template/generation-header tokens (`<|im_start|>assistant\n<think>\n`) so stripping `<think>`
        // or toggling `Think: Off <-> On` on the next turn NEVER wipes prior context back to 0!
        const int pre_tail_pos = (target_->has_recurrent_state() && total_ptoks > 8) ? (total_ptoks - 6) : 0;
        if (pre_tail_pos > pos0 && pos0 + n > pre_tail_pos) {
            n = pre_tail_pos - pos0;
        }
        const bool save_pre_tail_ckpt = (pre_tail_pos > 0 && pos0 + n == pre_tail_pos);
        const bool is_last = (pos0 + n == total_ptoks);
        std::vector<float> first_logits;
        if (is_last) first_logits.resize((size_t)V, 0.0f);

        {
            ScopedSlotAttach guard(*target_, slot);
            target_->forward_batch_logits(
                job.prompt_tokens.data() + pos0,
                pos0, n,
                is_last ? first_logits.data() : nullptr,
                true);
            if (save_pre_tail_ckpt) {
                target_->save_turn_checkpoint();
            }
        }

        // Delegate prefill tap synchronization purely through ISpecDrafter!
        if (drafter_) {
            drafter_->prepare_prefill(
                ensure_slot_spec_state(slot),
                target_->aux_hidden_states(),
                job.prompt_tokens.data() + pos0,
                pos0, n);
        }

        slot.synced_tokens.insert(
            slot.synced_tokens.end(),
            job.prompt_tokens.begin() + (ptrdiff_t)pos0,
            job.prompt_tokens.begin() + (ptrdiff_t)(pos0 + n));
        job.prefill_pos += n;

        if (is_last) {
            slot.last_logits = first_logits;
        } else {
            slot.last_logits.clear();
        }
        if (job.req.channel) {
            const int delta_done = std::max(0, job.prefill_pos - job.res.cached_prompt_tokens);
            job.req.channel->push_prefill(delta_done, job.n_to_prefill, job.res.cached_prompt_tokens);
        }
        if (is_job_cancelled(job)) {
            job.res.cancelled = true;
            return false;
        }
        if (is_last) {
            return complete_prefill_and_emit_first(job, first_logits.data());
        }
        return true;
    }

    bool maybe_force_close_think(ActiveJob& job, CpuSlotState& slot, int max_ctx) {
        if (job.req.max_think_tokens <= 0 || job.think_closed) return true;
        if (job.res.text.find("</think>") != std::string::npos ||
            job.res.text.find("<channel|>") != std::string::npos) {
            job.think_closed = true;
            return true;
        }
        if (job.res.generated_tokens < job.req.max_think_tokens) return true;

        auto close_toks = target_->tokenizer().encode("</think>", false);
        auto nl_toks    = target_->tokenizer().encode("\n", false);
        close_toks.insert(close_toks.end(), nl_toks.begin(), nl_toks.end());
        if (close_toks.empty()) {
            job.think_closed = true;
            return true;
        }
        if (slot.cur_pos + (int)close_toks.size() + 2 >= max_ctx) {
            job.think_closed = true;
            return false;
        }
        std::vector<int32_t> feed;
        feed.reserve(close_toks.size());
        feed.push_back(job.next_tok);
        for (size_t i = 0; i + 1 < close_toks.size(); ++i) {
            feed.push_back(close_toks[i]);
        }
        const int pos0 = slot.cur_pos;
        {
            ScopedSlotAttach guard(*target_, slot);
            target_->forward_batch_logits(feed.data(), pos0, (int)feed.size(), nullptr, true);
        }
        if (drafter_) {
            drafter_->prepare_prefill(
                ensure_slot_spec_state(slot),
                target_->aux_hidden_states(),
                feed.data(), pos0, (int)feed.size());
        }
        slot.synced_tokens.insert(slot.synced_tokens.end(), feed.begin(), feed.end());
        slot.last_logits.clear();

        job.think_closed = true;
        for (int32_t ctid : close_toks) {
            if (job.spec_decoder) job.spec_decoder->observe_token(ctid);
            if (!emit_job_token(job, ctid)) return false;
        }
        job.next_tok = close_toks.back();
        return (slot.cur_pos < max_ctx - 1);
    }

    // Solo User Fast Path (`active_jobs.size() == 1`, Decode phase):
    // Runs ONE full Dynamic-K Speculative Decoding step (or 1 baseline token if --no-spec)!
    bool step_solo_decode(ActiveJob& job) {
        if (is_job_cancelled(job)) {
            job.res.cancelled = true;
            return false;
        }
        CpuSlotState& slot = pool_.slot(job.slot_id);
        const int V = target_->vocab_size();
        const int max_ctx = target_->max_context();
        const int rem_budget = std::min(job.req.max_tokens - job.res.generated_tokens,
                                        std::max(0, max_ctx - slot.cur_pos - 1));
        if (rem_budget <= 0) return false;

        const auto t0 = std::chrono::steady_clock::now();

        if (!is_spec_enabled() || rem_budget == 1) {
            batch_logits_buf_.resize((size_t)V);
            const int prev_pos = slot.cur_pos;
            const int32_t prev_tok = job.next_tok;
            {
                ScopedSlotAttach guard(*target_, slot);
                target_->forward_batch_logits(&prev_tok, target_->current_pos(), 1, batch_logits_buf_.data(), true);
            }
            if (drafter_) {
                drafter_->sync_verified(
                    ensure_slot_spec_state(slot),
                    target_->aux_hidden_states(),
                    prev_tok, prev_pos, nullptr, 0);
            }
            slot.synced_tokens.push_back(prev_tok);
            slot.last_logits.assign(batch_logits_buf_.begin(), batch_logits_buf_.begin() + V);
            int32_t nxt = (job.req.temp <= 1e-6f)
                ? SpeculativeDecoder::argmax(batch_logits_buf_.data(), V)
                : CpuMoeEngine::sample_token_with_rng(batch_logits_buf_.data(), V, job.req.temp, job.req.top_p, job.req.top_k, job.rng);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            update_agg_tps(1, dt);
            if (!emit_job_token(job, nxt)) return false;
            job.next_tok = nxt;
            if (!maybe_force_close_think(job, slot, max_ctx)) return false;
            return (slot.cur_pos < max_ctx - 1);
        }

        // Full Dynamic-K Speculative Decoding step!
        ensure_spec_decoder(job);

        const int32_t step_anchor_tok = job.next_tok;
        const int     step_anchor_pos = slot.cur_pos;

        TargetHooks hooks;
        hooks.vocab_size = V;
        hooks.save_state = [&]() { target_->save_state(); };
        hooks.forward_batch_logits = [&](const int32_t* toks, int p, int n, float* out) {
            if (p + n > max_ctx) return false;
            if (!target_->forward_batch_logits(toks, p, n, out, false)) return false;
            if (p <= (int)slot.synced_tokens.size()) {
                slot.synced_tokens.resize((size_t)p);
            }
            slot.synced_tokens.insert(slot.synced_tokens.end(), toks, toks + n);
            slot.last_logits.clear();
            return true;
        };
        hooks.rollback_to = [&](int new_pos) {
            target_->rollback_to(new_pos);
            if (new_pos >= 0 && new_pos < (int)slot.synced_tokens.size()) {
                slot.synced_tokens.resize((size_t)new_pos);
            }
            slot.last_logits.clear();
        };

        // Adaptive Speculative K Cruise Governor (universal, scale-invariant acceptance rate, strictly off when cruise_enabled==false).
        // Caps ONLY neural drafting (`neural_cap_override`) so high-confidence N-gram copy bursts & tail stitches
        // are never chopped down, and keeps a >=3 floor for neural drafters unless real acceptance < 25%.
        const int base_k = get_draft_k();
        const bool use_neural = (drafter_ != nullptr && drafter_->is_neural_drafter());
        int attempted_k = base_k;
        if (!job.req.exact_attention &&
            rt_cfg_.cruise_enabled &&
            job.cruise_step_count >= 1 &&
            (job.cruise_step_count >= 6 || step_anchor_pos >= rt_cfg_.cruise_threshold_tokens)) {
            int cur_k;
            if (job.cruise_ema_accepted < (use_neural ? 0.25f : 0.35f)) {
                cur_k = std::min(base_k, use_neural ? 3 : 2);
            } else if (job.cruise_ema_accepted < 0.50f) {
                cur_k = std::min(base_k, 3);
            } else {
                cur_k = std::min(base_k, 5);
            }
            job.cruise_cap_k = std::max(1, cur_k);
            attempted_k = job.cruise_cap_k;
        } else {
            job.cruise_cap_k = 0;
        }

        StepResult sr;
        {
            ScopedSlotAttach guard(*target_, slot);
            sr = job.spec_decoder->step(hooks, job.next_tok, target_->current_pos(), rem_budget, job.cruise_cap_k);
        }

        // Advance drafter state with exact verified trunk hidden taps & accepted tokens
        // that actually remain in trunk KV after rollback (excludes mid-draft rolled-back EOS)!
        if (drafter_ && sr.ok && !sr.accepted_tokens.empty()) {
            const int n_kv_accepted = std::max(0, sr.next_pos - step_anchor_pos - 1);
            drafter_->sync_verified(
                ensure_slot_spec_state(slot),
                target_->aux_hidden_states(),
                step_anchor_tok,
                step_anchor_pos,
                sr.accepted_tokens.data(),
                n_kv_accepted);
        }

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!sr.ok || sr.accepted_tokens.empty()) return false;
        if (!job.req.exact_attention && rt_cfg_.cruise_enabled && !sr.hit_eos && sr.n_drafted > 0 && rem_budget > sr.n_drafted) {
            const float draft_acc = static_cast<float>(std::max<size_t>(0, sr.accepted_tokens.size() - 1));
            const int denom_k = std::max(1, sr.n_drafted);
            const float step_rate = std::min(1.0f, draft_acc / static_cast<float>(denom_k));
            if (job.cruise_step_count == 0) {
                job.cruise_ema_accepted = step_rate;
            } else {
                job.cruise_ema_accepted = 0.75f * job.cruise_ema_accepted + 0.25f * step_rate;
            }
            ++job.cruise_step_count;
        }
        (void)attempted_k;
        update_agg_tps((int)sr.accepted_tokens.size(), dt);

        if (job.spec_decoder->stats().avg_tokens_per_step > 0.0) {
            telemetry.last_spec_avg.store(job.spec_decoder->stats().avg_tokens_per_step, std::memory_order_relaxed);
        }

        bool keep_going = true;
        for (int32_t tid : sr.accepted_tokens) {
            if (!emit_job_token(job, tid)) {
                keep_going = false;
                break;
            }
        }
        job.next_tok = sr.next_anchor;
        if (sr.hit_eos) keep_going = false;
        if (keep_going && !maybe_force_close_think(job, slot, max_ctx)) keep_going = false;
        return keep_going && (slot.cur_pos < max_ctx - 1);
    }

    // Main continuous-batching scheduler loop (runs on dedicated worker thread)
    void worker_loop() {
        std::vector<ActiveJob> active;
        active.reserve(CPU_MAX_SLOTS_HARD);

        const int env_pf_chunk = (rt_cfg_.prefill_chunk > 0) ? std::clamp(rt_cfg_.prefill_chunk, 4, 512) : 0;

        for (;;) {
            // 0. Honor live eviction-policy updates and non-blocking idle-slot reset requests
            if (int pp = pending_policy_.exchange(-1, std::memory_order_acq_rel); pp >= 0) {
                pool_.supervisor().set_policy(pp == 1 ? SessionEvictionPolicy::LRU : SessionEvictionPolicy::FIFO);
                publish_kv_stats();
            }
            if (reset_idle_requested_.exchange(false, std::memory_order_acq_rel)) {
                pool_.reset_slots(/*include_in_use=*/false);
                if (drafter_ && active.empty()) drafter_->reset();
                publish_kv_stats();
            }

            // 1. Reap cancelled active jobs immediately (leaves all other slots 100% intact!)
            for (size_t i = 0; i < active.size(); ) {
                if (is_job_cancelled(active[i])) {
                    active[i].res.cancelled = true;
                    finish_job(active[i]);
                    active.erase(active.begin() + (ptrdiff_t)i);
                } else {
                    ++i;
                }
            }

            // 2. Check pause / stop / admit queued requests
            {
                std::unique_lock<std::mutex> lk(mu_);
                // Drain cancelled items from queue immediately
                while (!queue_.empty() && queue_.front().channel &&
                       queue_.front().channel->cancel_flag.load(std::memory_order_acquire)) {
                    auto req = std::move(queue_.front());
                    queue_.pop_front();
                    GenerationResult r;
                    r.cancelled = true;
                    req.channel->push_done(std::move(r));
                }

                // If paused and no active jobs remain, park until resumed
                if (paused_ && active.empty()) {
                    worker_paused_ = true;
                    telemetry.slots_active.store(0, std::memory_order_relaxed);
                    telemetry.slots_queued.store((int)queue_.size(), std::memory_order_relaxed);
                    telemetry.generating.store(false, std::memory_order_relaxed);
                    pause_cv_.notify_all();
                    cv_.wait(lk, [&]() { return !paused_ || !running_; });
                    worker_paused_ = false;
                    if (!running_) break;
                    continue;
                }

                // Reject queued requests immediately if no model is loaded (e.g., failed /api/switch)
                // so worker_loop never spins at 100% CPU requeueing against an empty slot pool!
                if (!paused_ && (!target_ || !target_->is_loaded())) {
                    while (!queue_.empty()) {
                        auto req = std::move(queue_.front());
                        queue_.pop_front();
                        if (req.channel) {
                            GenerationResult r;
                            r.cancelled = true;
                            req.channel->push_done(std::move(r));
                        }
                    }
                }

                // Admit queued requests into available slots (unless paused or model unloaded)
                while (!paused_ && target_ && target_->is_loaded() && !queue_.empty() && (int)active.size() < max_slots_) {
                    auto req = std::move(queue_.front());
                    queue_.pop_front();
                    if (req.channel && req.channel->cancel_flag.load(std::memory_order_acquire)) {
                        GenerationResult r;
                        r.cancelled = true;
                        req.channel->push_done(std::move(r));
                        continue;
                    }
                    int sid = pool_.acquire_slot(req.formatted_prompt, nullptr, req.session_id);
                    if (sid < 0) {
                        if (active.empty()) {
                            // No active job can free a slot (e.g. uninitialized pool) — reject cleanly!
                            if (req.channel) {
                                GenerationResult r;
                                r.cancelled = true;
                                req.channel->push_done(std::move(r));
                            }
                            continue;
                        }
                        queue_.push_front(std::move(req));
                        break;
                    }
                    ActiveJob job;
                    job.slot_id = sid;
                    job.req = std::move(req);
                    if (job.req.channel) {
                        job.req.channel->assigned_slot.store(sid, std::memory_order_release);
                        active_channels_.push_back(job.req.channel);
                    }
                    lk.unlock();
                    bool ok = init_admitted_job(job);
                    if (ok) {
                        active.push_back(std::move(job));
                    } else {
                        finish_job(job);
                    }
                    lk.lock();
                }

                telemetry.slots_active.store((int)active.size(), std::memory_order_relaxed);
                telemetry.slots_queued.store((int)queue_.size(), std::memory_order_relaxed);
                telemetry.generating.store(!active.empty(), std::memory_order_relaxed);

                if (active.empty()) {
                    if (!running_) break;
                    cv_.wait(lk, [&]() { return !running_ || paused_ || !queue_.empty(); });
                    if (!running_ && queue_.empty()) break;
                    continue;
                }
            }

            if (!target_ || !target_->is_loaded()) {
                for (auto& j : active) {
                    j.res.cancelled = true;
                    finish_job(j);
                }
                active.clear();
                continue;
            }

            // 3. Classify active jobs into Prefill vs Decode
            int n_decode  = 0;
            int best_pf_idx = -1;
            int best_pf_rem = INT32_MAX;
            for (int i = 0; i < (int)active.size(); ++i) {
                if (active[(size_t)i].phase == ActivePhase::Prefill) {
                    int rem = (int)active[(size_t)i].prompt_tokens.size() - active[(size_t)i].prefill_pos;
                    if (rem < best_pf_rem) {
                        best_pf_rem = rem;
                        best_pf_idx = i;
                    }
                } else {
                    ++n_decode;
                }
            }

            // 4A. Interleaved Chunked Prefill (Shortest-Remaining-Prefill-First so "Hello" gets <0.5s TTFT!)
            if (best_pf_idx >= 0) {
                // Keep chunks bounded (64 while other slots decode, 512 when prefill-only so 256-expert MoE
                // amortizes expert reads 4x and hits AVX-512 VNNI 6x16 across every active expert!).
                int pf_chunk = (n_decode > 0) ? 64 : 512;
                if (env_pf_chunk > 0) {
                    pf_chunk = (n_decode > 0) ? std::min(env_pf_chunk, 128) : env_pf_chunk;
                }
                bool alive = step_prefill_chunk(active[(size_t)best_pf_idx], pf_chunk);
                if (!alive) {
                    finish_job(active[(size_t)best_pf_idx]);
                    active.erase(active.begin() + (ptrdiff_t)best_pf_idx);
                }
                publish_kv_stats();

                // If NO slots are currently in Decode, loop immediately to admit new arrivals / finish prefill!
                if (n_decode == 0) continue;
            }

            // 4B. Re-collect Decode jobs (note: a short prefill like "Hello" may have JUST entered Decode!)
            int dec_indices[CPU_MAX_SLOTS_HARD];
            int n_dec = 0;
            for (int i = 0; i < (int)active.size() && n_dec < CPU_MAX_SLOTS_HARD; ++i) {
                if (active[(size_t)i].phase == ActivePhase::Decode) {
                    dec_indices[n_dec++] = i;
                }
            }
            if (n_dec == 0) continue;

            // 4C. Solo Fast Path (active.size() == 1): Full Dynamic-K Speculative Decoding!
            if (active.size() == 1 && n_dec == 1) {
                bool alive = step_solo_decode(active[0]);
                if (!alive) {
                    finish_job(active[0]);
                    active.clear();
                }
                publish_kv_stats();
                continue;
            }

            // 4D. True Continuous Batching Multi-Slot Decode + Batched Speculative Drafting & Verification
            //     (1..16 active users packed into ONE shared DDR5 weight pass — BOTH head AND trunk!)
            const int B = n_dec;
            const int V = target_->vocab_size();
            const int max_ctx = target_->max_context();
            const int base_multi_k = choose_multi_slot_k(B);

            CpuSlotState*        slot_ptrs[CPU_MAX_SLOTS_HARD];
            int32_t              anchor_toks[CPU_MAX_SLOTS_HARD];
            int                  pos_arr[CPU_MAX_SLOTS_HARD];
            int                  rem_budget[CPU_MAX_SLOTS_HARD];
            int                  want_k_arr[CPU_MAX_SLOTS_HARD];
            int                  slot_off[CPU_MAX_SLOTS_HARD];
            int                  n_tok_arr[CPU_MAX_SLOTS_HARD];
            const int32_t*       tok_ptr_arr[CPU_MAX_SLOTS_HARD];
            bool                 slot_neural_spec[CPU_MAX_SLOTS_HARD];
            DraftResult          draft_res[CPU_MAX_SLOTS_HARD];
            std::vector<int32_t> slot_toks[CPU_MAX_SLOTS_HARD];

            // Batched neural draft collection (reads spec-head + LM-head weights ONCE across all slots!)
            int                  neural_b[CPU_MAX_SLOTS_HARD];
            ISpecSlotState*      neural_states[CPU_MAX_SLOTS_HARD];
            SpecDraftRequest     neural_reqs[CPU_MAX_SLOTS_HARD];
            DraftResult          neural_outs[CPU_MAX_SLOTS_HARD];
            int                  n_neural = 0;

            auto run_slot_ngram_draft = [](ActiveJob& job, int want_k, DraftResult& out) {
                out = DraftResult{};
                const auto& scfg = job.spec_decoder->config();
                const auto td0 = std::chrono::steady_clock::now();
                out.ngram_match_len = job.spec_decoder->ngram_drafter().draft(
                    want_k, out.tokens,
                    scfg.ngram_min_match, scfg.ngram_max_match, scfg.ngram_max_probes);
                if (scfg.dynamic_k && !out.tokens.empty() &&
                    out.ngram_match_len <= 2 && (int)out.tokens.size() > 2) {
                    out.tokens.resize(2);
                }
                out.from_external = false;
                out.draft_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - td0).count();
            };

            for (int b = 0; b < B; ++b) {
                auto& job = active[(size_t)dec_indices[b]];
                CpuSlotState& sl = pool_.slot(job.slot_id);
                slot_ptrs[b]        = &sl;
                anchor_toks[b]      = job.next_tok;
                pos_arr[b]          = sl.cur_pos;
                rem_budget[b]       = std::min(job.req.max_tokens - job.res.generated_tokens,
                                               std::max(0, max_ctx - sl.cur_pos - 1));
                slot_neural_spec[b] = false;

                const int want_k = (base_multi_k > 0 && job.req.temp <= 1e-6f && rem_budget[b] > 1)
                                 ? std::min(base_multi_k, rem_budget[b] - 1) : 0;
                want_k_arr[b] = want_k;
                if (want_k <= 0) continue;

                ensure_spec_decoder(job);
                const auto& scfg = job.spec_decoder->config();
                // Only invoke neural drafter in multi-slot mode if it maintains isolated per-slot state
                // (e.g. UniversalSpecHeadDrafter); shared-KV external draft models stay on N-gram here.
                ISpecSlotState* slot_ss = (drafter_ != nullptr && drafter_->is_neural_drafter())
                                        ? ensure_slot_spec_state(sl) : nullptr;
                const bool use_slot_neural = (slot_ss != nullptr);
                slot_neural_spec[b] = use_slot_neural;

                if (use_slot_neural) {
                    // AutoHybrid: check zero-cost exact N-gram burst first when configured
                    bool taken_by_ngram = false;
                    if (scfg.prefer_ngram_match_len > 0) {
                        run_slot_ngram_draft(job, want_k, draft_res[b]);
                        const int min_ng_toks = std::min(3, want_k);
                        if (draft_res[b].ngram_match_len >= scfg.prefer_ngram_match_len &&
                            (int)draft_res[b].tokens.size() >= min_ng_toks) {
                            taken_by_ngram = true;
                        }
                    }
                    if (!taken_by_ngram) {
                        int ext_k = want_k;
                        if (scfg.max_draft_len > 0) ext_k = std::min(ext_k, scfg.max_draft_len);
                        if (scfg.neural_max_k > 0)  ext_k = std::min(ext_k, scfg.neural_max_k);
                        ext_k = std::min(ext_k, drafter_->max_k_cap());
                        if (ext_k > 0) {
                            SpecDraftRequest dreq;
                            dreq.context_tokens = &job.spec_decoder->ngram_drafter().history();
                            dreq.anchor_token   = anchor_toks[b];
                            dreq.cur_pos        = sl.cur_pos;
                            dreq.max_k          = ext_k;
                            dreq.conf_stop      = scfg.draft_conf_stop;
                            dreq.conf_extend    = scfg.draft_conf_extend;
                            dreq.base_k         = std::min(scfg.base_draft_len, ext_k);
                            dreq.min_k          = std::min(scfg.min_draft_len, ext_k);
                            dreq.dynamic_k      = scfg.dynamic_k;

                            neural_b[n_neural]      = b;
                            neural_states[n_neural] = slot_ss;
                            neural_reqs[n_neural]   = dreq;
                            ++n_neural;
                        }
                    }
                } else {
                    run_slot_ngram_draft(job, want_k, draft_res[b]);
                }
            }

            // Execute ONE batched neural draft across all ready slots!
            if (n_neural >= 2) {
                drafter_->draft_greedy_batch(neural_states, neural_reqs, n_neural, neural_outs);
            } else if (n_neural == 1) {
                neural_outs[0] = DraftResult{};
                drafter_->draft_greedy(neural_states[0], neural_reqs[0], neural_outs[0]);
            }

            for (int ni = 0; ni < n_neural; ++ni) {
                const int b = neural_b[ni];
                auto& job = active[(size_t)dec_indices[b]];
                const auto& scfg = job.spec_decoder->config();
                const int want_k = want_k_arr[b];
                if (!neural_outs[ni].tokens.empty()) {
                    draft_res[b] = std::move(neural_outs[ni]);
                    draft_res[b].from_external = true;
                    // Optional zero-cost >=4-gram tail stitch up to want_k
                    const int cur_len = (int)draft_res[b].tokens.size();
                    if (scfg.enable_ngram_tail_stitch && cur_len > 0 && cur_len < want_k) {
                        const int rem = want_k - cur_len;
                        const int min_m = std::max(4, scfg.ngram_stitch_min_match);
                        std::vector<int32_t> tail;
                        const int mlen = job.spec_decoder->ngram_drafter().draft_from_virtual_suffix(
                            draft_res[b].tokens.data(), cur_len, rem, tail,
                            min_m, scfg.ngram_max_match, scfg.ngram_max_probes);
                        if (mlen >= min_m && !tail.empty()) {
                            draft_res[b].tokens.insert(draft_res[b].tokens.end(), tail.begin(), tail.end());
                            draft_res[b].ngram_match_len = std::max(draft_res[b].ngram_match_len, mlen);
                        }
                    }
                } else if (draft_res[b].tokens.empty()) {
                    // Graceful N-gram fallback when neural slot is not yet anchored
                    run_slot_ngram_draft(job, want_k, draft_res[b]);
                }
            }

            int total_packed_toks = 0;
            for (int b = 0; b < B; ++b) {
                if (want_k_arr[b] > 0) {
                    if ((int)draft_res[b].tokens.size() > want_k_arr[b]) {
                        draft_res[b].tokens.resize((size_t)want_k_arr[b]);
                    }
                    draft_res[b].governor_k = 0; // Keep solo ThroughputGovernor unbiased by multi-slot latency
                }
                const int kb = (int)draft_res[b].tokens.size();
                slot_toks[b].resize((size_t)(1 + kb));
                slot_toks[b][0] = anchor_toks[b];
                for (int j = 0; j < kb; ++j) {
                    slot_toks[b][(size_t)(1 + j)] = draft_res[b].tokens[(size_t)j];
                }
                slot_off[b]    = total_packed_toks;
                n_tok_arr[b]   = 1 + kb;
                tok_ptr_arr[b] = slot_toks[b].data();
                total_packed_toks += (1 + kb);
            }

            batch_logits_buf_.resize((size_t)total_packed_toks * (size_t)V);
            const auto t_step0 = std::chrono::steady_clock::now();
            bool ok = pool_.forward_multi_slot_verify(
                slot_ptrs, tok_ptr_arr, n_tok_arr, pos_arr, B, batch_logits_buf_.data());
            const double step_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_step0).count();

            // Verify, roll back rejected drafts, emit tokens, and collect batched spec-head sync entries!
            // NOTE: Defer `maybe_force_close_think` until AFTER `sync_verified_batch` so trunk aux taps stay valid!
            int done_indices[CPU_MAX_SLOTS_HARD];
            int n_done = 0;
            int total_emitted_step = 0;
            bool slot_alive[CPU_MAX_SLOTS_HARD];
            bool slot_save_last_logits[CPU_MAX_SLOTS_HARD];

            ISpecSlotState*      sync_states[CPU_MAX_SLOTS_HARD];
            TrunkTapView         sync_taps[CPU_MAX_SLOTS_HARD];
            int32_t              sync_anchors[CPU_MAX_SLOTS_HARD];
            int                  sync_pos[CPU_MAX_SLOTS_HARD];
            const int32_t*       sync_acc_ptrs[CPU_MAX_SLOTS_HARD];
            int                  sync_n_acc[CPU_MAX_SLOTS_HARD];
            std::vector<int32_t> sync_acc_buf[CPU_MAX_SLOTS_HARD];
            int                  n_sync = 0;

            for (int b = 0; b < B; ++b) {
                slot_alive[b] = false;
                slot_save_last_logits[b] = false;
                const int idx = dec_indices[b];
                auto& job = active[(size_t)idx];
                CpuSlotState& sl = *slot_ptrs[b];
                if (!ok) {
                    job.res.cancelled = true;
                    done_indices[n_done++] = idx;
                    continue;
                }

                const int kb = (int)draft_res[b].tokens.size();
                const int mb = 1 + kb;
                const float* slot_logits = batch_logits_buf_.data() + (size_t)slot_off[b] * (size_t)V;

                if (kb == 0) {
                    sl.synced_tokens.push_back(anchor_toks[b]);
                    int32_t nxt = (job.req.temp <= 1e-6f)
                        ? SpeculativeDecoder::argmax(slot_logits, V)
                        : CpuMoeEngine::sample_token_with_rng(slot_logits, V, job.req.temp, job.req.top_p, job.req.top_k, job.rng);

                    if (job.spec_decoder) {
                        job.spec_decoder->observe_token(nxt);
                    }
                    if (drafter_ && slot_neural_spec[b]) {
                        TrunkTapView slot_taps = target_->aux_hidden_states_slice(
                            slot_off[b], mb, pos_arr[b], batch_tap_ptr_scratch_[b]);
                        if (slot_taps.valid_for(mb)) {
                            sync_states[n_sync]   = ensure_slot_spec_state(sl);
                            sync_taps[n_sync]     = slot_taps;
                            sync_anchors[n_sync]  = anchor_toks[b];
                            sync_pos[n_sync]      = pos_arr[b];
                            sync_acc_ptrs[n_sync] = nullptr;
                            sync_n_acc[n_sync]    = 0;
                            ++n_sync;
                        }
                    }

                    ++total_emitted_step;
                    bool keep = emit_job_token(job, nxt);
                    job.next_tok = nxt;
                    slot_alive[b] = keep;
                    slot_save_last_logits[b] = true;
                } else {
                    TargetHooks hooks;
                    hooks.vocab_size = V;
                    hooks.forward_batch_logits = [&](const int32_t* /*toks*/, int /*p*/, int n, float* out) -> bool {
                        if (n != mb) return false;
                        std::memcpy(out, slot_logits, (size_t)n * (size_t)V * sizeof(float));
                        return true;
                    };
                    hooks.rollback_to = [&](int new_pos) {
                        pool_.rollback_slot(sl, new_pos);
                    };

                    StepResult sr = job.spec_decoder->verify_and_accept(
                        hooks, anchor_toks[b], pos_arr[b], draft_res[b], rem_budget[b]);

                    if (!sr.ok || sr.accepted_tokens.empty()) {
                        job.res.cancelled = true;
                        done_indices[n_done++] = idx;
                        continue;
                    }

                    const int n_committed = std::clamp(sr.next_pos - pos_arr[b], 0, mb);
                    if (pos_arr[b] <= (int)sl.synced_tokens.size()) {
                        sl.synced_tokens.resize((size_t)pos_arr[b]);
                    }
                    sl.synced_tokens.insert(
                        sl.synced_tokens.end(),
                        slot_toks[b].begin(),
                        slot_toks[b].begin() + (ptrdiff_t)n_committed);
                    sl.last_logits.clear();

                    job.spec_decoder->ngram_drafter().observe_batch(sr.accepted_tokens);

                    if (drafter_ && slot_neural_spec[b]) {
                        TrunkTapView slot_taps = target_->aux_hidden_states_slice(
                            slot_off[b], mb, pos_arr[b], batch_tap_ptr_scratch_[b]);
                        if (slot_taps.valid_for(mb)) {
                            const int n_kv_accepted = std::max(0, sr.next_pos - pos_arr[b] - 1);
                            sync_acc_buf[n_sync]  = sr.accepted_tokens;
                            sync_states[n_sync]   = ensure_slot_spec_state(sl);
                            sync_taps[n_sync]     = slot_taps;
                            sync_anchors[n_sync]  = anchor_toks[b];
                            sync_pos[n_sync]      = pos_arr[b];
                            sync_acc_ptrs[n_sync] = sync_acc_buf[n_sync].data();
                            sync_n_acc[n_sync]    = n_kv_accepted;
                            ++n_sync;
                        }
                    }

                    total_emitted_step += (int)sr.accepted_tokens.size();
                    if (job.spec_decoder->stats().avg_tokens_per_step > 0.0) {
                        telemetry.last_spec_avg.store(
                            job.spec_decoder->stats().avg_tokens_per_step, std::memory_order_relaxed);
                    }

                    bool keep = true;
                    for (int32_t tid : sr.accepted_tokens) {
                        if (!emit_job_token(job, tid)) {
                            keep = false;
                            break;
                        }
                    }
                    job.next_tok = sr.next_anchor;
                    if (sr.hit_eos) keep = false;
                    slot_alive[b] = keep;
                }
            }

            // Execute ONE batched verified-token sync across all neural slots (reads head weights ONCE!)
            if (drafter_ && n_sync >= 2) {
                drafter_->sync_verified_batch(
                    sync_states, sync_taps, sync_anchors, sync_pos, sync_acc_ptrs, sync_n_acc, n_sync);
            } else if (drafter_ && n_sync == 1) {
                drafter_->sync_verified(
                    sync_states[0], sync_taps[0], sync_anchors[0], sync_pos[0], sync_acc_ptrs[0], sync_n_acc[0]);
            }

            // Finalize per-slot think-closing & completion status (safe after aux taps are consumed!)
            for (int b = 0; b < B; ++b) {
                if (!ok) break;
                const int idx = dec_indices[b];
                auto& job = active[(size_t)idx];
                if (job.res.cancelled) continue; // Already pushed to done_indices
                CpuSlotState& sl = *slot_ptrs[b];
                bool keep = slot_alive[b];
                if (keep && !maybe_force_close_think(job, sl, max_ctx)) keep = false;
                if (!keep || sl.cur_pos >= max_ctx - 1) {
                    if (slot_save_last_logits[b]) {
                        const float* slot_logits = batch_logits_buf_.data() + (size_t)slot_off[b] * (size_t)V;
                        sl.last_logits.assign(slot_logits, slot_logits + V);
                    }
                    done_indices[n_done++] = idx;
                } else if (slot_save_last_logits[b]) {
                    sl.last_logits.clear();
                }
            }
            if (ok && total_emitted_step > 0) {
                update_agg_tps(total_emitted_step, step_s);
            }

            // Remove finished jobs in reverse index order
            std::sort(done_indices, done_indices + n_done, std::greater<int>());
            for (int d = 0; d < n_done; ++d) {
                const int idx = done_indices[d];
                finish_job(active[(size_t)idx]);
                active.erase(active.begin() + (ptrdiff_t)idx);
            }
            publish_kv_stats();
        }
    }
};

} // namespace orochi::cpu_moe
