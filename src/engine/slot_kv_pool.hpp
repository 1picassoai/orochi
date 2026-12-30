#pragma once
// slot_kv_pool.hpp — Backend-Agnostic Multi-Slot KV-Cache Partition Manager (Metal 4 & Vulkan 1.2)
// Pure C++17: ZERO Metal / Vulkan / HTTP socket dependencies.
// Manages N concurrent user slots (default 1, up to 32) with disjoint contiguous KV slabs
// (kv_offset = slot_id * max_ctx_per_slot), per-slot state machine, sampling config & cancellation.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace orochi {

static constexpr int MAX_BATCH_SLOTS = 32;

enum class SlotState : uint8_t {
    FREE = 0,
    PREFILL,
    DECODE,
    DONE,
    CANCELLED
};

struct SlotSamplingParams {
    float    temp            = 0.0f;
    float    top_p           = 0.95f;
    int      top_k           = 64;
    float    repeat_penalty  = 1.0f;
    bool     enable_thinking = false;
    int      think_budget    = 512;
    int      cascade_pct     = 100;
    bool     enable_spec     = false;
    uint64_t seed            = 0x9E3779B97F4A7C15ULL;
};

struct SlotMetrics {
    int         slot_id     = -1;
    uint64_t    request_id  = 0;
    int         prompt_toks = 0;
    int         gen_toks    = 0;
    int         kv_reused   = 0;
    int         ctx_used    = 0;
    double      pf_tps      = 0.0;
    double      dec_tps     = 0.0;
    double      ttft_ms     = 0.0;
    bool        hit_eos     = false;
    bool        cancelled   = false;
    std::string full_text;
};

struct KvSlot {
    int       slot_id     = 0;
    SlotState state       = SlotState::FREE;
    uint64_t  kv_offset   = 0; // slot_id * max_ctx_per_slot (in logical token positions)
    int       max_ctx     = 0;
    int       pos         = 0; // current sequence length materialized in this slot's KV slab
    int       prefill_done = 0;
    int       max_tokens  = 2048;
    int       gen_tokens  = 0;
    int       next_tok    = -1;
    bool      hit_eos     = false;
    uint64_t  request_id  = 0;

    std::vector<int>   prompt_tokens;
    std::vector<int>   cached_toks;
    std::string        full_text;
    SlotSamplingParams sampling;

    std::shared_ptr<std::atomic<bool>> cancel_flag;

    // Timing metrics
    std::chrono::steady_clock::time_point t_admit{};
    std::chrono::steady_clock::time_point t_pf_start{};
    std::chrono::steady_clock::time_point t_dec_start{};
    std::chrono::steady_clock::time_point t_last_heartbeat{};
    double ttft_ms = 0.0;
    double pf_tps  = 0.0;

    // Non-blocking delivery hooks (decoupled from HTTP/sockets)
    std::function<bool(const std::string& piece, int tok_id, int gen_n, double cur_tps)> on_token;
    std::function<void(int pf_done, int pf_total, double pf_tps)>                        on_prefill;
    std::function<void()>                                                                on_heartbeat;
    std::function<void(const SlotMetrics&)>                                              on_done;

    bool is_cancelled() const {
        return cancel_flag && cancel_flag->load(std::memory_order_acquire);
    }

    void reset_for_reuse() {
        state        = SlotState::FREE;
        pos          = 0;
        prefill_done = 0;
        max_tokens   = 2048;
        gen_tokens   = 0;
        next_tok     = -1;
        hit_eos      = false;
        request_id   = 0;
        prompt_tokens.clear();
        cached_toks.clear();
        full_text.clear();
        sampling     = SlotSamplingParams{};
        cancel_flag.reset();
        ttft_ms      = 0.0;
        pf_tps       = 0.0;
        on_token     = nullptr;
        on_prefill   = nullptr;
        on_heartbeat = nullptr;
        on_done      = nullptr;
    }

    SlotMetrics build_metrics(bool was_cancelled) const {
        SlotMetrics m{};
        m.slot_id     = slot_id;
        m.request_id  = request_id;
        m.prompt_toks = (int)prompt_tokens.size();
        m.gen_toks    = gen_tokens;
        m.kv_reused   = 0;
        m.ctx_used    = pos;
        m.pf_tps      = pf_tps;
        m.ttft_ms     = ttft_ms;
        m.hit_eos     = hit_eos;
        m.cancelled   = was_cancelled;
        m.full_text   = full_text;
        if (gen_tokens > 0 && t_dec_start.time_since_epoch().count() > 0) {
            double dt = std::max(1e-6, std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_dec_start).count());
            m.dec_tps = (double)gen_tokens / dt;
        }
        return m;
    }
};

struct SlotPoolStats {
    int total   = 1;
    int active  = 0;
    int free    = 1;
    int prefill = 0;
    int decode  = 0;
};

class SlotKvPool {
public:
    void init(int num_slots, int max_ctx_per_slot) {
        num_slots_        = std::clamp(num_slots, 1, MAX_BATCH_SLOTS);
        max_ctx_per_slot_ = std::max(256, max_ctx_per_slot);
        slots_.clear();
        slots_.resize((size_t)num_slots_);
        for (int i = 0; i < num_slots_; ++i) {
            auto& s = slots_[(size_t)i];
            s.reset_for_reuse();
            s.slot_id   = i;
            s.max_ctx   = max_ctx_per_slot_;
            s.kv_offset = (uint64_t)i * (uint64_t)max_ctx_per_slot_;
        }
    }

    int total_slots() const { return num_slots_; }
    int max_ctx_per_slot() const { return max_ctx_per_slot_; }

    uint64_t kv_offset(int slot_id) const {
        if (slot_id < 0 || slot_id >= num_slots_) return 0;
        return slots_[(size_t)slot_id].kv_offset;
    }

    int acquire_free_slot() {
        for (int i = 0; i < num_slots_; ++i) {
            if (slots_[(size_t)i].state == SlotState::FREE) {
                return i;
            }
        }
        return -1;
    }

    void release_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= num_slots_) return;
        slots_[(size_t)slot_id].reset_for_reuse();
    }

    KvSlot& slot(int slot_id) { return slots_[(size_t)slot_id]; }
    const KvSlot& slot(int slot_id) const { return slots_[(size_t)slot_id]; }

    SlotPoolStats stats() const {
        SlotPoolStats st{};
        st.total = num_slots_;
        st.free  = 0;
        for (int i = 0; i < num_slots_; ++i) {
            switch (slots_[(size_t)i].state) {
                case SlotState::FREE:    st.free++; break;
                case SlotState::PREFILL: st.prefill++; st.active++; break;
                case SlotState::DECODE:  st.decode++;  st.active++; break;
                case SlotState::DONE:
                case SlotState::CANCELLED:
                    st.active++;
                    break;
            }
        }
        return st;
    }

    std::vector<int> slots_in_state(SlotState target) const {
        std::vector<int> out;
        out.reserve((size_t)num_slots_);
        for (int i = 0; i < num_slots_; ++i) {
            if (slots_[(size_t)i].state == target) out.push_back(i);
        }
        return out;
    }

private:
    int num_slots_        = 1;
    int max_ctx_per_slot_ = 2048;
    std::vector<KvSlot> slots_;
};

} // namespace orochi
