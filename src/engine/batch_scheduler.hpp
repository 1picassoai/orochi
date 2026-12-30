#pragma once
// batch_scheduler.hpp — Continuous-Batching Execution Planner & Thread-Safe Request Queue
// Pure C++17: Decoupled from HTTP sockets AND GPU backends (reusable across Metal 4 & Vulkan 1.2).
// Admits concurrent requests into SlotKvPool, interleaves chunked prefill with TRUE batched GPU
// decode (B active slots in ONE GPU pass), streams tokens per-step without stalling other slots,
// flushes keep-alive heartbeats during long prefill, and reaps cancelled clients immediately.

#include "slot_kv_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orochi {

struct BatchRequest {
    std::vector<int>   prompt_tokens;
    int                max_tokens = 2048;
    SlotSamplingParams sampling;
    std::shared_ptr<std::atomic<bool>> cancel_flag;

    std::function<bool(const std::string& piece, int tok_id, int gen_n, double cur_tps)> on_token;
    std::function<void(int pf_done, int pf_total, double pf_tps)>                        on_prefill;
    std::function<void()>                                                                on_heartbeat;
    std::function<void(const SlotMetrics&)>                                              on_done;
};

// Backend execution hooks (implemented cleanly by Metal 4 or Vulkan 1.2 engines)
struct BatchBackend {
    int max_decode_batch   = 16; // Max slots in one batched GPU decode pass
    int prefill_chunk_size = 64; // Tokens per prefill chunk

    // Prefill n_toks prompt tokens into slot_id at [pos0 .. pos0 + n_toks - 1] (skip_lm = true)
    std::function<void(int slot_id, const int* tok_ids, int n_toks, int pos0)> prefill_chunk;

    // Prefill the final prompt token at `pos` for `slot` and sample the first generated token
    std::function<int(KvSlot& slot, int last_tok, int pos)> prefill_last_and_sample;

    // Run ONE batched GPU decode pass for B active slots (tok_ids[B], slot_ids[B], slot_pos[B])
    // and sample one next token per slot into out_next_toks[B].
    std::function<void(KvSlot* const* batch_slots,
                       const int* tok_ids,
                       const int* slot_ids,
                       const int* slot_pos,
                       int B,
                       int* out_next_toks)> decode_batch_and_sample;

    // Decode token ID to UTF-8 piece
    std::function<std::string(int tok_id)> decode_token;

    // Check whether tok_id terminates generation for this slot
    std::function<bool(int tok_id, const KvSlot& slot)> is_stop_token;

    // Optional hook called after each emitted token (e.g. per-slot LoopGuard / repeat history)
    std::function<void(KvSlot& slot, int emitted_tok)> on_slot_emit;
};

struct SchedulerStatus {
    int      total_slots         = 1;
    int      active_slots        = 0;
    int      free_slots          = 1;
    int      prefill_slots       = 0;
    int      decode_slots        = 0;
    int      queued_requests     = 0;
    int      max_ctx_per_slot    = 0;
    uint64_t total_completed     = 0;
    uint64_t total_cancelled     = 0;
    uint64_t total_decode_steps  = 0;
    uint64_t total_decode_tokens = 0;
};

class BatchScheduler {
public:
    BatchScheduler() = default;
    ~BatchScheduler() { stop(); }

    BatchScheduler(const BatchScheduler&) = delete;
    BatchScheduler& operator=(const BatchScheduler&) = delete;

    void start(int num_slots, int max_ctx_per_slot, BatchBackend backend) {
        stop();
        {
            std::lock_guard<std::mutex> lk(mu_);
            pool_.init(num_slots, max_ctx_per_slot);
            backend_ = std::move(backend);
            if (backend_.max_decode_batch < 1) backend_.max_decode_batch = 1;
            if (backend_.max_decode_batch > MAX_BATCH_SLOTS) backend_.max_decode_batch = MAX_BATCH_SLOTS;
            if (backend_.prefill_chunk_size < 1) backend_.prefill_chunk_size = 64;
            queue_.clear();
            total_completed_     = 0;
            total_cancelled_     = 0;
            total_decode_steps_  = 0;
            total_decode_tokens_ = 0;
            update_status_locked();
            running_.store(true, std::memory_order_release);
        }
        worker_ = std::thread([this]() { worker_loop(); });
    }

    void stop() {
        bool was_running = running_.exchange(false, std::memory_order_acq_rel);
        if (!was_running && !worker_.joinable()) return;
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();

        // Drain any remaining queued requests with cancelled completion
        std::deque<QueuedItem> leftovers;
        {
            std::lock_guard<std::mutex> lk(mu_);
            leftovers.swap(queue_);
        }
        for (auto& item : leftovers) {
            if (item.req.on_done) {
                SlotMetrics m{};
                m.request_id  = item.id;
                m.prompt_toks = (int)item.req.prompt_tokens.size();
                m.cancelled   = true;
                item.req.on_done(m);
            }
        }
    }

    bool is_running() const {
        return running_.load(std::memory_order_acquire);
    }

    uint64_t submit(BatchRequest req) {
        uint64_t rid = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            rid = ++next_req_id_;
            queue_.push_back(QueuedItem{rid, std::move(req)});
            status_cache_.queued_requests = (int)queue_.size();
        }
        cv_.notify_one();
        return rid;
    }

    void cancel_all() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& q : queue_) {
            if (q.req.cancel_flag) q.req.cancel_flag->store(true, std::memory_order_release);
        }
        cancel_all_epoch_.fetch_add(1, std::memory_order_acq_rel);
        cv_.notify_one();
    }

    SchedulerStatus status() const {
        std::lock_guard<std::mutex> lk(mu_);
        return status_cache_;
    }

private:
    struct QueuedItem {
        uint64_t     id = 0;
        BatchRequest req;
    };

    SlotKvPool   pool_;
    BatchBackend backend_;

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::deque<QueuedItem>  queue_;
    SchedulerStatus         status_cache_{};

    std::thread             worker_;
    std::atomic<bool>       running_{false};
    std::atomic<uint64_t>   cancel_all_epoch_{0};
    uint64_t                seen_cancel_epoch_   = 0;
    uint64_t                next_req_id_         = 0;
    uint64_t                total_completed_     = 0;
    uint64_t                total_cancelled_     = 0;
    uint64_t                total_decode_steps_  = 0;
    uint64_t                total_decode_tokens_ = 0;

    void update_status_locked() {
        auto ps = pool_.stats();
        status_cache_.total_slots         = ps.total;
        status_cache_.active_slots        = ps.active;
        status_cache_.free_slots          = ps.free;
        status_cache_.prefill_slots       = ps.prefill;
        status_cache_.decode_slots        = ps.decode;
        status_cache_.queued_requests     = (int)queue_.size();
        status_cache_.max_ctx_per_slot    = pool_.max_ctx_per_slot();
        status_cache_.total_completed     = total_completed_;
        status_cache_.total_cancelled     = total_cancelled_;
        status_cache_.total_decode_steps  = total_decode_steps_;
        status_cache_.total_decode_tokens = total_decode_tokens_;
    }

    void publish_status() {
        std::lock_guard<std::mutex> lk(mu_);
        update_status_locked();
    }

    void finish_slot(int sid, bool cancelled) {
        KvSlot& sl = pool_.slot(sid);
        sl.state = cancelled ? SlotState::CANCELLED : SlotState::DONE;
        auto cb = std::move(sl.on_done);
        SlotMetrics m = sl.build_metrics(cancelled);
        if (cancelled) total_cancelled_++;
        else           total_completed_++;
        pool_.release_slot(sid);
        publish_status();
        if (cb) cb(m);
    }

    void reap_cancelled_slots() {
        uint64_t cur_epoch = cancel_all_epoch_.load(std::memory_order_acquire);
        bool force_all = (cur_epoch != seen_cancel_epoch_);
        seen_cancel_epoch_ = cur_epoch;
        for (int sid = 0; sid < pool_.total_slots(); ++sid) {
            KvSlot& sl = pool_.slot(sid);
            if (sl.state == SlotState::FREE) continue;
            if (force_all || sl.is_cancelled()) {
                finish_slot(sid, true);
            }
        }
    }

    void admit_queued_requests() {
        while (true) {
            int sid = pool_.acquire_free_slot();
            if (sid < 0) break;

            QueuedItem item;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (queue_.empty()) break;
                item = std::move(queue_.front());
                queue_.pop_front();
                status_cache_.queued_requests = (int)queue_.size();
            }

            if (item.req.cancel_flag && item.req.cancel_flag->load(std::memory_order_acquire)) {
                total_cancelled_++;
                if (item.req.on_done) {
                    SlotMetrics m{};
                    m.request_id  = item.id;
                    m.prompt_toks = (int)item.req.prompt_tokens.size();
                    m.cancelled   = true;
                    item.req.on_done(m);
                }
                continue;
            }

            KvSlot& sl = pool_.slot(sid);
            sl.reset_for_reuse();
            sl.slot_id    = sid;
            sl.max_ctx    = pool_.max_ctx_per_slot();
            sl.kv_offset  = pool_.kv_offset(sid);
            sl.request_id = item.id;
            sl.sampling   = item.req.sampling;
            sl.max_tokens = std::max(1, item.req.max_tokens);
            sl.cancel_flag  = std::move(item.req.cancel_flag);
            sl.on_token     = std::move(item.req.on_token);
            sl.on_prefill   = std::move(item.req.on_prefill);
            sl.on_heartbeat = std::move(item.req.on_heartbeat);
            sl.on_done      = std::move(item.req.on_done);

            // Context-safe prompt truncation if prompt exceeds slot KV capacity
            auto& ptoks = item.req.prompt_tokens;
            const int max_prompt = std::max(1, sl.max_ctx - 2);
            if ((int)ptoks.size() > max_prompt) {
                const int sink_n = std::min(64, max_prompt / 8);
                const int tail_n = max_prompt - sink_n;
                std::vector<int> trimmed;
                trimmed.reserve((size_t)max_prompt);
                trimmed.insert(trimmed.end(), ptoks.begin(), ptoks.begin() + sink_n);
                trimmed.insert(trimmed.end(), ptoks.end() - tail_n, ptoks.end());
                sl.prompt_tokens = std::move(trimmed);
            } else {
                sl.prompt_tokens = std::move(ptoks);
            }

            auto now = std::chrono::steady_clock::now();
            sl.t_admit          = now;
            sl.t_pf_start       = now;
            sl.t_last_heartbeat = now;

            if (sl.prompt_tokens.empty()) {
                sl.state = SlotState::DONE;
                finish_slot(sid, false);
                continue;
            }

            sl.state = SlotState::PREFILL;
            publish_status();
        }
    }

    void flush_heartbeats() {
        auto now = std::chrono::steady_clock::now();
        for (int sid = 0; sid < pool_.total_slots(); ++sid) {
            KvSlot& sl = pool_.slot(sid);
            if (sl.state != SlotState::PREFILL) continue;
            if (sl.is_cancelled()) continue;
            double ms = std::chrono::duration<double, std::milli>(now - sl.t_last_heartbeat).count();
            if (ms >= 1500.0) {
                sl.t_last_heartbeat = now;
                if (sl.on_heartbeat) sl.on_heartbeat();
            }
        }
    }

    void run_prefill_step() {
        auto ps = pool_.stats();
        if (ps.prefill == 0) return;

        // Cold-start burst (no active decode slots yet): drain waiting short prompts together so a
        // simultaneous burst of N requests enters full B=N batched decode on the very first step!
        // Steady-state (active decode slots present): cap prefill to 1 chunk per tick so existing
        // streaming users never stall while a new long prompt prefills.
        const bool burst_mode = (ps.decode == 0);
        int token_budget = burst_mode
                         ? std::max(1024, backend_.prefill_chunk_size * pool_.total_slots())
                         : backend_.prefill_chunk_size;

        int tokens_spent = 0;
        bool made_progress = true;
        while (made_progress && tokens_spent < token_budget && running_.load(std::memory_order_acquire)) {
            made_progress = false;
            if (burst_mode) {
                // Pick up sibling requests that arrived while the previous slot prefilled
                admit_queued_requests();
            }

            auto pf_slots = pool_.slots_in_state(SlotState::PREFILL);
            if (pf_slots.empty()) break;

            for (int sid : pf_slots) {
                if (tokens_spent >= token_budget) break;
                if (!running_.load(std::memory_order_acquire)) break;

                KvSlot& sl = pool_.slot(sid);
                if (sl.state != SlotState::PREFILL) continue;
                if (sl.is_cancelled()) {
                    finish_slot(sid, true);
                    continue;
                }

                const int n_prompt = (int)sl.prompt_tokens.size();
                const int bulk_end = n_prompt - 1;

                if (sl.prefill_done < bulk_end) {
                    int rem_bulk = bulk_end - sl.prefill_done;
                    int chunk = std::min(backend_.prefill_chunk_size, rem_bulk);
                    if (chunk > 0 && backend_.prefill_chunk) {
                        backend_.prefill_chunk(sid, sl.prompt_tokens.data() + sl.prefill_done, chunk, sl.prefill_done);
                    }
                    sl.prefill_done += chunk;
                    sl.pos = sl.prefill_done;
                    tokens_spent += chunk;
                    made_progress = true;

                    double dt = std::max(1e-6, std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - sl.t_pf_start).count());
                    if (sl.on_prefill) sl.on_prefill(sl.prefill_done, n_prompt, (double)sl.prefill_done / dt);

                    if (sl.is_cancelled()) {
                        finish_slot(sid, true);
                        continue;
                    }
                    // If still more bulk tokens remain and we are interleaving with decode, stop here
                    if (!burst_mode && sl.prefill_done < bulk_end) {
                        break;
                    }
                }

                // Final prompt token -> sample & immediately emit first token (minimum TTFT!)
                if (sl.prefill_done == bulk_end && (tokens_spent < token_budget || bulk_end == 0)) {
                    int first_tok = backend_.prefill_last_and_sample(sl, sl.prompt_tokens.back(), bulk_end);
                    sl.prefill_done = n_prompt;
                    sl.pos          = n_prompt;
                    tokens_spent   += 1;
                    made_progress   = true;

                    auto now = std::chrono::steady_clock::now();
                    double dt_pf = std::max(1e-6, std::chrono::duration<double>(now - sl.t_pf_start).count());
                    sl.pf_tps      = (double)n_prompt / dt_pf;
                    sl.ttft_ms     = std::chrono::duration<double, std::milli>(now - sl.t_admit).count();
                    sl.t_dec_start = now;
                    if (sl.on_prefill) sl.on_prefill(n_prompt, n_prompt, sl.pf_tps);

                    if (sl.is_cancelled()) {
                        finish_slot(sid, true);
                        continue;
                    }

                    if (backend_.is_stop_token && backend_.is_stop_token(first_tok, sl)) {
                        sl.hit_eos = true;
                        finish_slot(sid, false);
                        continue;
                    }

                    std::string piece = backend_.decode_token ? backend_.decode_token(first_tok) : std::string();
                    sl.full_text  += piece;
                    sl.gen_tokens  = 1;
                    sl.next_tok    = first_tok;
                    if (backend_.on_slot_emit) backend_.on_slot_emit(sl, first_tok);

                    bool keep_going = true;
                    if (sl.on_token) {
                        keep_going = sl.on_token(piece, first_tok, sl.gen_tokens, 0.0);
                    }
                    if (!keep_going || sl.is_cancelled()) {
                        finish_slot(sid, true);
                        continue;
                    }
                    if (sl.gen_tokens >= sl.max_tokens || sl.pos >= sl.max_ctx - 1) {
                        finish_slot(sid, false);
                        continue;
                    }

                    sl.state = SlotState::DECODE;
                    publish_status();
                    if (!burst_mode) break;
                }
            }
            flush_heartbeats();
        }
    }

    void run_decode_step() {
        reap_cancelled_slots();
        auto dec_slots = pool_.slots_in_state(SlotState::DECODE);
        if (dec_slots.empty()) return;

        const int max_b = backend_.max_decode_batch;
        int tok_ids[MAX_BATCH_SLOTS];
        int slot_ids[MAX_BATCH_SLOTS];
        int slot_pos[MAX_BATCH_SLOTS];
        int out_next[MAX_BATCH_SLOTS];
        KvSlot* batch_ptrs[MAX_BATCH_SLOTS];

        for (size_t off = 0; off < dec_slots.size(); off += (size_t)max_b) {
            int B = 0;
            for (size_t i = off; i < dec_slots.size() && B < max_b; ++i) {
                int sid = dec_slots[i];
                KvSlot& sl = pool_.slot(sid);
                if (sl.state != SlotState::DECODE) continue;
                if (sl.is_cancelled()) {
                    finish_slot(sid, true);
                    continue;
                }
                batch_ptrs[B] = &sl;
                tok_ids[B]    = sl.next_tok;
                slot_ids[B]   = sid;
                slot_pos[B]   = sl.pos;
                B++;
            }
            if (B == 0) continue;

            // ONE batched GPU pass across all B active concurrent users!
            backend_.decode_batch_and_sample(batch_ptrs, tok_ids, slot_ids, slot_pos, B, out_next);
            total_decode_steps_++;
            total_decode_tokens_ += (uint64_t)B;

            auto now = std::chrono::steady_clock::now();
            for (int b = 0; b < B; ++b) {
                KvSlot& sl = *batch_ptrs[b];
                const int sid = sl.slot_id;
                sl.pos++;

                if (sl.is_cancelled()) {
                    finish_slot(sid, true);
                    continue;
                }

                int new_tok = out_next[b];
                if (backend_.is_stop_token && backend_.is_stop_token(new_tok, sl)) {
                    sl.hit_eos = true;
                    finish_slot(sid, false);
                    continue;
                }

                std::string piece = backend_.decode_token ? backend_.decode_token(new_tok) : std::string();
                sl.full_text  += piece;
                sl.gen_tokens += 1;
                sl.next_tok    = new_tok;
                if (backend_.on_slot_emit) backend_.on_slot_emit(sl, new_tok);

                double dt = std::max(1e-6, std::chrono::duration<double>(now - sl.t_dec_start).count());
                double cur_tps = (double)sl.gen_tokens / dt;

                bool keep_going = true;
                if (sl.on_token) {
                    keep_going = sl.on_token(piece, new_tok, sl.gen_tokens, cur_tps);
                }
                if (!keep_going || sl.is_cancelled()) {
                    finish_slot(sid, true);
                    continue;
                }
                if (sl.gen_tokens >= sl.max_tokens || sl.pos >= sl.max_ctx - 1) {
                    finish_slot(sid, false);
                    continue;
                }
            }
            publish_status();
        }
    }

    void worker_loop() {
        while (running_.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (queue_.empty() && pool_.stats().active == 0) {
                    cv_.wait(lk, [&]() {
                        return !running_.load(std::memory_order_acquire) || !queue_.empty();
                    });
                }
            }
            if (!running_.load(std::memory_order_acquire)) break;

            reap_cancelled_slots();
            admit_queued_requests();
            flush_heartbeats();
            run_prefill_step();
            run_decode_step();
        }

        // Clean shutdown: cancel any still-active slots so waiting HTTP handlers unblock immediately
        for (int sid = 0; sid < pool_.total_slots(); ++sid) {
            if (pool_.slot(sid).state != SlotState::FREE) {
                finish_slot(sid, true);
            }
        }
    }
};

} // namespace orochi
