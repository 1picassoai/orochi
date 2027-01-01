#pragma once
// cpu_session_actor.hpp — Virtual Actor Session Supervisor for OROCHI-CPU
//
// Layered Pekko/Orleans-style session lifecycle management (ZERO Vulkan / ZERO HTTP deps):
//   - Binds each user/agent `session_id` to an isolated stateful Actor owning:
//       (1) KV cache + DeltaNet recurrent state (`kv_layers`, `dn_ssm_state`, `dn_conv_state`)
//       (2) Prefix sync metadata (`synced_tokens`, `synced_prefix_text`, `last_logits`)
//       (3) Persistent Discovered-Token Bank (`discovered_tokens`, FIFO-bounded ring) so
//           discovered prompt/generated/speculative tokens stay alive across turns and
//           passivation instead of being destroyed.
//   - Hot / Warm Actor Shuffling:
//       * HOT actors live in `CpuSlotPool`'s active execution slots.
//       * When a new or returning `session_id` needs a slot, an idle HOT actor is selected
//         via pluggable `SessionEvictionPolicy` (default `FIFO`: oldest discovered evicted
//         first; also supports `LRU`) and **passivated** (O(1) swap) into the WARM pool
//         rather than discarded.
//       * When a passivated `session_id` sends a new message, it is O(1) **reactivated**
//         back into a HOT slot with zero re-prefill and zero lost discovered tokens.

#include "cpu_kv_tier.hpp"
#include "cpu_moe_engine.hpp"
#include "cpu_spec_slot_state.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

enum class SessionEvictionPolicy : uint8_t {
    FIFO = 0, // First In, First Out: oldest discovered actor evicted first (default)
    LRU  = 1  // Least Recently Used: longest idle actor evicted first
};

inline const char* session_eviction_policy_name(SessionEvictionPolicy p) {
    return (p == SessionEvictionPolicy::LRU) ? "lru" : "fifo";
}

inline SessionEvictionPolicy parse_session_eviction_policy(const std::string& s) {
    if (s == "lru" || s == "LRU") return SessionEvictionPolicy::LRU;
    return SessionEvictionPolicy::FIFO;
}

// ============================================================================
// Pluggable Strategy Interface for Session Eviction (DI-Injectable)
// ============================================================================
struct SessionEvictionKeyInput {
    uint64_t created_seq       = 0;
    uint64_t last_active_ms    = 0;
    size_t   synced_tokens     = 0;
    size_t   discovered_tokens = 0;
};

class ISessionEvictionPolicy {
public:
    virtual ~ISessionEvictionPolicy() = default;
    virtual const char* name() const = 0;                       // "fifo", "lru", or custom
    virtual SessionEvictionPolicy id() const = 0;               // Telemetry enum compatibility
    // Lower score = evicted first.
    virtual uint64_t eviction_score(const SessionEvictionKeyInput& in) const = 0;
};

class FifoEvictionPolicy final : public ISessionEvictionPolicy {
public:
    const char* name() const override { return "fifo"; }
    SessionEvictionPolicy id() const override { return SessionEvictionPolicy::FIFO; }
    uint64_t eviction_score(const SessionEvictionKeyInput& in) const override {
        return in.created_seq;
    }
};

class LruEvictionPolicy final : public ISessionEvictionPolicy {
public:
    const char* name() const override { return "lru"; }
    SessionEvictionPolicy id() const override { return SessionEvictionPolicy::LRU; }
    uint64_t eviction_score(const SessionEvictionKeyInput& in) const override {
        return in.last_active_ms;
    }
};

inline std::unique_ptr<ISessionEvictionPolicy> make_eviction_policy(SessionEvictionPolicy p) {
    if (p == SessionEvictionPolicy::LRU) return std::make_unique<LruEvictionPolicy>();
    return std::make_unique<FifoEvictionPolicy>();
}

struct SessionActorMetrics {
    int      hot_actors             = 0;
    int      warm_actors            = 0;
    uint64_t passivations           = 0;
    uint64_t reactivations          = 0;
    uint64_t evictions              = 0;
    uint64_t discovered_tokens_held = 0;
    SessionEvictionPolicy policy    = SessionEvictionPolicy::FIFO;
};

struct PassivatedActorState {
    std::string                              session_id;
    uint64_t                                 created_seq = 0;
    uint64_t                                 last_active_ms = 0;

    // Isolated KV + DeltaNet state (moved in O(1) from CpuSlotState)
    std::vector<TieredKvLayerCache>          kv_layers;
    std::vector<float>                       dn_ssm_state;
    std::vector<float>                       dn_conv_state;
    RecurrentSnapshot                        auto_base_snap;
    std::vector<CpuMoeEngine::DnReplayStep>  dn_replay_log;
    size_t                                   dn_replay_len = 0;
    bool                                     dn_save_pending = false;
    int                                      cur_pos = 0;

    // Prefix + Persistent Discovered-Token Bank + Opaque Speculative Drafter Slot State
    std::vector<int32_t>                     synced_tokens;
    std::string                              synced_prefix_text;
    std::vector<float>                       last_logits;
    std::vector<int32_t>                     discovered_tokens;
    std::unique_ptr<ISpecSlotState>          spec_state;
};

class CpuSessionActorSupervisor {
public:
    static constexpr size_t kDefaultMaxWarmActors       = 32;
    static constexpr size_t kDefaultMaxDiscoveredTokens = 16384;

    explicit CpuSessionActorSupervisor(
        std::unique_ptr<ISessionEvictionPolicy> policy = std::make_unique<FifoEvictionPolicy>())
        : policy_(policy ? std::move(policy) : std::make_unique<FifoEvictionPolicy>()) {}

    void configure(SessionEvictionPolicy policy,
                   size_t max_warm_actors = kDefaultMaxWarmActors,
                   size_t max_discovered_tokens = kDefaultMaxDiscoveredTokens) {
        policy_                = make_eviction_policy(policy);
        max_warm_actors_       = std::max<size_t>(1, max_warm_actors);
        max_discovered_tokens_ = std::max<size_t>(256, max_discovered_tokens);
        enforce_warm_limit();
    }

    void configure(std::unique_ptr<ISessionEvictionPolicy> policy,
                   size_t max_warm_actors = kDefaultMaxWarmActors,
                   size_t max_discovered_tokens = kDefaultMaxDiscoveredTokens) {
        policy_                = policy ? std::move(policy) : std::make_unique<FifoEvictionPolicy>();
        max_warm_actors_       = std::max<size_t>(1, max_warm_actors);
        max_discovered_tokens_ = std::max<size_t>(256, max_discovered_tokens);
        enforce_warm_limit();
    }

    void set_policy(SessionEvictionPolicy policy) { policy_ = make_eviction_policy(policy); }
    void set_policy(std::unique_ptr<ISessionEvictionPolicy> policy) {
        policy_ = policy ? std::move(policy) : std::make_unique<FifoEvictionPolicy>();
    }
    SessionEvictionPolicy policy() const { return policy_->id(); }
    const char* policy_name() const { return policy_->name(); }
    size_t max_warm_actors() const { return max_warm_actors_; }
    size_t max_discovered_tokens() const { return max_discovered_tokens_; }

    uint64_t next_discovery_seq() { return ++seq_counter_; }

    template <typename SlotT>
    uint64_t eviction_score(const SlotT& s) const {
        SessionEvictionKeyInput in;
        in.created_seq       = s.created_seq;
        in.last_active_ms    = s.last_active_ms;
        in.synced_tokens     = s.synced_tokens.size();
        in.discovered_tokens = s.discovered_tokens.size();
        return policy_->eviction_score(in);
    }

    // Append newly discovered tokens to a session's persistent token bank with FIFO ring eviction
    void append_discovered_tokens(std::vector<int32_t>& bank, const int32_t* toks, size_t n) const {
        if (!toks || n == 0) return;
        if (n >= max_discovered_tokens_) {
            bank.assign(toks + (n - max_discovered_tokens_), toks + n);
            return;
        }
        if (bank.size() + n > max_discovered_tokens_) {
            const size_t drop = (bank.size() + n) - max_discovered_tokens_;
            bank.erase(bank.begin(), bank.begin() + (ptrdiff_t)drop);
        }
        bank.insert(bank.end(), toks, toks + n);
    }

    // Select an idle allocated HOT slot to shuffle out under the injected ISessionEvictionPolicy.
    // Returns slot index or -1 if no idle allocated slot exists.
    template <typename SlotT>
    int select_evict_slot(const std::vector<SlotT>& slots) const {
        int chosen = -1;
        uint64_t best_key = UINT64_MAX;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const auto& s = slots[(size_t)i];
            if (s.in_use || !s.allocated) continue;
            const uint64_t key = eviction_score(s);
            if (key < best_key) {
                best_key = key;
                chosen = i;
            }
        }
        return chosen;
    }

    // Check if `session_id` is currently parked in the WARM passivated pool
    bool has_warm_actor(const std::string& session_id) const {
        if (session_id.empty()) return false;
        return warm_map_.find(session_id) != warm_map_.end();
    }

    // Passivate a detached, idle HOT slot into the WARM actor pool in O(1) (preserves all KV,
    // DeltaNet, prefix, and discovered tokens). If the slot has no session_id or no state, skips.
    template <typename SlotT>
    bool passivate_slot(SlotT& slot) {
        if (slot.session_id.empty() || !slot.allocated || slot.attached) return false;
        if (slot.synced_tokens.empty() && slot.discovered_tokens.empty() && slot.cur_pos <= 0) {
            return false;
        }

        // Remove any stale warm entry for the same session_id before inserting fresh snapshot
        erase_warm_unlocked(slot.session_id);

        PassivatedActorState snap;
        snap.session_id     = slot.session_id;
        snap.created_seq    = slot.created_seq;
        snap.last_active_ms = slot.last_active_ms;
        snap.kv_layers.swap(slot.kv_layers);
        snap.dn_ssm_state.swap(slot.dn_ssm_state);
        snap.dn_conv_state.swap(slot.dn_conv_state);
        std::swap(snap.auto_base_snap, slot.auto_base_snap);
        snap.dn_replay_log.swap(slot.dn_replay_log);
        snap.dn_replay_len   = slot.dn_replay_len;
        snap.dn_save_pending = slot.dn_save_pending;
        snap.cur_pos         = slot.cur_pos;
        snap.synced_tokens.swap(slot.synced_tokens);
        snap.synced_prefix_text.swap(slot.synced_prefix_text);
        snap.last_logits.swap(slot.last_logits);
        snap.discovered_tokens.swap(slot.discovered_tokens);
        snap.spec_state.swap(slot.spec_state);

        // Mark slot unallocated so ensure_allocated() cleanly initializes fresh storage for next actor
        slot.dn_replay_len   = 0;
        slot.dn_save_pending = false;
        slot.cur_pos         = 0;
        slot.allocated       = false;
        slot.session_id.clear();
        slot.created_seq     = 0;

        warm_order_.push_back(snap.session_id);
        warm_map_[snap.session_id] = std::move(snap);
        passivations_++;
        enforce_warm_limit();
        return true;
    }

    // O(1) reactivate a passivated WARM actor back into a detached HOT slot
    template <typename SlotT>
    bool try_reactivate_into_slot(const std::string& session_id, SlotT& slot) {
        if (session_id.empty() || slot.attached) return false;
        auto it = warm_map_.find(session_id);
        if (it == warm_map_.end()) return false;

        PassivatedActorState snap = std::move(it->second);
        erase_warm_unlocked(session_id);

        slot.kv_layers.swap(snap.kv_layers);
        slot.dn_ssm_state.swap(snap.dn_ssm_state);
        slot.dn_conv_state.swap(snap.dn_conv_state);
        std::swap(slot.auto_base_snap, snap.auto_base_snap);
        slot.dn_replay_log.swap(snap.dn_replay_log);
        slot.dn_replay_len   = snap.dn_replay_len;
        slot.dn_save_pending = snap.dn_save_pending;
        slot.cur_pos         = snap.cur_pos;
        slot.synced_tokens.swap(snap.synced_tokens);
        slot.synced_prefix_text.swap(snap.synced_prefix_text);
        slot.last_logits.swap(snap.last_logits);
        slot.discovered_tokens.swap(snap.discovered_tokens);
        slot.spec_state.swap(snap.spec_state);

        slot.session_id     = std::move(snap.session_id);
        slot.created_seq    = snap.created_seq; // Preserves original FIFO discovery order!
        slot.last_active_ms = snap.last_active_ms;
        slot.allocated      = true;
        reactivations_++;
        return true;
    }

    void clear_warm() {
        warm_map_.clear();
        warm_order_.clear();
    }

    size_t warm_count() const { return warm_map_.size(); }

    template <typename SlotT>
    SessionActorMetrics metrics(const std::vector<SlotT>& slots) const {
        SessionActorMetrics m;
        m.policy        = policy_->id();
        m.warm_actors   = (int)warm_map_.size();
        m.passivations  = passivations_;
        m.reactivations = reactivations_;
        m.evictions     = evictions_;
        for (const auto& s : slots) {
            if (s.allocated && !s.session_id.empty()) {
                m.hot_actors++;
                m.discovered_tokens_held += (uint64_t)s.discovered_tokens.size();
            }
        }
        for (const auto& kv : warm_map_) {
            m.discovered_tokens_held += (uint64_t)kv.second.discovered_tokens.size();
        }
        return m;
    }

    template <typename SlotT>
    std::string build_sessions_json(const std::vector<SlotT>& slots) const {
        auto esc = [](const std::string& in) -> std::string {
            std::string out;
            out.reserve(in.size() + 8);
            for (char c : in) {
                if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
                else if ((unsigned char)c >= 0x20) out.push_back(c);
            }
            return out;
        };
        const auto m = metrics(slots);
        std::ostringstream oss;
        oss << "{\"policy\":\"" << policy_->name()
            << "\",\"hot_actors\":" << m.hot_actors
            << ",\"warm_actors\":" << m.warm_actors
            << ",\"max_warm_actors\":" << max_warm_actors_
            << ",\"passivations\":" << m.passivations
            << ",\"reactivations\":" << m.reactivations
            << ",\"evictions\":" << m.evictions
            << ",\"discovered_tokens_held\":" << m.discovered_tokens_held
            << ",\"sessions\":[";
        bool first = true;
        for (const auto& s : slots) {
            if (!s.allocated || s.session_id.empty()) continue;
            if (!first) oss << ",";
            first = false;
            oss << "{\"session_id\":\"" << esc(s.session_id)
                << "\",\"tier\":\"HOT\",\"slot_id\":" << s.slot_id
                << ",\"in_use\":" << (s.in_use ? "true" : "false")
                << ",\"fifo_seq\":" << s.created_seq
                << ",\"synced_tokens\":" << s.synced_tokens.size()
                << ",\"discovered_tokens\":" << s.discovered_tokens.size() << "}";
        }
        for (const auto& sid : warm_order_) {
            auto it = warm_map_.find(sid);
            if (it == warm_map_.end()) continue;
            const auto& w = it->second;
            if (!first) oss << ",";
            first = false;
            oss << "{\"session_id\":\"" << esc(w.session_id)
                << "\",\"tier\":\"WARM\",\"slot_id\":-1,\"in_use\":false"
                << ",\"fifo_seq\":" << w.created_seq
                << ",\"synced_tokens\":" << w.synced_tokens.size()
                << ",\"discovered_tokens\":" << w.discovered_tokens.size() << "}";
        }
        oss << "]}";
        return oss.str();
    }

private:
    void erase_warm_unlocked(const std::string& sid) {
        if (warm_map_.erase(sid) > 0) {
            auto it = std::find(warm_order_.begin(), warm_order_.end(), sid);
            if (it != warm_order_.end()) warm_order_.erase(it);
        }
    }

    void enforce_warm_limit() {
        while (warm_map_.size() > max_warm_actors_ && !warm_order_.empty()) {
            std::string victim;
            uint64_t best_score = UINT64_MAX;
            for (const auto& sid : warm_order_) {
                auto it = warm_map_.find(sid);
                if (it != warm_map_.end()) {
                    const uint64_t sc = eviction_score(it->second);
                    if (sc < best_score) {
                        best_score = sc;
                        victim = sid;
                    }
                }
            }
            if (victim.empty()) victim = warm_order_.front();
            erase_warm_unlocked(victim);
            evictions_++;
        }
    }

    std::unique_ptr<ISessionEvictionPolicy> policy_ = std::make_unique<FifoEvictionPolicy>();
    size_t max_warm_actors_       = kDefaultMaxWarmActors;
    size_t max_discovered_tokens_ = kDefaultMaxDiscoveredTokens;
    uint64_t seq_counter_         = 0;
    uint64_t passivations_        = 0;
    uint64_t reactivations_       = 0;
    uint64_t evictions_           = 0;

    std::unordered_map<std::string, PassivatedActorState> warm_map_;
    std::deque<std::string> warm_order_;
};

} // namespace orochi::cpu_moe
