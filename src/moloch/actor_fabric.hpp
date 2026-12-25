#ifndef OROCHI_MOLOCH_ACTOR_FABRIC_HPP
#define OROCHI_MOLOCH_ACTOR_FABRIC_HPP

// ============================================================================
// MOLOCH Virtual Actor Runtime Fabric (C++17, zero external dependencies)
//
// Provides isolated single-writer ActorCell execution locks, lazy activation
// and deactivation lifecycle management, per-turn timing/telemetry, and
// RFC 8259 JSON serialization for MOLOCH AI-on-SoC runtime observability.
// ============================================================================

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace orochi::moloch {

enum class ActorKind {
    BigBrain,
    TinyBrain,
    Compiler,
    MemoryFabric
};

inline constexpr std::size_t kActorKindCount = 4;

inline constexpr std::size_t actor_kind_index(ActorKind k) noexcept {
    switch (k) {
        case ActorKind::BigBrain:     return 0;
        case ActorKind::TinyBrain:    return 1;
        case ActorKind::Compiler:     return 2;
        case ActorKind::MemoryFabric: return 3;
    }
    return 0;
}

inline const char* actor_kind_name(ActorKind k) {
    switch (k) {
        case ActorKind::BigBrain:     return "BigBrain";
        case ActorKind::TinyBrain:    return "TinyBrain";
        case ActorKind::Compiler:     return "Compiler";
        case ActorKind::MemoryFabric: return "MemoryFabric";
    }
    return "Unknown";
}

struct ActorMessage {
    ActorKind target = ActorKind::BigBrain;
    std::string action;
    std::string detail;
};

struct ActorTrace {
    std::string actor;
    std::string action;
    std::string detail;
    double ms = 0.0;
    bool ok = true;
};

struct ActorCellState {
    ActorKind kind = ActorKind::BigBrain;
    bool active = false;
    uint64_t turns = 0;
    double total_ms = 0.0;
    std::mutex turn_mu;
};

using ActorCell = ActorCellState;

namespace detail {

inline std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char c : input) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string format_ms(double ms) {
    if (!std::isfinite(ms) || ms < 0.0) {
        ms = 0.0;
    }
    char buf[32];
    int n = std::snprintf(buf, sizeof(buf), "%.2f", ms);
    if (n <= 0) {
        return "0.0";
    }
    std::string s(buf, static_cast<std::size_t>(n));
    // Keep at least one fractional digit (e.g. 12.30 -> 12.3, 0.00 -> 0.0).
    if (s.size() >= 2 && s.back() == '0' && s[s.size() - 2] != '.') {
        s.pop_back();
    }
    return s;
}

}  // namespace detail

class ActorFabric {
public:
    static constexpr std::size_t kMaxTraceEntries = 4096;

    ActorFabric() {
        cells_[0].kind = ActorKind::BigBrain;
        cells_[1].kind = ActorKind::TinyBrain;
        cells_[2].kind = ActorKind::Compiler;
        cells_[3].kind = ActorKind::MemoryFabric;
    }

    ActorFabric(const ActorFabric&) = delete;
    ActorFabric& operator=(const ActorFabric&) = delete;

    void activate(ActorKind k) {
        auto& c = cells_[actor_kind_index(k)];
        std::lock_guard<std::mutex> lock(state_mu_);
        c.active = true;
    }

    void deactivate(ActorKind k) {
        auto& c = cells_[actor_kind_index(k)];
        std::lock_guard<std::mutex> turn_lock(c.turn_mu);
        std::lock_guard<std::mutex> state_lock(state_mu_);
        c.active = false;
    }

    bool is_active(ActorKind k) const {
        const auto& c = cells_[actor_kind_index(k)];
        std::lock_guard<std::mutex> lock(state_mu_);
        return c.active;
    }

    void record_trace(const std::string& actor,
                      const std::string& action,
                      const std::string& detail,
                      double ms,
                      bool ok = true) {
        const double safe_ms = (std::isfinite(ms) && ms >= 0.0) ? ms : 0.0;
        std::lock_guard<std::mutex> lock(trace_mu_);
        if (traces_.size() >= kMaxTraceEntries) {
            traces_.erase(traces_.begin());
        }
        traces_.push_back(ActorTrace{actor, action, detail, safe_ms, ok});
    }

    void clear_trace() {
        std::lock_guard<std::mutex> lock(trace_mu_);
        traces_.clear();
    }

    std::vector<ActorTrace> snapshot_trace() const {
        std::lock_guard<std::mutex> lock(trace_mu_);
        return traces_;
    }

    template <typename Fn>
    auto dispatch_turn(ActorKind k,
                       const std::string& action,
                       const std::string& detail,
                       Fn&& fn)
        -> std::invoke_result_t<Fn&&> {
        using ReturnT = std::invoke_result_t<Fn&&>;
        auto& c = cells_[actor_kind_index(k)];

        // Isolated single-writer turn lock for this ActorCell only.
        std::lock_guard<std::mutex> turn_lock(c.turn_mu);
        {
            std::lock_guard<std::mutex> state_lock(state_mu_);
            c.active = true;
        }

        const auto t0 = std::chrono::steady_clock::now();
        if constexpr (std::is_void_v<ReturnT>) {
            try {
                std::forward<Fn>(fn)();
            } catch (...) {
                const double elapsed_ms = elapsed_since_ms(t0);
                commit_turn_metrics(c, elapsed_ms);
                record_trace(actor_kind_name(k), action, detail, elapsed_ms, false);
                throw;
            }
            const double elapsed_ms = elapsed_since_ms(t0);
            commit_turn_metrics(c, elapsed_ms);
            record_trace(actor_kind_name(k), action, detail, elapsed_ms, true);
        } else {
            try {
                ReturnT result = std::forward<Fn>(fn)();
                const double elapsed_ms = elapsed_since_ms(t0);
                commit_turn_metrics(c, elapsed_ms);
                record_trace(actor_kind_name(k), action, detail, elapsed_ms, true);
                return result;
            } catch (...) {
                const double elapsed_ms = elapsed_since_ms(t0);
                commit_turn_metrics(c, elapsed_ms);
                record_trace(actor_kind_name(k), action, detail, elapsed_ms, false);
                throw;
            }
        }
    }

    template <typename Fn>
    auto dispatch_turn(const ActorMessage& msg, Fn&& fn)
        -> std::invoke_result_t<Fn&&> {
        return dispatch_turn(msg.target, msg.action, msg.detail, std::forward<Fn>(fn));
    }

    std::string trace_json() const {
        const std::vector<ActorTrace> snap = snapshot_trace();
        std::string out;
        out.reserve(snap.size() * 96 + 2);
        out.push_back('[');
        for (std::size_t i = 0; i < snap.size(); ++i) {
            if (i > 0) {
                out.push_back(',');
            }
            const auto& t = snap[i];
            out += "{\"actor\":\"";
            out += detail::json_escape(t.actor);
            out += "\",\"action\":\"";
            out += detail::json_escape(t.action);
            out += "\",\"detail\":\"";
            out += detail::json_escape(t.detail);
            out += "\",\"ms\":";
            out += detail::format_ms(t.ms);
            out += ",\"ok\":";
            out += t.ok ? "true" : "false";
            out.push_back('}');
        }
        out.push_back(']');
        return out;
    }

    std::string status_json() const {
        struct CellSnapshot {
            ActorKind kind;
            bool active;
            uint64_t turns;
            double total_ms;
        };
        std::array<CellSnapshot, kActorKindCount> snap{};
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            for (std::size_t i = 0; i < kActorKindCount; ++i) {
                snap[i] = CellSnapshot{
                    cells_[i].kind,
                    cells_[i].active,
                    cells_[i].turns,
                    cells_[i].total_ms
                };
            }
        }

        std::string out;
        out.reserve(256);
        out.push_back('{');
        for (std::size_t i = 0; i < kActorKindCount; ++i) {
            if (i > 0) {
                out.push_back(',');
            }
            out.push_back('"');
            out += actor_kind_name(snap[i].kind);
            out += "\":{\"active\":";
            out += snap[i].active ? "true" : "false";
            out += ",\"turns\":";
            out += std::to_string(snap[i].turns);
            out += ",\"total_ms\":";
            out += detail::format_ms(snap[i].total_ms);
            out.push_back('}');
        }
        out.push_back('}');
        return out;
    }

private:
    static double elapsed_since_ms(std::chrono::steady_clock::time_point t0) noexcept {
        const auto dt = std::chrono::steady_clock::now() - t0;
        return std::chrono::duration<double, std::milli>(dt).count();
    }

    void commit_turn_metrics(ActorCellState& c, double elapsed_ms) {
        const double safe_ms = (std::isfinite(elapsed_ms) && elapsed_ms >= 0.0) ? elapsed_ms : 0.0;
        std::lock_guard<std::mutex> state_lock(state_mu_);
        c.turns += 1;
        c.total_ms += safe_ms;
    }

    std::array<ActorCellState, kActorKindCount> cells_;
    mutable std::mutex state_mu_;
    mutable std::mutex trace_mu_;
    std::vector<ActorTrace> traces_;
};

}  // namespace orochi::moloch

#endif  // OROCHI_MOLOCH_ACTOR_FABRIC_HPP
