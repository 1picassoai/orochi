#pragma once
// cpu_spec_slot_state.hpp — Opaque Per-Slot Speculative Drafter State Interface (OROCHI-CPU)
//
// Level 5 header (depends only on Level 4 `cpu_kv_tier.hpp`) so `PassivatedActorState`
// (`cpu_session_actor.hpp`), `CpuSlotState` (`cpu_slot_pool.hpp`), and `ISpecDrafter`
// (`cpu_spec_drafter.hpp`) can O(1) move/swap per-slot drafter state across passivation
// & reactivation without coupling to any concrete drafter implementation (1-tap MTP,
// 3-tap EAGLE-3, external model, etc.).
//
// Pure C++17, -fno-rtti compliant.

#include "cpu_kv_tier.hpp"

namespace orochi::cpu_moe {

struct ISpecSlotState {
    virtual ~ISpecSlotState() = default;
    virtual void reset() = 0;
    virtual KvTierStats kv_stats() const { return {}; }
};

} // namespace orochi::cpu_moe
