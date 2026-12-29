#pragma once
// vram_budget.hpp — Pure C++17 VRAM reserve clamping, Windows WDDM safety pad, and large-vocab GPU LM planner helpers
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace orochi {

static inline bool env_flag_enabled(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::atoi(v) != 0;
}

static inline double resolve_vram_reserve_gb(double cli_reserve_gb) {
    if (std::isfinite(cli_reserve_gb) && cli_reserve_gb > 0.0) {
        return cli_reserve_gb;
    }
    if (const char* env = std::getenv("OROCHI_VRAM_RESERVE_GB")) {
        if (*env) {
            char* endp = nullptr;
            double v = std::strtod(env, &endp);
            if (endp != env && std::isfinite(v) && v > 0.0) {
                return v;
            }
        }
    }
    return 0.0;
}

// Subtract user/env VRAM reserve from usable VRAM ceiling cleanly without uint64 underflow.
static inline uint64_t apply_vram_reserve_bytes(
    uint64_t ceiling_bytes,
    uint64_t reserve_bytes,
    uint64_t min_floor_bytes = 512ULL * 1048576ULL) {
    if (reserve_bytes == 0ULL || ceiling_bytes == 0ULL) return ceiling_bytes;
    const uint64_t floor_b = std::min<uint64_t>(ceiling_bytes, min_floor_bytes);
    if (ceiling_bytes <= reserve_bytes || (ceiling_bytes - reserve_bytes) < floor_b) {
        return floor_b;
    }
    return ceiling_bytes - reserve_bytes;
}

// Default Dual-Brain VRAM safety pad (MiB): raises Windows WDDM headroom on <= 10 GiB cards when
// --vram-reserve / OROCHI_VRAM_RESERVE_GB is not explicitly set so desktop WDDM never spills slabs over PCIe.
static inline uint64_t default_vram_pad_mb(
    uint64_t vram_bytes,
    bool has_explicit_reserve,
    bool is_windows) {
    if (vram_bytes <= 10ULL * 1073741824ULL) {
        return (is_windows && !has_explicit_reserve) ? 640ULL : 480ULL;
    }
    return 380ULL;
}

// Default base weight-budget reserve (MiB) for initial GGUF/safetensors slab allocation.
static inline uint64_t default_base_reserve_mb(
    uint64_t vram_bytes,
    bool has_explicit_reserve,
    bool is_windows) {
    if (is_windows && !has_explicit_reserve && vram_bytes <= 10ULL * 1073741824ULL) {
        return 500ULL;
    }
    return 340ULL;
}

// Guard against noisy 2-bit S2 GPU LM head on huge-vocab reasoning models (>= 180K vocab such as
// Muse Glimmer 202k / Gemma3 256k), without affecting <= 152K vocab models (Qwen2.5 / DeepSeek-R1-8B).
static inline bool is_large_vocab_lm_guard(int vocab_size, bool force_lm_s2) {
    return (vocab_size >= 180000) && !force_lm_s2;
}

// Extra headroom added to 4-bit S4 GPU LM reservation in Dual-Brain planner so post-slab free VRAM
// reliably satisfies the 4-bit S4 upload threshold on both 8 GB and 16 GB cards.
static inline uint64_t calc_lm_s4_reserve_bytes(
    uint64_t lm_s4_tot_bytes,
    uint64_t vram_pad_mb) {
    if (lm_s4_tot_bytes == 0ULL) return 0ULL;
    const uint64_t extra_mb = (vram_pad_mb < 480ULL) ? (540ULL - vram_pad_mb) : 64ULL;
    return lm_s4_tot_bytes + extra_mb * 1048576ULL;
}

} // namespace orochi
