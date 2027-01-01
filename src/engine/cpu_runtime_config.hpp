#pragma once
// cpu_runtime_config.hpp — Centralized Runtime Configuration & Single Env-Var Boundary (OROCHI-CPU)
//
// Architectural Rule 5:
//   `CpuRuntimeConfig::from_env()` is the ONLY place in OROCHI-CPU (`src/engine/`, `src/server/`,
//   `src/run_cpu_moe.cpp`) permitted to call `std::getenv()`. All configuration flows top-down via
//   Dependency Injection from the composition root (`run_cpu_moe.cpp`) or test harnesses.
//
// Level 0 header: zero engine includes, pure C++17, -fno-rtti compliant.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace orochi::cpu_moe {

// ============================================================================
// Load-Time Dense Weight Repacking Policy
// ============================================================================
enum class CpuPackPolicy : uint8_t {
    NONE       = 0, // Keep raw GGUF mmap untouched
    BALANCED   = 1, // Attention/DeltaNet -> Q4_K (fallback Q4_0 if K%256!=0);
                    // Shared MLP / PLE / lm_head -> Q4_0 (or Q4_K via config);
                    // Norms, routers, ssm_alpha/beta/conv1d, <=5-bit MoE untouched!
    AGGRESSIVE = 2, // All eligible >=6-bit dense matrices -> Q4_0 (fastest AVX-512 VNNI loop!)
    HIGH_PREC  = 3, // All eligible >=6-bit dense matrices -> Q4_K (fallback Q4_0 if K%256!=0)
    SMART_Q4K  = 4, // Universal lossless-tier Q4_K-only compaction: strictly Q4_K (NEVER Q4_0!),
                    // NEVER touches lm_head/w_k/w_v/routers/norms/MoE; compacts only oversized
                    // >=8.5bpw (Q8_0/F16/BF16/F32) or >=16M-elem Q6_K dense projections!
};

static inline const char* pack_policy_name(CpuPackPolicy p) {
    switch (p) {
        case CpuPackPolicy::NONE:       return "none";
        case CpuPackPolicy::BALANCED:   return "balanced";
        case CpuPackPolicy::AGGRESSIVE: return "aggressive";
        case CpuPackPolicy::HIGH_PREC:  return "high_prec";
        case CpuPackPolicy::SMART_Q4K:  return "smart";
        default:                        return "unknown";
    }
}

static inline CpuPackPolicy parse_pack_policy(const char* s,
                                              CpuPackPolicy fallback = CpuPackPolicy::BALANCED) {
    if (!s || !*s) return fallback;
    std::string v(s);
    for (char& c : v) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (v == "0" || v == "none" || v == "off" || v == "false" || v == "disabled")
        return CpuPackPolicy::NONE;
    if (v == "1" || v == "balanced" || v == "default" || v == "auto" || v == "on" || v == "true")
        return CpuPackPolicy::BALANCED;
    if (v == "2" || v == "aggressive" || v == "fast" || v == "q4_0" || v == "q40")
        return CpuPackPolicy::AGGRESSIVE;
    if (v == "3" || v == "high" || v == "high_prec" || v == "q4_k" || v == "q4k")
        return CpuPackPolicy::HIGH_PREC;
    if (v == "4" || v == "smart" || v == "smart_q4k" || v == "safe")
        return CpuPackPolicy::SMART_Q4K;
    return fallback;
}

// ============================================================================
// Speculative Decoding Tuning Parameters
// ============================================================================
struct SpeculativeTuning {
    bool  dynamic_k              = true;
    int   draft_k_max            = 0;     // <= 0 => auto (dynamic_k ? max(base_k, 8) : base_k)
    float conf_stop              = 0.58f;
    float conf_extend            = 0.88f;
    int   prefer_ngram_match_len = 4;     // Universal 4-gram exact match triggers free N-gram burst
};

// ============================================================================
// Centralized Runtime Configuration (Injected Top-Down via DI)
// ============================================================================
struct CpuRuntimeConfig {
    int               n_threads                 = 0;      // 0 = hardware default
    int               max_ctx                   = 262144;
    int               max_slots                 = 4;
    bool              max_slots_from_env        = false;

    CpuPackPolicy     pack_policy               = CpuPackPolicy::NONE;
    CpuPackPolicy     spec_head_pack_policy     = CpuPackPolicy::HIGH_PREC;
    std::string       spec_head_path;                     // OROCHI_SPEC_HEAD_PATH or legacy OROCHI_MTP_PATH

    bool              kv_use_q8                 = true;   // OROCHI_KV_Q8 (default ON)
    bool              cruise_enabled            = true;   // OROCHI_CRUISE (default ON > 8,192 tok)
    int               cruise_threshold_tokens   = 8192;   // OROCHI_CRUISE_TOKENS (100% exact full attn up to 8K)
    int               cruise_recent_tokens      = 4096;   // OROCHI_CRUISE_RECENT (4K exact recent tail)
    int               cruise_top_pages          = 24;     // OROCHI_CRUISE_TOP_PAGES
    int               prefill_chunk             = 0;      // OROCHI_PF_CHUNK (0 = auto)

    bool              spec_enabled              = true;
    int               draft_k                   = 5;
    bool              draft_k_explicit          = false;  // true if --draft-k was explicitly passed
    int               spec_head_max_k           = 5;      // OROCHI_MTP_K
    int               multi_spec_k              = -1;     // OROCHI_MULTI_SPEC_K (-1=auto, 0=off, 1..4=explicit)
    bool              spec_head_max_k_from_env  = false;
    bool              draft_k_max_from_env      = false;
    bool              prefer_ngram_from_env     = false;
    bool              spec_use_shortlist        = true;   // OROCHI_MTP_SHORTLIST
    SpeculativeTuning spec_tuning{};

    // Universal geometry-based heavy sparse-MoE detector (zero model names!).
    // When E >= 64, active top_k >= 4, and per-expert FFN width I >= 1024, each extra
    // speculative token activates ~4 new multi-MB experts/layer (~1.5+ GB DDR5), so
    // K=2 (B=3) maximizes sustained tok/s over K=4..8.
    static bool is_heavy_sparse_moe(int n_expert, int n_expert_used, int n_ff_exp) {
        return (n_expert >= 64 && n_expert_used >= 4 && n_ff_exp >= 1024);
    }

    std::string       draft_lm_head_quant       = "q4_0"; // OROCHI_DRAFT_LM_QUANT
    std::string       numa_local;                         // OROCHI_NUMA_LOCAL ("0"|"1"|"auto"|empty)
    bool              repack_4row               = false;  // OROCHI_CPU_REPACK
    bool              profile_enabled           = false;  // OROCHI_PROFILE

    int               eviction_policy           = 0;      // 0 = FIFO, 1 = LRU (OROCHI_EVICTION_POLICY)
    size_t            max_warm_actors           = 32;     // OROCHI_MAX_WARM_ACTORS

    bool              verify_code               = false;  // OROCHI_CPU_VERIFY / --verify (server & CLI default)
    bool              verify_disabled           = false;  // --no-verify (injects NullCodeVerifier)
    int               verify_max_patches        = 0;      // OROCHI_VERIFY_MAX_PATCHES (0=instant dial-back verify, 1..8=auto-patch)
    float             verify_retry_temp         = 0.25f;  // OROCHI_VERIFY_RETRY_TEMP

    static bool parse_bool_str(const char* env, bool default_val) {
        if (!env || env[0] == '\0') return default_val;
        if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') return false;
        if ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'f' || env[1] == 'F')) return false;
        return true;
    }

    // THE single environment-variable parser for OROCHI-CPU.
    static CpuRuntimeConfig from_env() {
        CpuRuntimeConfig c;

        if (const char* env_s = std::getenv("OROCHI_CPU_SLOTS"); env_s && env_s[0]) {
            c.max_slots = std::clamp(std::atoi(env_s), 1, 16);
            c.max_slots_from_env = true;
        } else if (const char* env_s2 = std::getenv("OROCHI_SLOTS"); env_s2 && env_s2[0]) {
            c.max_slots = std::clamp(std::atoi(env_s2), 1, 16);
            c.max_slots_from_env = true;
        }

        if (const char* p = std::getenv("OROCHI_CPU_PACK"); p && p[0]) {
            c.pack_policy = parse_pack_policy(p, CpuPackPolicy::NONE);
        }

        if (const char* mpe = std::getenv("OROCHI_MTP_PACK"); mpe && mpe[0]) {
            c.spec_head_pack_policy = parse_pack_policy(mpe, CpuPackPolicy::HIGH_PREC);
        }

        if (const char* sp = std::getenv("OROCHI_SPEC_HEAD_PATH"); sp && sp[0]) {
            c.spec_head_path = sp;
        } else if (const char* mp = std::getenv("OROCHI_MTP_PATH"); mp && mp[0]) {
            c.spec_head_path = mp;
        }

        c.kv_use_q8 = parse_bool_str(std::getenv("OROCHI_KV_Q8"), true);
        c.cruise_enabled = parse_bool_str(std::getenv("OROCHI_CRUISE"), true);
        if (const char* ct = std::getenv("OROCHI_CRUISE_TOKENS"); ct && std::atoi(ct) > 0) {
            c.cruise_threshold_tokens = std::clamp(std::atoi(ct), 128, 262144);
        }
        if (const char* cr = std::getenv("OROCHI_CRUISE_RECENT"); cr && std::atoi(cr) > 0) {
            c.cruise_recent_tokens = std::clamp(std::atoi(cr), 128, 65536);
        }
        if (const char* cp = std::getenv("OROCHI_CRUISE_TOP_PAGES"); cp && std::atoi(cp) > 0) {
            c.cruise_top_pages = std::clamp(std::atoi(cp), 1, 64);
        }

        if (const char* pfc = std::getenv("OROCHI_PF_CHUNK"); pfc && std::atoi(pfc) > 0) {
            c.prefill_chunk = std::clamp(std::atoi(pfc), 1, 128);
        }

        if (const char* mk = std::getenv("OROCHI_MTP_K"); mk && std::atoi(mk) > 0) {
            c.spec_head_max_k = std::clamp(std::atoi(mk), 1, 8);
            c.spec_head_max_k_from_env = true;
        }
        if (const char* msk = std::getenv("OROCHI_MULTI_SPEC_K"); msk && msk[0]) {
            const int v = std::atoi(msk);
            c.multi_spec_k = (v < 0) ? -1 : std::clamp(v, 0, 4);
        }

        if (const char* sl = std::getenv("OROCHI_MTP_SHORTLIST"); sl && sl[0]) {
            c.spec_use_shortlist = (std::atoi(sl) != 0);
        }

        if (const char* dk = std::getenv("OROCHI_DYNAMIC_K"); dk && std::atoi(dk) == 0) {
            c.spec_tuning.dynamic_k = false;
        }
        if (const char* km = std::getenv("OROCHI_DRAFT_K_MAX"); km && std::atoi(km) > 0) {
            c.spec_tuning.draft_k_max = std::clamp(std::atoi(km), 1, 8);
            c.draft_k_max_from_env = true;
        }
        if (const char* cs = std::getenv("OROCHI_CONF_STOP"); cs && cs[0]) {
            c.spec_tuning.conf_stop = std::strtof(cs, nullptr);
        }
        if (const char* ce = std::getenv("OROCHI_CONF_EXTEND"); ce && ce[0]) {
            c.spec_tuning.conf_extend = std::strtof(ce, nullptr);
        }
        if (const char* ngp = std::getenv("OROCHI_NGRAM_PREFER"); ngp && ngp[0]) {
            c.spec_tuning.prefer_ngram_match_len = std::max(0, std::atoi(ngp));
            c.prefer_ngram_from_env = true;
        }

        if (const char* dlmq = std::getenv("OROCHI_DRAFT_LM_QUANT"); dlmq && dlmq[0]) {
            c.draft_lm_head_quant = dlmq;
        }
        if (const char* nl = std::getenv("OROCHI_NUMA_LOCAL"); nl && nl[0]) {
            c.numa_local = nl;
        }

        if (const char* rp = std::getenv("OROCHI_CPU_REPACK"); rp && std::atoi(rp) != 0) {
            c.repack_4row = true;
        }

        if (const char* pe = std::getenv("OROCHI_PROFILE"); pe && std::atoi(pe) != 0) {
            c.profile_enabled = true;
        }

        if (const char* ep = std::getenv("OROCHI_EVICTION_POLICY"); ep && ep[0]) {
            std::string ev(ep);
            for (char& ch : ev) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            c.eviction_policy = (ev == "lru" || ev == "1") ? 1 : 0;
        }

        if (const char* mw = std::getenv("OROCHI_MAX_WARM_ACTORS"); mw && std::atoi(mw) > 0) {
            c.max_warm_actors = static_cast<size_t>(std::clamp(std::atoi(mw), 1, 256));
        }

        if (const char* vc = std::getenv("OROCHI_CPU_VERIFY"); vc && vc[0]) {
            c.verify_code = parse_bool_str(vc, false);
        }

        if (const char* vmp = std::getenv("OROCHI_CPU_VERIFY_MAX_PATCHES"); vmp && vmp[0]) {
            c.verify_max_patches = std::clamp(std::atoi(vmp), 0, 8);
        } else if (const char* vmp2 = std::getenv("OROCHI_VERIFY_MAX_PATCHES"); vmp2 && vmp2[0]) {
            c.verify_max_patches = std::clamp(std::atoi(vmp2), 0, 8);
        }

        if (const char* vrt = std::getenv("OROCHI_VERIFY_RETRY_TEMP"); vrt && vrt[0]) {
            c.verify_retry_temp = std::clamp(std::strtof(vrt, nullptr), 0.0f, 1.5f);
        }

        return c;
    }
};

} // namespace orochi::cpu_moe
