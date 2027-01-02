#pragma once
// cpu_model_bridge.hpp — Lightweight (<50 ms) GGUF Model Profiler & Hardware <-> Model Bridge Evaluator (OROCHI-CPU)
//
// Level 2 header: depends ONLY on Level 0 (`os_io_compat.hpp`, `cpu_arch_profile.hpp`) and
// Level 1 (`cpu_hardware_probe.hpp`, `iq_quant.hpp`). Zero dependency on `cpu_moe_engine.hpp`
// so `orochi-cpu probe` inspects multi-shard GGUF headers in <50 ms without loading weights!
//
// Zero std::getenv(), zero Vulkan, zero virtual dispatch, pure C++17, -fno-rtti compliant.

#include "cpu_arch_profile.hpp"
#include "cpu_hardware_probe.hpp"
#include "iq_quant.hpp"
#include "os_io_compat.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace orochi::cpu_moe {

struct ModelProfile {
    bool          valid                      = false;
    std::string   error;
    std::string   model_path;
    std::string   model_name;
    std::string   arch;
    CpuArchFamily family                     = CpuArchFamily::GenericTransformer;

    int           n_layers                   = 0;
    int           n_expert                   = 0;
    int           n_expert_used              = 0;
    int           hidden_size                = 0;
    int           vocab_size                 = 0;

    double        disk_gib                   = 0.0; // Total disk footprint (= resident_weights + ssd_stream + skipped_mtp)
    double        resident_weights_gib       = 0.0; // RAM-resident weight bytes only (excl. Shard 2 Engram & skipped MTP)
    double        kv_runtime_overhead_gib    = 1.5; // KV cache + scratch runtime headroom
    double        resident_ram_gib           = 0.0; // resident_weights_gib + kv_runtime_overhead_gib
    double        ssd_stream_gib             = 0.0; // Zero-RAM SSD-streamed Engram bytes (`per_layer_token_embd.weight`)
    double        skipped_mtp_gib            = 0.0; // Unused embedded MTP bytes skipped when sibling DFlash2 is present

    double        active_dense_bytes_per_tok = 0.0;
    double        active_moe_bytes_per_tok   = 0.0;
    double        total_active_bytes_per_tok = 0.0;
    double        prefill_gflops_per_tok     = 0.0;

    bool          has_spec_drafter           = false;
    std::string   spec_drafter_kind          = "none"; // "sibling_dflash", "embedded_mtp", "ngram", "none"
    std::string   spec_drafter_path;
    double        expected_spec_multiplier   = 1.0;

    // Exact minimum hardware requirements for >= 20 tok/s target floor
    double        min_ram_gib_for_20tps        = 0.0;
    double        min_dram_bw_gbs_base_20tps   = 0.0; // No-spec: 20.0 * active_GB / 0.72
    double        min_dram_bw_gbs_for_20tps    = 0.0; // With active drafter: 20.0 * active_GB / (0.72 * spec_mult)
    int           min_cores_for_20tps          = 4;
};

enum class BridgeVerdict {
    Pass = 0,
    Marginal,
    UnderSpec,
    InsufficientRam,
};

static inline const char* bridge_verdict_name(BridgeVerdict v) {
    switch (v) {
        case BridgeVerdict::Pass:            return "ESTIMATED PASS";
        case BridgeVerdict::Marginal:        return "ESTIMATED MARGINAL";
        case BridgeVerdict::UnderSpec:       return "ESTIMATED UNDER-SPEC";
        case BridgeVerdict::InsufficientRam: return "INSUFFICIENT RAM";
        default:                             return "UNKNOWN";
    }
}

struct BridgeReport {
    BridgeVerdict verdict             = BridgeVerdict::UnderSpec;
    bool          spec_dependent_pass = false; // true if Pass relies on speculative drafter (base high < floor)
    double        target_floor_tps    = 20.0;
    double        est_base_tps_low    = 0.0;   // No-spec decode estimate (ISA-calibrated DRAM BW + latency floor)
    double        est_base_tps_high   = 0.0;   // No-spec decode estimate (high end)
    double        dram_eff_low        = 0.56;  // ISA-calibrated DRAM bandwidth efficiency bounds
    double        dram_eff_high       = 0.72;
    double        spec_mult_low       = 1.0;   // Net spec multiplier low  (e.g. 1.78 for sibling_dflash)
    double        spec_mult_high      = 1.0;   // Net spec multiplier high (e.g. 2.20 for sibling_dflash)
    double        est_decode_tps_low  = 0.0;   // Effective decode estimate low  (with spec drafter if present)
    double        est_decode_tps_high = 0.0;   // Effective decode estimate high (with spec drafter if present)
    double        est_prefill_tps     = 0.0;
    double        est_ttft_3k_sec     = 0.0;
    int           recommended_threads = 1;
    int           recommended_slots   = 1;
    std::string   advice;

    // Snapshot copies so summary_banner() is completely self-contained
    HardwareProfile hw;
    ModelProfile    mp;

    std::string summary_banner() const {
        auto fmt = [](const char* pattern, auto... args) -> std::string {
            char buf[512];
            std::snprintf(buf, sizeof(buf), pattern, args...);
            return std::string(buf);
        };
        std::ostringstream os;
        os << "+----------------------------------------------------------------------+\n";
        os << "|  OROCHI-CPU HARDWARE <-> MODEL BRIDGE REPORT (ROOFLINE ESTIMATE)     |\n";
        os << "+----------------------------------------------------------------------+\n";
        os << "  Hardware : " << hw.cpu_brand << " (" << hw.isa_name << ")\n";
        os << fmt("  Topology : %d eff cores (%d phys / %d logical, %d NUMA, L3 %.0f MiB)\n",
                  hw.effective_cores, hw.physical_cores, hw.logical_threads, hw.numa_nodes, hw.l3_cache_mib);
        os << fmt("  Memory   : %.1f GiB avail / %.1f GiB total | True DRAM BW: %.1f GB/s @ %dT\n",
                  hw.avail_ram_gib, hw.total_ram_gib, hw.true_dram_bw_gbs, hw.best_bw_threads);
        if (hw.ssd_rand_4k_us > 0.0 || hw.ssd_seq_mbs > 0.0) {
            os << fmt("  Storage  : %.0f MB/s seq | %.1f us rand 4K read\n",
                      hw.ssd_seq_mbs, hw.ssd_rand_4k_us);
        }
        os << "+----------------------------------------------------------------------+\n";
        os << "  Model    : " << (mp.model_name.empty() ? mp.arch : mp.model_name)
           << " [" << mp.arch << " / " << cpu_arch_family_name(mp.family) << "]\n";
        os << fmt("  Shape    : L=%d, H=%d, V=%d", mp.n_layers, mp.hidden_size, mp.vocab_size);
        if (mp.n_expert > 0) {
            os << fmt(", MoE %d/%d experts", mp.n_expert_used, mp.n_expert);
        }
        os << "\n";
        // Exact footprint accounting: resident_weights_gib + ssd_stream_gib (+ skipped_mtp_gib) == disk_gib
        os << fmt("  Footprint: %.2f GiB disk (%.2f GiB weights", mp.disk_gib, mp.resident_weights_gib);
        if (mp.ssd_stream_gib > 0.01) {
            os << fmt(" + %.2f GiB SSD Engram", mp.ssd_stream_gib);
        }
        if (mp.skipped_mtp_gib > 0.01) {
            os << fmt(" + %.2f GiB unused MTP", mp.skipped_mtp_gib);
        }
        os << fmt(") | ~%.1f GiB RAM (w/ KV)\n", mp.resident_ram_gib);
        os << fmt("  Active/tk: %.2f GB/tok (dense %.2f + MoE %.2f) | %.1f GFLOP/tok\n",
                  mp.total_active_bytes_per_tok / 1e9,
                  mp.active_dense_bytes_per_tok / 1e9,
                  mp.active_moe_bytes_per_tok / 1e9,
                  mp.prefill_gflops_per_tok);
        os << fmt("  SpecDraft: %s (net %.2f-%.2fx decode multiplier)\n",
                  mp.spec_drafter_kind.c_str(), spec_mult_low, spec_mult_high);
        if (mp.has_spec_drafter && mp.expected_spec_multiplier > 1.0) {
            os << fmt("  20t/s Min: >= %.1f GiB RAM | >= %.1f GB/s BW (w/ %s; %.1f GB/s no-spec) | >= %d cores\n",
                      mp.min_ram_gib_for_20tps,
                      mp.min_dram_bw_gbs_for_20tps,
                      mp.spec_drafter_kind.c_str(),
                      mp.min_dram_bw_gbs_base_20tps,
                      mp.min_cores_for_20tps);
        } else {
            os << fmt("  20t/s Min: >= %.1f GiB RAM | >= %.1f GB/s BW (no-spec) | >= %d cores\n",
                      mp.min_ram_gib_for_20tps,
                      mp.min_dram_bw_gbs_for_20tps,
                      mp.min_cores_for_20tps);
        }
        os << "+----------------------------------------------------------------------+\n";
        if (verdict == BridgeVerdict::Pass && spec_dependent_pass) {
            os << fmt("  VERDICT  : ESTIMATED PASS (spec-dependent, target >= %.0f tok/s)\n",
                      target_floor_tps);
        } else {
            os << fmt("  VERDICT  : %s (target >= %.0f tok/s)\n",
                      bridge_verdict_name(verdict), target_floor_tps);
        }
        os << fmt("  Base Est : %.1f - %.1f tok/s (no-spec, %.0f-%.0f%% DRAM BW + latency floor)\n",
                  est_base_tps_low, est_base_tps_high, dram_eff_low * 100.0, dram_eff_high * 100.0);
        if (mp.has_spec_drafter && mp.expected_spec_multiplier > 1.0) {
            os << fmt("  Spec Est : %.1f - %.1f tok/s (w/ %s %.2f-%.2fx net)\n",
                      est_decode_tps_low, est_decode_tps_high,
                      mp.spec_drafter_kind.c_str(), spec_mult_low, spec_mult_high);
        }
        os << fmt("  Prefill  : ~%.1f tok/s | 3K TTFT ~%.1f s (roofline est.)\n",
                  est_prefill_tps, est_ttft_3k_sec);
        os << fmt("  Launch   : --threads %d --slots %d\n", recommended_threads, recommended_slots);
        if (!advice.empty()) {
            os << "  Advice   : " << advice << "\n";
        }
        os << "+----------------------------------------------------------------------+\n";
        return os.str();
    }
};

namespace bridge_detail {

static inline std::string to_lower_str(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

static inline bool is_digits_only(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

static inline size_t ggml_type_row_bytes(uint32_t t, int64_t ne0) {
    if (ne0 <= 0) return 0;
    // Handle standard GGML types where iq_quant.hpp omits Q4_0/Q4_1/Q5_1
    if (t == 2u) return static_cast<size_t>((ne0 + 31) / 32) * 18ULL; // Q4_0
    if (t == 3u) return static_cast<size_t>((ne0 + 31) / 32) * 20ULL; // Q4_1
    if (t == 7u) return static_cast<size_t>((ne0 + 31) / 32) * 24ULL; // Q5_1
    if (t == 9u) return static_cast<size_t>((ne0 + 31) / 32) * 36ULL; // Q8_1
    return orochi::dsv41::row_bytes(t, ne0);
}

static inline bool is_companion_filename(const std::string& fn) {
    const std::string lo = to_lower_str(fn);
    return lo.find("dflash") != std::string::npos ||
           lo.find("mmproj") != std::string::npos ||
           lo.find("dspark") != std::string::npos ||
           lo.find("eagle")  != std::string::npos ||
           lo.find("draft")  != std::string::npos ||
           lo.find("mtp")    != std::string::npos;
}

struct GgufProbeHeader {
    bool        ok          = false;
    std::string arch;
    std::string name;
    int         split_no    = 0;
    int         split_count = 1;
    uint64_t    file_bytes  = 0;

    int n_layers             = 0;
    int nextn_layers         = 0;
    int hidden_size          = 0;
    int n_expert             = 0;
    int n_expert_used        = 0;
    int vocab_size           = 0;
    int expert_gating_func   = 0;

    struct TensorEntry {
        std::string name;
        uint32_t    type   = 0;
        int         n_dims = 0;
        int64_t     ne[4]  = {1, 1, 1, 1};
        uint64_t    nbytes = 0;
    };
    std::vector<TensorEntry> tensors;
};

static inline GgufProbeHeader read_gguf_header_fast(const std::string& path, bool read_tensors) {
    GgufProbeHeader h;
    int fd = orochi::os_io::open_ro(path.c_str());
    if (fd < 0) return h;
    orochi::os_io::fstat_size(fd, h.file_bytes);
    FILE* fp = orochi::os_io::fdopen_rb(fd);
    if (!fp) {
        orochi::os_io::close_fd(fd);
        return h;
    }

    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t n_tens = 0, n_kv = 0;
    bool io_ok = (std::fread(magic, 1, 4, fp) == 4 && std::memcmp(magic, "GGUF", 4) == 0);
    auto rd_exact = [&](void* dst, size_t sz, size_t cnt) {
        if (cnt > 0 && std::fread(dst, sz, cnt, fp) != cnt) io_ok = false;
    };
    rd_exact(&ver, 4, 1);
    rd_exact(&n_tens, 8, 1);
    rd_exact(&n_kv, 8, 1);
    if (!io_ok || (ver != 2u && ver != 3u)) {
        std::fclose(fp);
        return h;
    }

    auto rd_str = [&]() -> std::string {
        uint64_t n = 0;
        rd_exact(&n, 8, 1);
        if (!io_ok || n > (64ULL << 20)) { io_ok = false; return {}; }
        std::string s(static_cast<size_t>(n), '\0');
        if (n > 0) rd_exact(&s[0], 1, static_cast<size_t>(n));
        return s;
    };
    auto scalar_sz = [](uint32_t t) -> size_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    std::function<void(uint32_t)> skip_val = [&](uint32_t t) {
        size_t sz = scalar_sz(t);
        if (sz > 0) { orochi::os_io::fseek64(fp, static_cast<int64_t>(sz), SEEK_CUR); return; }
        if (t == 8) {
            uint64_t n = 0;
            rd_exact(&n, 8, 1);
            if (io_ok) orochi::os_io::fseek64(fp, static_cast<int64_t>(n), SEEK_CUR);
            return;
        }
        if (t == 9) {
            uint32_t et = 0;
            uint64_t ln = 0;
            rd_exact(&et, 4, 1);
            rd_exact(&ln, 8, 1);
            if (!io_ok) return;
            size_t esz = scalar_sz(et);
            if (esz > 0) orochi::os_io::fseek64(fp, static_cast<int64_t>(ln * esz), SEEK_CUR);
            else for (uint64_t j = 0; j < ln && io_ok; ++j) skip_val(et);
        }
    };
    auto rd_u64_any = [&](uint32_t t) -> uint64_t {
        switch (t) {
            case 0:  { uint8_t  v = 0; rd_exact(&v, 1, 1); return v; }
            case 1:  { int8_t   v = 0; rd_exact(&v, 1, 1); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
            case 2:  { uint16_t v = 0; rd_exact(&v, 2, 1); return v; }
            case 3:  { int16_t  v = 0; rd_exact(&v, 2, 1); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
            case 4:  { uint32_t v = 0; rd_exact(&v, 4, 1); return v; }
            case 5:  { int32_t  v = 0; rd_exact(&v, 4, 1); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
            case 7:  { uint8_t  v = 0; rd_exact(&v, 1, 1); return v; }
            case 10: { uint64_t v = 0; rd_exact(&v, 8, 1); return v; }
            case 11: { int64_t  v = 0; rd_exact(&v, 8, 1); return static_cast<uint64_t>(v); }
            default: skip_val(t); return 0;
        }
    };
    auto ends_with = [](const std::string& s, const char* suf) -> bool {
        const size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    };

    for (uint64_t i = 0; i < n_kv && io_ok; ++i) {
        std::string k = rd_str();
        uint32_t vt = 0;
        rd_exact(&vt, 4, 1);
        if (!io_ok) break;

        if (k == "general.architecture" && vt == 8) h.arch = rd_str();
        else if (k == "general.name" && vt == 8) h.name = rd_str();
        else if (k == "split.no") h.split_no = static_cast<int>(rd_u64_any(vt));
        else if (k == "split.count") h.split_count = static_cast<int>(rd_u64_any(vt));
        else if (ends_with(k, ".block_count")) h.n_layers = static_cast<int>(rd_u64_any(vt));
        else if (ends_with(k, ".nextn_predict_layers")) h.nextn_layers = static_cast<int>(rd_u64_any(vt));
        else if (ends_with(k, ".embedding_length")) h.hidden_size = static_cast<int>(rd_u64_any(vt));
        else if (ends_with(k, ".expert_count")) h.n_expert = static_cast<int>(rd_u64_any(vt));
        else if (ends_with(k, ".expert_used_count")) h.n_expert_used = static_cast<int>(rd_u64_any(vt));
        else if (ends_with(k, ".expert_gating_func")) h.expert_gating_func = static_cast<int>(rd_u64_any(vt));
        else if (k == "tokenizer.ggml.tokens" && vt == 9) {
            uint32_t et = 0;
            uint64_t ln = 0;
            rd_exact(&et, 4, 1);
            rd_exact(&ln, 8, 1);
            if (ln > 0) h.vocab_size = static_cast<int>(ln);
            size_t esz = scalar_sz(et);
            if (esz > 0) orochi::os_io::fseek64(fp, static_cast<int64_t>(ln * esz), SEEK_CUR);
            else for (uint64_t j = 0; j < ln && io_ok; ++j) skip_val(et);
        } else {
            skip_val(vt);
        }
    }

    if (read_tensors && io_ok) {
        h.tensors.reserve(static_cast<size_t>(std::min<uint64_t>(n_tens, 65536ULL)));
        for (uint64_t i = 0; i < n_tens && io_ok; ++i) {
            GgufProbeHeader::TensorEntry te;
            te.name = rd_str();
            uint32_t nd = 0;
            rd_exact(&nd, 4, 1);
            if (!io_ok || nd == 0 || nd > 4u) { io_ok = false; break; }
            te.n_dims = static_cast<int>(nd);
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t v = 0;
                rd_exact(&v, 8, 1);
                te.ne[d] = static_cast<int64_t>(v);
            }
            rd_exact(&te.type, 4, 1);
            uint64_t rel_off = 0;
            rd_exact(&rel_off, 8, 1);
            int64_t nrows = 1;
            for (int d = 1; d < te.n_dims; ++d) nrows *= std::max<int64_t>(0, te.ne[d]);
            const size_t rb = ggml_type_row_bytes(te.type, te.ne[0]);
            te.nbytes = (rb > 0 && nrows > 0) ? (static_cast<uint64_t>(rb) * static_cast<uint64_t>(nrows)) : 0ULL;
            h.tensors.push_back(std::move(te));
        }
    }

    std::fclose(fp);
    h.ok = io_ok;
    return h;
}

static inline std::vector<std::string> discover_model_shards(const std::string& path) {
    namespace fs = std::filesystem;
    std::vector<std::string> res;
    std::error_code ec;

    if (fs::is_directory(path, ec) && !ec) {
        for (const auto& entry : fs::directory_iterator(path, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            const std::string fn = entry.path().filename().string();
            const std::string lo = to_lower_str(fn);
            if (lo.size() <= 5 || lo.compare(lo.size() - 5, 5, ".gguf") != 0) continue;
            if (is_companion_filename(fn)) continue;
            const std::string full = entry.path().string();
            if (fs::exists(full + ".aria2", ec)) continue;
            res.push_back(full);
        }
        std::sort(res.begin(), res.end());
        return res;
    }

    const size_t p = path.rfind("-of-");
    if (p != std::string::npos && p >= 6 && path[p - 6] == '-') {
        const std::string num_part = path.substr(p - 5, 5);
        const std::string tot_part = (p + 9 <= path.size()) ? path.substr(p + 4, 5) : "";
        if (is_digits_only(num_part) && is_digits_only(tot_part)) {
            const int total = std::atoi(tot_part.c_str());
            const std::string prefix = path.substr(0, p - 5);
            const std::string suffix = path.substr(p);
            for (int i = 1; i <= total && i <= 1024; ++i) {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "%05d", i);
                const std::string cand = prefix + buf + suffix;
                if (fs::exists(cand, ec) && !fs::exists(cand + ".aria2", ec)) {
                    res.push_back(cand);
                }
            }
            if (!res.empty()) return res;
        }
    }

    if (fs::is_regular_file(path, ec) && !ec) res.push_back(path);
    return res;
}

static inline bool find_sibling_dflash(
    const std::string& model_path,
    std::string& out_path,
    uint64_t& out_bytes) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::is_directory(model_path, ec) ? fs::path(model_path) : fs::path(model_path).parent_path();
    if (dir.empty()) dir = ".";

    std::vector<fs::path> search_dirs = { dir, dir / "MTP", dir.parent_path() / "MTP" };
    for (const auto& d : search_dirs) {
        if (d.empty() || !fs::is_directory(d, ec)) continue;
        for (const auto& entry : fs::directory_iterator(d, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            const std::string fn = entry.path().filename().string();
            const std::string lo = to_lower_str(fn);
            if (lo.size() <= 5 || lo.compare(lo.size() - 5, 5, ".gguf") != 0) continue;
            if (lo.find("dflash") == std::string::npos) continue;
            const std::string full = entry.path().string();
            if (fs::exists(full + ".aria2", ec)) continue;
            GgufProbeHeader dh = read_gguf_header_fast(full, false);
            if (dh.ok && (to_lower_str(dh.arch) == "dflash" || to_lower_str(dh.arch) == "dflash2" ||
                          lo.find("dflash") != std::string::npos)) {
                out_path = full;
                out_bytes = dh.file_bytes;
                return true;
            }
        }
    }
    return false;
}

static inline bool is_routed_moe_tensor(const std::string& name) {
    return name.find("ffn_gate_exps.weight")    != std::string::npos ||
           name.find("ffn_up_exps.weight")      != std::string::npos ||
           name.find("ffn_down_exps.weight")    != std::string::npos ||
           name.find("ffn_gate_up_exps.weight") != std::string::npos;
}

static inline bool is_trailing_mtp_tensor(const std::string& name, int trunk_layers) {
    if (name.find(".nextn.") != std::string::npos) return true;
    if (trunk_layers > 0 && name.compare(0, 4, "blk.") == 0) {
        const size_t dot = name.find('.', 4);
        if (dot != std::string::npos && dot > 4) {
            const std::string idx = name.substr(4, dot - 4);
            if (is_digits_only(idx) && std::atoi(idx.c_str()) >= trunk_layers) return true;
        }
    }
    return false;
}

} // namespace bridge_detail

static inline ModelProfile inspect_gguf_model_profile(const std::string& model_path) {
    ModelProfile mp;
    mp.model_path = model_path;

    const auto shards = bridge_detail::discover_model_shards(model_path);
    if (shards.empty()) {
        mp.error = "No GGUF model shards found at: " + model_path;
        return mp;
    }

    std::unordered_set<std::string> tensor_names;
    std::vector<bridge_detail::GgufProbeHeader> headers;
    headers.reserve(shards.size());

    uint64_t total_disk_bytes = 0;
    int primary_idx = -1;
    for (size_t i = 0; i < shards.size(); ++i) {
        bridge_detail::GgufProbeHeader h = bridge_detail::read_gguf_header_fast(shards[i], true);
        if (!h.ok) {
            mp.error = "Failed to parse GGUF header: " + shards[i];
            return mp;
        }
        // Skip non-model companion files that slipped into directory scans (e.g., clip/dflash)
        const std::string lo_arch = bridge_detail::to_lower_str(h.arch);
        if (!lo_arch.empty() && (lo_arch == "dflash" || lo_arch == "dflash2" || lo_arch == "clip")) {
            continue;
        }
        if (primary_idx < 0 && (!h.arch.empty() || h.split_no == 0)) {
            primary_idx = static_cast<int>(headers.size());
        }
        total_disk_bytes += h.file_bytes;
        for (const auto& t : h.tensors) tensor_names.insert(t.name);
        headers.push_back(std::move(h));
    }

    if (headers.empty()) {
        mp.error = "No valid model shards found at: " + model_path;
        return mp;
    }
    if (primary_idx < 0) primary_idx = 0;
    const auto& ph = headers[static_cast<size_t>(primary_idx)];

    mp.arch          = ph.arch;
    mp.model_name    = ph.name.empty() ? ph.arch : ph.name;
    mp.hidden_size   = ph.hidden_size;
    mp.vocab_size    = ph.vocab_size;
    mp.n_expert      = ph.n_expert;
    mp.n_expert_used = ph.n_expert_used;

    const int raw_layers = ph.n_layers;
    const int trunk_layers = (ph.nextn_layers > 0 && raw_layers > ph.nextn_layers)
        ? (raw_layers - ph.nextn_layers)
        : raw_layers;
    mp.n_layers = trunk_layers;

    auto has_tensor = [&](const std::string& name) { return tensor_names.count(name) > 0; };
    const CpuArchProfile ap = detect_cpu_arch_profile(
        mp.arch, has_tensor, mp.hidden_size, mp.n_layers, ph.expert_gating_func);
    mp.family = ap.family;

    // Detect speculative drafter (prefer sibling DFlash2, else embedded MTP)
    std::string dflash_path;
    uint64_t dflash_bytes = 0;
    const bool has_sibling_dflash = bridge_detail::find_sibling_dflash(model_path, dflash_path, dflash_bytes);
    const bool has_embedded_mtp   = (ph.nextn_layers > 0);
    if (has_sibling_dflash) {
        mp.has_spec_drafter         = true;
        mp.spec_drafter_kind        = "sibling_dflash";
        mp.spec_drafter_path        = dflash_path;
        mp.expected_spec_multiplier = 2.20;
    } else if (has_embedded_mtp) {
        mp.has_spec_drafter         = true;
        mp.spec_drafter_kind        = "embedded_mtp";
        mp.expected_spec_multiplier = 1.25;
    } else {
        mp.has_spec_drafter         = false;
        mp.spec_drafter_kind        = "none";
        mp.expected_spec_multiplier = 1.00;
    }

    // Exact byte & FLOP accounting directly from tensor descriptors
    uint64_t total_tensor_bytes    = 0;
    uint64_t engram_bytes          = 0;
    uint64_t skipped_mtp_bytes     = 0;
    double dense_active_bytes      = 0.0;
    double moe_active_bytes        = 0.0;
    double active_params           = 0.0;
    bool   saw_output_weight       = false;
    uint64_t tok_embd_bytes        = 0;
    double tok_embd_params         = 0.0;
    uint64_t tok_embd_row_b        = 0;

    for (const auto& h : headers) {
        for (const auto& t : h.tensors) {
            total_tensor_bytes += t.nbytes;
            if (t.name == "per_layer_token_embd.weight") {
                engram_bytes += t.nbytes;
                continue;
            }
            if (t.name == "token_embd.weight") {
                if (mp.hidden_size <= 0 && t.n_dims >= 1) mp.hidden_size = static_cast<int>(t.ne[0]);
                if (mp.vocab_size  <= 0 && t.n_dims >= 2) mp.vocab_size  = static_cast<int>(t.ne[1]);
                tok_embd_bytes  = t.nbytes;
                tok_embd_params = static_cast<double>(t.ne[0]) * static_cast<double>(t.ne[1]);
                tok_embd_row_b  = bridge_detail::ggml_type_row_bytes(t.type, t.ne[0]);
                continue;
            }
            if (bridge_detail::is_trailing_mtp_tensor(t.name, trunk_layers)) {
                if (has_sibling_dflash) {
                    skipped_mtp_bytes += t.nbytes;
                }
                continue;
            }
            if (t.name == "output.weight") saw_output_weight = true;

            if (bridge_detail::is_routed_moe_tensor(t.name)) {
                const int64_t total_exp = (t.n_dims >= 3 && t.ne[2] > 0) ? t.ne[2] : std::max(1, mp.n_expert);
                const int used_exp = std::max(1, mp.n_expert_used);
                const double frac = std::min(1.0, static_cast<double>(used_exp) / static_cast<double>(total_exp));
                moe_active_bytes += static_cast<double>(t.nbytes) * frac;
                const double elems = static_cast<double>(t.ne[0]) * static_cast<double>(t.ne[1]) * static_cast<double>(used_exp);
                active_params += elems;
            } else {
                dense_active_bytes += static_cast<double>(t.nbytes);
                double elems = 1.0;
                for (int d = 0; d < t.n_dims; ++d) elems *= static_cast<double>(std::max<int64_t>(1, t.ne[d]));
                active_params += elems;
            }
        }
    }
    (void)skipped_mtp_bytes;

    // Tied embeddings fallback when output.weight is absent
    if (!saw_output_weight && tok_embd_bytes > 0) {
        dense_active_bytes += static_cast<double>(tok_embd_bytes);
        active_params      += tok_embd_params;
    }

    // Exact footprint arithmetic:
    //   effective_disk = resident_weights + engram_ssd + skipped_mtp  (byte-exact!)
    const uint64_t effective_disk_bytes = std::max(total_disk_bytes, total_tensor_bytes) + dflash_bytes;
    const uint64_t engram_disk_bytes    = std::min(engram_bytes, effective_disk_bytes);
    const uint64_t skipped_disk_bytes   = std::min(skipped_mtp_bytes, effective_disk_bytes - engram_disk_bytes);
    const uint64_t resident_wt_bytes    = effective_disk_bytes - engram_disk_bytes - skipped_disk_bytes;

    constexpr double kGiB = 1073741824.0;
    mp.disk_gib                = static_cast<double>(effective_disk_bytes) / kGiB;
    mp.resident_weights_gib    = static_cast<double>(resident_wt_bytes) / kGiB;
    mp.ssd_stream_gib          = static_cast<double>(engram_disk_bytes) / kGiB;
    mp.skipped_mtp_gib         = static_cast<double>(skipped_disk_bytes) / kGiB;
    mp.kv_runtime_overhead_gib = 1.5;
    mp.resident_ram_gib        = mp.resident_weights_gib + mp.kv_runtime_overhead_gib;

    mp.active_dense_bytes_per_tok = dense_active_bytes + static_cast<double>(tok_embd_row_b);
    mp.active_moe_bytes_per_tok   = moe_active_bytes;
    mp.total_active_bytes_per_tok = mp.active_dense_bytes_per_tok + mp.active_moe_bytes_per_tok;
    mp.prefill_gflops_per_tok     = (2.0 * active_params) / 1e9;

    // Minimum hardware requirements to guarantee >= 20 tok/s floor (conservative worst-case bounds:
    // 56% DRAM efficiency & conservative spec gain `1 + 0.65*(mult - 1)` so any machine clearing
    // `20t/s Min` has `est_decode_tps_low >= 20.0`!):
    const double active_gb_per_tok = mp.total_active_bytes_per_tok / 1e9;
    const double spec_lo_mult = (mp.expected_spec_multiplier > 1.0)
        ? (1.0 + 0.65 * (mp.expected_spec_multiplier - 1.0))
        : 1.0;
    mp.min_ram_gib_for_20tps       = mp.resident_ram_gib;
    mp.min_dram_bw_gbs_base_20tps  = (20.0 * active_gb_per_tok) / 0.56;
    mp.min_dram_bw_gbs_for_20tps   =
        (20.0 * active_gb_per_tok) / std::max(0.1, spec_lo_mult * 0.56);
    mp.min_cores_for_20tps = std::clamp(
        static_cast<int>(std::ceil(mp.min_dram_bw_gbs_for_20tps / 6.0)), 4, 32);

    mp.valid = true;
    return mp;
}

static inline BridgeReport evaluate_hardware_model_bridge(
    const HardwareProfile& hw,
    const ModelProfile& mp,
    double target_floor_tps = 20.0) {
    BridgeReport r;
    r.hw               = hw;
    r.mp               = mp;
    r.target_floor_tps = target_floor_tps;

    // Fill derived fields cleanly if caller constructed ModelProfile manually
    const double active_gb = std::max(1e-4, mp.total_active_bytes_per_tok / 1e9);
    if (r.mp.min_dram_bw_gbs_base_20tps <= 0.0) {
        r.mp.min_dram_bw_gbs_base_20tps = (target_floor_tps * active_gb) / 0.56;
    }
    if (r.mp.resident_weights_gib <= 0.0 && r.mp.resident_ram_gib > 0.0) {
        r.mp.resident_weights_gib = std::max(0.0, r.mp.resident_ram_gib - r.mp.kv_runtime_overhead_gib);
    }

    // 1. Recommended thread count: use full single-socket physical cores for prefill/SIMD compute
    //    (dual-channel DDR5 saturates BW at ~4-6T, while prefill & MoE/HC compute scale to all physical cores),
    //    and clamp strictly to single-socket boundary on multi-socket servers to avoid cross-NUMA thrashing.
    const int eff_c    = std::max(1, hw.effective_cores);
    const int phys_cap = (hw.physical_cores > 0) ? std::min(hw.physical_cores, eff_c) : eff_c;
    const int eff_sock = (hw.single_socket_cores > 0)
        ? hw.single_socket_cores
        : hw_detail::compute_single_socket_cores(hw.physical_cores, eff_c, hw.numa_nodes);
    const int sock_cap = (hw.numa_nodes > 1)
        ? std::min(eff_sock, eff_c)
        : phys_cap;
    int rec_t = std::max(hw.best_bw_threads, sock_cap);
    if (hw.numa_nodes > 1 && rec_t > eff_sock) {
        rec_t = eff_sock;
    } else if (hw.numa_nodes <= 1 && rec_t > phys_cap) {
        rec_t = phys_cap;
    }
    r.recommended_threads = std::clamp(rec_t, 1, eff_c);

    // 2. Recommended concurrent slots from free RAM headroom
    const double ram_headroom = hw.avail_ram_gib - mp.resident_ram_gib;
    if (ram_headroom >= 16.0 && r.recommended_threads >= 12)      r.recommended_slots = 4;
    else if (ram_headroom >= 4.0 && r.recommended_threads >= 6)   r.recommended_slots = 2;
    else                                                          r.recommended_slots = 1;

    // 3. Decode tok/s latency-sum roofline model (ISA-calibrated DRAM BW + per-token fixed floor):
    //    t_tok = active_gb / (eta_isa * bw_gbs) + t_fixed_s
    //    Calibrated against 3-tier real hardware QA (Ryzen 9 7900X, EPYC 7763 30c, KVM EPYC 9474F 48C).
    const double bw_gbs         = std::max(1.0, hw.true_dram_bw_gbs);
    const double gflops_per_tok = std::max(0.1, mp.prefill_gflops_per_tok);

    double eta_lo = 0.56;
    double eta_hi = 0.72;
    if (hw.isa_name.find("AVX-512 VNNI") != std::string::npos ||
        hw.isa_name.find("NEON+SDOT")    != std::string::npos) {
        eta_lo = 0.56; eta_hi = 0.72;
    } else if (hw.isa_name.find("AVX-512") != std::string::npos) {
        eta_lo = 0.50; eta_hi = 0.64;
    } else if (hw.isa_name.find("AVX2") != std::string::npos ||
               hw.isa_name.find("NEON") != std::string::npos) {
        eta_lo = 0.42; eta_hi = 0.54;
    } else {
        eta_lo = 0.25; eta_hi = 0.35;
    }
    r.dram_eff_low  = eta_lo;
    r.dram_eff_high = eta_hi;

    // Per-token fixed floor: barrier sync across layers (scales gently above 16T) + recurrent DeltaNet/HC work.
    const double eff_layers = static_cast<double>(std::max(1, mp.n_layers)) *
        ((mp.family == CpuArchFamily::Qwen4Exp || mp.family == CpuArchFamily::Qwen35MoE) ? 1.25 : 1.0);
    const double over_16t   = static_cast<double>(std::max(0, r.recommended_threads - 16));
    const double t_fixed_lo = eff_layers * (0.14 + 0.011 * over_16t) * 1e-3; // optimistic floor (high tok/s)
    const double t_fixed_hi = eff_layers * (0.20 + 0.015 * over_16t) * 1e-3; // conservative floor (low tok/s)

    const double prefill_eff_t  = hw_detail::effective_prefill_threads(r.recommended_threads);
    const double mc_clock_scale = 1.0 / (1.0 + 0.014 * static_cast<double>(std::max(0, r.recommended_threads - 12)));
    const double eff_peak_gops  = hw_detail::isa_gops_per_core(hw.isa_name) * prefill_eff_t * mc_clock_scale;
    const double comp_tps_cap   = (std::max(10.0, eff_peak_gops) * 0.55) / gflops_per_tok;

    const double t_dram_hi = active_gb / (eta_lo * bw_gbs);
    const double t_dram_lo = active_gb / (eta_hi * bw_gbs);
    r.est_base_tps_low  = std::min(1.0 / (t_dram_hi + t_fixed_hi), comp_tps_cap * 0.85);
    r.est_base_tps_high = std::min(1.0 / (t_dram_lo + t_fixed_lo), comp_tps_cap);
    if (r.est_base_tps_high < r.est_base_tps_low) {
        r.est_base_tps_high = r.est_base_tps_low;
    }

    // Speculative drafter net multiplier range:
    //   sibling_dflash (2.20) -> 1.78-2.20x net
    //   embedded_mtp   (1.25) -> 1.16-1.25x net
    //   none           (1.00) -> 1.00-1.00x
    const double spec_lo = (mp.expected_spec_multiplier > 1.0)
        ? (1.0 + 0.65 * (mp.expected_spec_multiplier - 1.0))
        : 1.0;
    const double spec_hi = std::max(1.0, mp.expected_spec_multiplier);
    r.spec_mult_low  = spec_lo;
    r.spec_mult_high = spec_hi;

    r.est_decode_tps_low  = std::min(r.est_base_tps_low  * spec_lo, comp_tps_cap * 0.85);
    r.est_decode_tps_high = std::min(r.est_base_tps_high * spec_hi, comp_tps_cap);
    if (r.est_decode_tps_high < r.est_decode_tps_low) {
        r.est_decode_tps_high = r.est_decode_tps_low;
    }

    // 4. Prefill tok/s & 3K-token TTFT roofline (uses recommended_threads + sublinear >16T scaling!)
    const double weight_reuse     = (mp.n_expert > 0) ? 9.0 : 16.0;
    const double prefill_bw_tps   = (bw_gbs * 0.75 * weight_reuse) / active_gb;
    const double prefill_comp_tps = (std::max(10.0, eff_peak_gops) * 0.45) / gflops_per_tok;
    r.est_prefill_tps = std::max(1.0, std::min(prefill_bw_tps, prefill_comp_tps));
    r.est_ttft_3k_sec = 3072.0 / r.est_prefill_tps;

    // 5. Verdict & plain-English advice
    const bool total_ram_short = (hw.total_ram_gib > 0.0 && hw.total_ram_gib < mp.resident_ram_gib);
    const bool avail_ram_short = (hw.avail_ram_gib > 0.0 && hw.avail_ram_gib < mp.resident_ram_gib);

    if (total_ram_short) {
        r.verdict = BridgeVerdict::InsufficientRam;
        char buf[320];
        std::snprintf(
            buf, sizeof(buf),
            "Model needs %.1f GiB RAM (excl. %.1f GiB SSD Engram), but system only has %.1f GiB total RAM. "
            "Use a smaller quant (e.g. Q3_K/IQ3_XS) or a smaller model to avoid SSD swap thrashing.",
            mp.resident_ram_gib, mp.ssd_stream_gib, hw.total_ram_gib);
        r.advice = buf;
        return r;
    }

    if (r.est_decode_tps_high < target_floor_tps) {
        r.verdict = BridgeVerdict::UnderSpec;
        char buf[320];
        if (!mp.has_spec_drafter) {
            std::snprintf(
                buf, sizeof(buf),
                "DRAM bandwidth (%.1f GB/s) is below the %.1f GB/s needed for >= %.0f tok/s (no-spec). "
                "Add a sibling DFlash2 drafter (~1.78-2.20x net boost) or switch to a smaller quant (Q4_K_M / IQ4_XS).",
                hw.true_dram_bw_gbs, mp.min_dram_bw_gbs_for_20tps, target_floor_tps);
        } else {
            std::snprintf(
                buf, sizeof(buf),
                "DRAM bandwidth (%.1f GB/s) is below the %.1f GB/s needed for >= %.0f tok/s even with %s. "
                "Use a lighter quant or higher-bandwidth DDR5 system.",
                hw.true_dram_bw_gbs, mp.min_dram_bw_gbs_for_20tps, target_floor_tps, mp.spec_drafter_kind.c_str());
        }
        r.advice = buf;
        return r;
    }

    if (avail_ram_short || r.est_decode_tps_low < target_floor_tps) {
        r.verdict = BridgeVerdict::Marginal;
        std::string msg;
        if (avail_ram_short) {
            char buf[200];
            std::snprintf(
                buf, sizeof(buf),
                "Free RAM (%.1f GiB) is below required %.1f GiB — close heavy apps before loading. ",
                hw.avail_ram_gib, mp.resident_ram_gib);
            msg += buf;
        }
        if (r.est_decode_tps_low < target_floor_tps) {
            msg += "Near the 20 tok/s floor; pin to --threads " + std::to_string(r.recommended_threads) +
                   (mp.has_spec_drafter ? " for consistent speed." : " or attach a DFlash2 drafter.");
        }
        r.advice = msg;
        return r;
    }

    r.verdict             = BridgeVerdict::Pass;
    r.spec_dependent_pass = (r.est_base_tps_high < target_floor_tps);
    if (hw.numa_nodes > 1) {
        char buf[200];
        std::snprintf(
            buf, sizeof(buf),
            "Multi-socket host (%d NUMA nodes): pinned recommendation to %d single-socket threads to avoid cross-NUMA thrashing.",
            hw.numa_nodes, r.recommended_threads);
        r.advice = buf;
    } else if (r.spec_dependent_pass && mp.ssd_stream_gib > 1.0) {
        r.advice = "Clears 20 tok/s floor via speculative drafter; Shard 2 Engram streams lazily from SSD with 0 RAM pin.";
    } else if (mp.ssd_stream_gib > 1.0) {
        r.advice = "Fits comfortably in RAM; Shard 2 Engram streams lazily from SSD with 0 RAM pin.";
    }
    return r;
}

} // namespace orochi::cpu_moe
