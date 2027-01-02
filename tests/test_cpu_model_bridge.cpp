// test_cpu_model_bridge.cpp — Unit tests for Hardware <-> Model Bridge Probing Module
//
// Tests:
//   [T1] Live probe_hardware() sanity + L3-bypass buffer sizing & Linux sysfs parsers
//   [T2] Synthetic GGUF inspect_gguf_model_profile() (dense/MoE + 2-shard qwen4exp w/ Shard 2 Engram & sibling DFlash2)
//   [T3] evaluate_hardware_model_bridge() verdicts (InsufficientRam, UnderSpec, Pass on Ryzen 9 7900X, NUMA-clean EPYC)

#include "engine/cpu_hardware_probe.hpp"
#include "engine/cpu_model_bridge.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace orochi::cpu_moe;

static int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

// Minimal GGUF v3 writer for synthetic header-inspection tests
namespace synth_gguf {

struct KvEntry {
    std::string key;
    uint32_t    type = 0; // 4 = U32, 8 = STRING
    uint32_t    u32  = 0;
    std::string str;
};

struct TensorEntry {
    std::string          name;
    std::vector<int64_t> dims;
    uint32_t             ggml_type = 0;
    uint64_t             offset    = 0;
};

static void write_u32(std::vector<uint8_t>& out, uint32_t v) {
    const size_t n = out.size();
    out.resize(n + 4);
    std::memcpy(out.data() + n, &v, 4);
}

static void write_u64(std::vector<uint8_t>& out, uint64_t v) {
    const size_t n = out.size();
    out.resize(n + 8);
    std::memcpy(out.data() + n, &v, 8);
}

static void write_str(std::vector<uint8_t>& out, const std::string& s) {
    write_u64(out, static_cast<uint64_t>(s.size()));
    const size_t n = out.size();
    out.resize(n + s.size());
    if (!s.empty()) std::memcpy(out.data() + n, s.data(), s.size());
}

static bool write_file(
    const std::string& path,
    const std::vector<KvEntry>& kvs,
    const std::vector<TensorEntry>& tensors,
    size_t trailing_pad_bytes = 64) {
    std::vector<uint8_t> buf;
    // Header: magic "GGUF", version 3, n_tensors, n_kv
    buf.push_back('G'); buf.push_back('G'); buf.push_back('U'); buf.push_back('F');
    write_u32(buf, 3u);
    write_u64(buf, static_cast<uint64_t>(tensors.size()));
    write_u64(buf, static_cast<uint64_t>(kvs.size()));

    for (const auto& kv : kvs) {
        write_str(buf, kv.key);
        write_u32(buf, kv.type);
        if (kv.type == 4u) {
            write_u32(buf, kv.u32);
        } else if (kv.type == 8u) {
            write_str(buf, kv.str);
        }
    }

    uint64_t off = 0;
    for (const auto& t : tensors) {
        write_str(buf, t.name);
        write_u32(buf, static_cast<uint32_t>(t.dims.size()));
        for (int64_t d : t.dims) write_u64(buf, static_cast<uint64_t>(d));
        write_u32(buf, t.ggml_type);
        write_u64(buf, t.offset ? t.offset : off);
        off += 64;
    }

    // Pad to 32-byte alignment + minimal payload
    while ((buf.size() & 31ULL) != 0) buf.push_back(0);
    buf.resize(buf.size() + trailing_pad_bytes, 0);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return static_cast<bool>(ofs);
}

} // namespace synth_gguf

// ============================================================================
// [T1] Live probe_hardware() + L3-bypass & sysfs parsing helpers
// ============================================================================
static void test_t1_hardware_probe() {
    std::printf("[T1] Live probe_hardware() & L3-bypass helpers...\n");

    // Helper unit tests
    CHECK(hw_detail::parse_linux_range_list_count("0") == 1, "range '0' == 1");
    CHECK(hw_detail::parse_linux_range_list_count("0-1") == 2, "range '0-1' == 2");
    CHECK(hw_detail::parse_linux_range_list_count("0,2-3,8-11") == 7, "range '0,2-3,8-11' == 7");
    CHECK(std::fabs(hw_detail::parse_cache_size_mib("32768K") - 32.0) < 1e-6, "32768K == 32 MiB");
    CHECK(std::fabs(hw_detail::parse_cache_size_mib("256M") - 256.0) < 1e-6, "256M == 256 MiB");
    CHECK(std::fabs(hw_detail::parse_cache_size_mib("1G") - 1024.0) < 1e-6, "1G == 1024 MiB");

    // Critical L3-bypass sizing: giant 512 MiB EPYC L3 MUST get >= 512 MiB buffer (capped at 768 MiB)
    const size_t epyc_buf = hw_detail::choose_dram_probe_bytes(/*l3_mib=*/512.0, /*avail_ram_gib=*/256.0);
    CHECK(epyc_buf == 768ULL * 1024ULL * 1024ULL, "512 MiB L3 on 256 GiB host uses 768 MiB DRAM-bypass buffer");
    const size_t desktop_buf = hw_detail::choose_dram_probe_bytes(/*l3_mib=*/64.0, /*avail_ram_gib=*/64.0, /*eff_cores=*/12);
    CHECK(desktop_buf == 256ULL * 1024ULL * 1024ULL, "64 MiB L3 on 12C desktop uses fast 256 MiB buffer");
    const size_t apple_buf = hw_detail::choose_dram_probe_bytes(/*l3_mib=*/16.0, /*avail_ram_gib=*/12.0, /*eff_cores=*/10);
    CHECK(apple_buf == 256ULL * 1024ULL * 1024ULL, "10C consumer / Apple Silicon stays on fast 256 MiB path");
    // KVM L3 under-reporting protection: 48C EPYC reporting fake 16 MiB sysfs L3 MUST bypass real 256-384 MiB L3!
    const size_t kvm_48c_buf = hw_detail::choose_dram_probe_bytes(/*l3_mib=*/16.0, /*avail_ram_gib=*/128.0, /*eff_cores=*/48);
    CHECK(kvm_48c_buf == 768ULL * 1024ULL * 1024ULL, "48C KVM EPYC with fake 16 MiB sysfs L3 enforces 768 MiB DRAM probe");
    const size_t kvm_24c_buf = hw_detail::choose_dram_probe_bytes(/*l3_mib=*/16.0, /*avail_ram_gib=*/64.0, /*eff_cores=*/24);
    CHECK(kvm_24c_buf >= 512ULL * 1024ULL * 1024ULL, "24C KVM server with fake 16 MiB sysfs L3 enforces >= 512 MiB probe");
    const size_t tight_buf = hw_detail::choose_dram_probe_bytes(/*l3_mib=*/64.0, /*avail_ram_gib=*/0.8);
    CHECK(tight_buf <= 256ULL * 1024ULL * 1024ULL && tight_buf >= 64ULL * 1024ULL * 1024ULL,
          "tight RAM host caps probe buffer safely to <= 25% avail RAM");

    // Container cgroup single-socket core calculation (OR-109 fix: never halve a slice that fits in 1 socket!)
    CHECK(hw_detail::compute_single_socket_cores(/*phys=*/128, /*eff=*/30, /*numa=*/2) == 30,
          "2-socket 128p host w/ 30c cgroup quota keeps all 30 cores (fits inside 64c socket!)");
    CHECK(hw_detail::compute_single_socket_cores(/*phys=*/128, /*eff=*/96, /*numa=*/2) == 64,
          "2-socket 128p host w/ 96c slice clamps cleanly to 64 single-socket cores");
    CHECK(hw_detail::compute_single_socket_cores(/*phys=*/12, /*eff=*/12, /*numa=*/1) == 12,
          "1-socket 12p desktop keeps all 12 cores");

    // Live machine probe
    const HardwareProfile hw = probe_hardware("", /*quick_mem_probe=*/true);
    std::printf("  Host: %s | ISA=%s | cores=%d (phys=%d, log=%d, NUMA=%d, L3=%.0f MiB)\n",
                hw.cpu_brand.c_str(), hw.isa_name.c_str(), hw.effective_cores,
                hw.physical_cores, hw.logical_threads, hw.numa_nodes, hw.l3_cache_mib);
    std::printf("  RAM : %.1f / %.1f GiB | True DRAM BW=%.1f GB/s @ %dT | peak=%.0f GFLOP/s | %.1f ms\n",
                hw.avail_ram_gib, hw.total_ram_gib, hw.true_dram_bw_gbs,
                hw.best_bw_threads, hw.peak_gflops_est, hw.probe_elapsed_ms);

    CHECK(!hw.cpu_brand.empty(), "cpu_brand non-empty");
    CHECK(!hw.isa_name.empty(), "isa_name non-empty");
    CHECK(hw.physical_cores >= 1, "physical_cores >= 1");
    CHECK(hw.logical_threads >= 1, "logical_threads >= 1");
    CHECK(hw.effective_cores >= 1, "effective_cores >= 1");
    CHECK(hw.numa_nodes >= 1, "numa_nodes >= 1");
    CHECK(hw.single_socket_cores >= 1, "single_socket_cores >= 1");
    CHECK(hw.total_ram_gib > 0.5, "total_ram_gib > 0.5 GiB");
    CHECK(hw.avail_ram_gib > 0.1, "avail_ram_gib > 0.1 GiB");
    CHECK(hw.true_dram_bw_gbs > 5.0, "true_dram_bw_gbs > 5 GB/s");
    CHECK(hw.best_bw_threads >= 1 && hw.best_bw_threads <= hw.effective_cores, "best_bw_threads in [1, effective_cores]");
    CHECK(hw.peak_gflops_est > 10.0, "peak_gflops_est > 10 GFLOP/s");
}

// ============================================================================
// [T2] Synthetic GGUF inspect_gguf_model_profile()
// ============================================================================
static void test_t2_gguf_model_profile() {
    std::printf("[T2] Synthetic GGUF inspect_gguf_model_profile()...\n");

    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "orochi_test_cpu_model_bridge";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // ------------------------------------------------------------------------
    // Subtest 2a: Standard dense Llama-3 8B Q4_K_M synthetic header
    // ------------------------------------------------------------------------
    {
        const fs::path p = tmp_dir / "llama3-8b-q4_k_m.gguf";
        std::vector<synth_gguf::KvEntry> kvs = {
            {"general.architecture", 8u, 0, "llama"},
            {"general.name",         8u, 0, "Llama-3-8B-Instruct"},
            {"llama.block_count",    4u, 32, ""},
            {"llama.embedding_length", 4u, 4096, ""},
            {"llama.vocab_size",     4u, 128256, ""},
        };
        std::vector<synth_gguf::TensorEntry> tensors;
        // GGML_TYPE_Q4_K = 12, GGML_TYPE_Q6_K = 14
        tensors.push_back({"token_embd.weight", {4096, 128256}, 12u, 0});
        tensors.push_back({"output.weight",     {4096, 128256}, 14u, 0});
        for (int l = 0; l < 32; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            tensors.push_back({pfx + "attn_q.weight",      {4096, 4096}, 12u, 0});
            tensors.push_back({pfx + "attn_k.weight",      {4096, 1024}, 12u, 0});
            tensors.push_back({pfx + "attn_v.weight",      {4096, 1024}, 12u, 0});
            tensors.push_back({pfx + "attn_output.weight", {4096, 4096}, 12u, 0});
            tensors.push_back({pfx + "ffn_gate.weight",    {4096, 14336}, 12u, 0});
            tensors.push_back({pfx + "ffn_up.weight",      {4096, 14336}, 12u, 0});
            tensors.push_back({pfx + "ffn_down.weight",    {14336, 4096}, 14u, 0});
        }
        CHECK(synth_gguf::write_file(p.string(), kvs, tensors), "write synthetic Llama-3 8B GGUF");

        const ModelProfile mp = inspect_gguf_model_profile(p.string());
        std::printf("  [2a] %s: arch=%s L=%d H=%d V=%d resident=%.2f GiB active=%.2f GB/tok minBW=%.1f GB/s\n",
                    mp.model_name.c_str(), mp.arch.c_str(), mp.n_layers, mp.hidden_size, mp.vocab_size,
                    mp.resident_ram_gib, mp.total_active_bytes_per_tok / 1e9, mp.min_dram_bw_gbs_for_20tps);
        CHECK(mp.valid, "Llama-3 profile valid");
        CHECK(mp.arch == "llama", "arch == llama");
        CHECK(mp.family == CpuArchFamily::GenericTransformer, "family == GenericTransformer");
        CHECK(mp.n_layers == 32 && mp.hidden_size == 4096 && mp.vocab_size == 128256, "Llama-3 dims exact");
        CHECK(mp.n_expert == 0, "dense model has 0 experts");
        CHECK(!mp.has_spec_drafter && mp.spec_drafter_kind == "none", "no spec drafter");
        CHECK(mp.ssd_stream_gib < 1e-6, "dense model has 0 SSD-streamed Engram");
        CHECK(std::fabs((mp.resident_weights_gib + mp.ssd_stream_gib + mp.skipped_mtp_gib) - mp.disk_gib) < 1e-9,
              "dense model: weights + engram + skipped_mtp == disk (exact)");
        CHECK(std::fabs((mp.resident_weights_gib + mp.kv_runtime_overhead_gib) - mp.resident_ram_gib) < 1e-9,
              "dense model: weights + kv_overhead == resident_ram (exact)");
        CHECK(mp.total_active_bytes_per_tok > 4.0e9 && mp.total_active_bytes_per_tok < 6.0e9,
              "8B Q4_K_M active bytes/tok in ~4.5-5.5 GB");
        CHECK(mp.resident_ram_gib > 5.0 && mp.resident_ram_gib < 8.5, "8B resident RAM ~6-7 GiB");
    }

    // ------------------------------------------------------------------------
    // Subtest 2b: 2-shard Qwen4-35B-A3B (`qwen4exp`) with Shard 2 Engram + sibling DFlash2
    // ------------------------------------------------------------------------
    {
        const fs::path q4_dir = tmp_dir / "qwen4_35b";
        fs::create_directories(q4_dir, ec);
        const fs::path s1 = q4_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
        const fs::path s2 = q4_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";
        const fs::path df = q4_dir / "dflash-Qwen4-35B-A3B-Q8_0.gguf";

        std::vector<synth_gguf::KvEntry> kvs1 = {
            {"general.architecture",      8u, 0, "qwen4exp"},
            {"general.name",              8u, 0, "Qwen4-35B-A3B-UD-Q4_K_M"},
            {"qwen4exp.block_count",      4u, 40, ""},
            {"qwen4exp.embedding_length", 4u, 2048, ""},
            {"qwen4exp.expert_count",     4u, 256, ""},
            {"qwen4exp.expert_used_count",4u, 8, ""},
            {"qwen4exp.vocab_size",       4u, 248320, ""},
        };
        std::vector<synth_gguf::TensorEntry> t1;
        // GGML_TYPE_Q8_0 = 8, GGML_TYPE_IQ4_XS = 23, GGML_TYPE_Q5_K = 13, GGML_TYPE_Q6_K = 14
        t1.push_back({"token_embd.weight", {2048, 248320}, 8u, 0});
        t1.push_back({"output.weight",     {2048, 248320}, 14u, 0});
        for (int l = 0; l < 40; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            t1.push_back({pfx + "attn_hc_down.weight",  {2048, 4}, 0u, 0});
            t1.push_back({pfx + "attn_q.weight",        {2048, 2048}, 8u, 0});
            t1.push_back({pfx + "attn_output.weight",   {2048, 2048}, 8u, 0});
            t1.push_back({pfx + "ffn_gate_inp.weight",  {2048, 256}, 0u, 0});
            // 256 routed experts: gate/up in IQ4_XS (23), down in Q5_K (13)
            t1.push_back({pfx + "ffn_gate_exps.weight", {2048, 512, 256}, 23u, 0});
            t1.push_back({pfx + "ffn_up_exps.weight",   {2048, 512, 256}, 23u, 0});
            t1.push_back({pfx + "ffn_down_exps.weight", {512, 2048, 256}, 13u, 0});
            // Shared expert
            t1.push_back({pfx + "ffn_gate_shexp.weight",{2048, 512}, 8u, 0});
            t1.push_back({pfx + "ffn_up_shexp.weight",  {2048, 512}, 8u, 0});
            t1.push_back({pfx + "ffn_down_shexp.weight",{512, 2048}, 8u, 0});
        }
        // Shard 2: ~20.266 GiB Q8_0 per_layer_token_embd.weight (ZERO RAM — streamed via pread!)
        // Shape: [2048, 9999999] -> 2048/32*34 = 2176 B/row * 9,999,999 = ~20.266 GiB
        std::vector<synth_gguf::KvEntry> kvs2 = {
            {"general.architecture", 8u, 0, "qwen4exp"},
        };
        std::vector<synth_gguf::TensorEntry> t2 = {
            {"per_layer_token_embd.weight", {2048, 9999999}, 8u, 0},
        };
        // Sibling DFlash2 drafter GGUF
        std::vector<synth_gguf::KvEntry> kvs_df = {
            {"general.architecture", 8u, 0, "dflash"},
        };
        std::vector<synth_gguf::TensorEntry> t_df = {
            {"blk.0.attn_q.weight", {2048, 2048}, 8u, 0},
        };

        CHECK(synth_gguf::write_file(s1.string(), kvs1, t1), "write synthetic Qwen4 Shard 1");
        CHECK(synth_gguf::write_file(s2.string(), kvs2, t2), "write synthetic Qwen4 Shard 2");
        CHECK(synth_gguf::write_file(df.string(), kvs_df, t_df), "write synthetic sibling DFlash2");

        const ModelProfile mp = inspect_gguf_model_profile(s1.string());
        std::printf("  [2b] %s: arch=%s fam=%s L=%d MoE=%d/%d resident=%.2f GiB engram_ssd=%.2f GiB "
                    "active=%.2f GB/tok draft=%s (%.2fx) minBW=%.1f GB/s\n",
                    mp.model_name.c_str(), mp.arch.c_str(), cpu_arch_family_name(mp.family),
                    mp.n_layers, mp.n_expert_used, mp.n_expert, mp.resident_ram_gib, mp.ssd_stream_gib,
                    mp.total_active_bytes_per_tok / 1e9, mp.spec_drafter_kind.c_str(),
                    mp.expected_spec_multiplier, mp.min_dram_bw_gbs_for_20tps);

        CHECK(mp.valid, "Qwen4 2-shard profile valid");
        CHECK(mp.arch == "qwen4exp", "arch == qwen4exp");
        CHECK(mp.family == CpuArchFamily::Qwen4Exp, "family == Qwen4Exp");
        CHECK(mp.n_layers == 40 && mp.n_expert == 256 && mp.n_expert_used == 8, "Qwen4 MoE counts exact");
        // Verify Shard 2 Engram (~20.266 GiB) is classified as SSD-streamed, NOT resident RAM!
        CHECK(mp.ssd_stream_gib > 19.5 && mp.ssd_stream_gib < 21.0,
              "Shard 2 per_layer_token_embd detected as ~20.27 GiB SSD-stream Engram");
        CHECK(std::fabs((mp.resident_weights_gib + mp.ssd_stream_gib + mp.skipped_mtp_gib) - mp.disk_gib) < 1e-9,
              "2-shard Qwen4: resident_weights + ssd_stream == disk_gib (exact!)");
        CHECK(std::fabs((mp.resident_weights_gib + mp.kv_runtime_overhead_gib) - mp.resident_ram_gib) < 1e-9,
              "2-shard Qwen4: resident_weights + kv_overhead == resident_ram_gib (exact!)");
        CHECK(mp.resident_ram_gib < 25.0 && mp.resident_ram_gib > 14.0,
              "resident_ram_gib excludes 20.27 GiB Shard 2 Engram");
        CHECK(mp.disk_gib > mp.resident_ram_gib + 15.0,
              "disk_gib includes Shard 2 while resident_ram_gib excludes it");
        // Verify sibling DFlash2 auto-detection
        CHECK(mp.has_spec_drafter, "sibling DFlash2 detected");
        CHECK(mp.spec_drafter_kind == "sibling_dflash", "spec_drafter_kind == sibling_dflash");
        CHECK(std::fabs(mp.expected_spec_multiplier - 2.2) < 1e-6, "DFlash2 multiplier == 2.2");
        CHECK(mp.active_moe_bytes_per_tok > 0.4e9 && mp.active_moe_bytes_per_tok < 1.2e9,
              "MoE active bytes scaled by 8/256 experts");
        // Verify exact conservative formula: both base (no-spec) and with-drafter 20 tok/s BW floors (56% eff, spec_lo)
        const double expected_spec_lo =
            (mp.expected_spec_multiplier > 1.0) ? (1.0 + 0.65 * (mp.expected_spec_multiplier - 1.0)) : 1.0;
        const double expected_base_bw =
            (20.0 * (mp.total_active_bytes_per_tok / 1e9)) / 0.56;
        const double expected_min_bw =
            expected_base_bw / expected_spec_lo;
        CHECK(std::fabs(mp.min_dram_bw_gbs_base_20tps - expected_base_bw) < 1e-6,
              "min_dram_bw_gbs_base_20tps matches exact conservative no-spec physics formula");
        CHECK(std::fabs(mp.min_dram_bw_gbs_for_20tps - expected_min_bw) < 1e-6,
              "min_dram_bw_gbs_for_20tps matches exact conservative spec-adjusted physics formula");
    }

    fs::remove_all(tmp_dir, ec);
}

// ============================================================================
// [T3] evaluate_hardware_model_bridge() verdicts & summary_banner()
// ============================================================================
static void test_t3_bridge_verdicts() {
    std::printf("[T3] evaluate_hardware_model_bridge() verdicts...\n");

    // Helper: realistic Qwen4-35B-A3B UD-Q4_K_M ModelProfile (with & without DFlash2)
    auto make_qwen4_profile = [](bool with_dflash) {
        ModelProfile mp;
        mp.valid                      = true;
        mp.model_name                 = with_dflash ? "Qwen4-35B-A3B-UD-Q4_K_M + DFlash2"
                                                    : "Qwen4-35B-A3B-UD-Q4_K_M";
        mp.arch                       = "qwen4exp";
        mp.family                     = CpuArchFamily::Qwen4Exp;
        mp.n_layers                   = 40;
        mp.n_expert                   = 256;
        mp.n_expert_used              = 8;
        mp.hidden_size                = 2048;
        mp.vocab_size                 = 248320;
        mp.resident_weights_gib       = 22.26;
        mp.ssd_stream_gib             = 10.73;
        mp.skipped_mtp_gib            = 0.0;
        mp.disk_gib                   = mp.resident_weights_gib + mp.ssd_stream_gib; // 32.99 GiB exact!
        mp.kv_runtime_overhead_gib    = 1.50;
        mp.resident_ram_gib           = mp.resident_weights_gib + mp.kv_runtime_overhead_gib; // 23.76 GiB
        mp.active_dense_bytes_per_tok = 1.45e9;
        mp.active_moe_bytes_per_tok   = 0.90e9;
        mp.total_active_bytes_per_tok = 2.35e9;
        mp.prefill_gflops_per_tok     = 6.0;
        mp.has_spec_drafter           = with_dflash;
        mp.spec_drafter_kind          = with_dflash ? "sibling_dflash" : "none";
        mp.expected_spec_multiplier   = with_dflash ? 2.2 : 1.0;
        mp.min_ram_gib_for_20tps      = mp.resident_ram_gib;
        const double spec_lo = with_dflash ? (1.0 + 0.65 * (2.2 - 1.0)) : 1.0;
        mp.min_dram_bw_gbs_base_20tps = (20.0 * (mp.total_active_bytes_per_tok / 1e9)) / 0.56;
        mp.min_dram_bw_gbs_for_20tps  = mp.min_dram_bw_gbs_base_20tps / spec_lo;
        mp.min_cores_for_20tps        = 8;
        return mp;
    };

    // Case 1: 16 GB laptop -> InsufficientRam for 35B Q4
    {
        HardwareProfile hw;
        hw.cpu_brand           = "Intel Core i7-13700H";
        hw.isa_name            = "AVX2+FMA";
        hw.physical_cores      = 14;
        hw.logical_threads     = 20;
        hw.effective_cores     = 14;
        hw.numa_nodes          = 1;
        hw.single_socket_cores = 14;
        hw.l3_cache_mib        = 24.0;
        hw.total_ram_gib       = 16.0;
        hw.avail_ram_gib       = 11.5;
        hw.true_dram_bw_gbs    = 58.0;
        hw.best_bw_threads     = 8;
        hw.peak_gflops_est     = 504.0;

        const BridgeReport rep = evaluate_hardware_model_bridge(hw, make_qwen4_profile(true), 20.0);
        std::printf("  [Case 1: 16GB Laptop] verdict=%s advice=%s\n",
                    bridge_verdict_name(rep.verdict), rep.advice.c_str());
        CHECK(rep.verdict == BridgeVerdict::InsufficientRam, "16 GB laptop must return InsufficientRam");
        CHECK(!rep.advice.empty(), "InsufficientRam provides plain-English advice");
    }

    // Case 2: Weak 25 GB/s DDR4 -> UnderSpec (< 20 tok/s)
    {
        HardwareProfile hw;
        hw.cpu_brand           = "Intel Xeon E5-2660 v4";
        hw.isa_name            = "AVX2+FMA";
        hw.physical_cores      = 14;
        hw.logical_threads     = 28;
        hw.effective_cores     = 14;
        hw.numa_nodes          = 1;
        hw.single_socket_cores = 14;
        hw.l3_cache_mib        = 35.0;
        hw.total_ram_gib       = 64.0;
        hw.avail_ram_gib       = 52.0;
        hw.true_dram_bw_gbs    = 25.0;
        hw.best_bw_threads     = 12;
        hw.peak_gflops_est     = 504.0;

        const BridgeReport rep = evaluate_hardware_model_bridge(hw, make_qwen4_profile(false), 20.0);
        std::printf("  [Case 2: 25 GB/s DDR4] verdict=%s est=%.1f-%.1f tok/s advice=%s\n",
                    bridge_verdict_name(rep.verdict), rep.est_decode_tps_low, rep.est_decode_tps_high,
                    rep.advice.c_str());
        CHECK(rep.verdict == BridgeVerdict::UnderSpec, "25 GB/s DDR4 without DFlash2 must return UnderSpec");
        CHECK(rep.est_decode_tps_high < 20.0, "UnderSpec est_decode_tps_high < 20 tok/s");
        CHECK(!rep.advice.empty(), "UnderSpec provides plain-English advice");
    }

    // Case 3: Consumer Ryzen 9 7900X (12C, 63 GB/s DDR5, AVX-512 VNNI) + Qwen4-35B-A3B UD-Q4_K_M + DFlash2
    // Base (no-spec) is ~15.0-19.3 tok/s (<20), while Spec Est is ~26.7-42.5 tok/s -> spec-dependent ESTIMATED PASS!
    // Calibrated AVX-512 VNNI prefill must land right around 150-190 tok/s (~16-20s 3K TTFT)!
    {
        HardwareProfile hw;
        hw.cpu_brand           = "AMD Ryzen 9 7900X 12-Core Processor";
        hw.isa_name            = "AVX-512 VNNI";
        hw.physical_cores      = 12;
        hw.logical_threads     = 24;
        hw.effective_cores     = 12;
        hw.numa_nodes          = 1;
        hw.single_socket_cores = 12;
        hw.l3_cache_mib        = 64.0;
        hw.total_ram_gib       = 64.0;
        hw.avail_ram_gib       = 52.0;
        hw.true_dram_bw_gbs    = 63.0;
        hw.best_bw_threads     = 12;
        hw.peak_gflops_est     = hw_detail::estimate_peak_gflops(hw.isa_name, hw.effective_cores);
        hw.ssd_seq_mbs         = 5200.0;
        hw.ssd_rand_4k_us      = 42.0;

        const BridgeReport rep = evaluate_hardware_model_bridge(hw, make_qwen4_profile(true), 20.0);
        const std::string banner = rep.summary_banner();
        std::printf("%s", banner.c_str());

        CHECK(rep.verdict == BridgeVerdict::Pass, "Ryzen 9 7900X + Qwen4 + DFlash2 must Pass");
        CHECK(rep.spec_dependent_pass, "Ryzen 9 7900X pass is explicitly flagged spec_dependent_pass");
        CHECK(rep.est_base_tps_low > 12.0 && rep.est_base_tps_high < 20.0,
              "Base Est (no-spec) cleanly separated from Spec Est");
        CHECK(std::fabs(rep.spec_mult_low - 1.78) < 1e-6 && std::fabs(rep.spec_mult_high - 2.20) < 1e-6,
              "sibling_dflash net multiplier range is exact 1.78-2.20x");
        CHECK(std::fabs(rep.est_decode_tps_low - rep.est_base_tps_low * rep.spec_mult_low) < 1e-6,
              "Spec Est low == Base Est low * spec_mult_low");
        CHECK(std::fabs(rep.est_decode_tps_high - rep.est_base_tps_high * rep.spec_mult_high) < 1e-6,
              "Spec Est high == Base Est high * spec_mult_high");
        CHECK(rep.est_decode_tps_low >= 22.0 && rep.est_decode_tps_high <= 45.0,
              "Ryzen 9 7900X spec decode estimate in realistic ~23-38 tok/s band");
        CHECK(rep.est_prefill_tps >= 150.0 && rep.est_prefill_tps <= 195.0,
              "Ryzen 9 7900X AVX-512 VNNI prefill calibrated to ~150-195 tok/s");
        CHECK(rep.est_ttft_3k_sec >= 15.0 && rep.est_ttft_3k_sec <= 21.0,
              "Ryzen 9 7900X 3K TTFT calibrated to ~15-21 s");
        CHECK(rep.recommended_threads == 12, "Ryzen 9 7900X recommends 12 threads");
        CHECK(rep.recommended_slots >= 2, "64 GiB RAM allows >= 2 concurrent slots");
        CHECK(banner.find("ROOFLINE ESTIMATE") != std::string::npos, "banner marks ROOFLINE ESTIMATE");
        CHECK(banner.find("ESTIMATED PASS (spec-dependent") != std::string::npos,
              "banner prints ESTIMATED PASS (spec-dependent)");
        CHECK(banner.find("Base Est :") != std::string::npos, "banner prints Base Est");
        CHECK(banner.find("Spec Est :") != std::string::npos, "banner prints Spec Est");
        CHECK(banner.find("--threads 12") != std::string::npos, "banner prints launch --threads");
        CHECK(banner.find("32.99 GiB disk (22.26 GiB weights + 10.73 GiB SSD Engram)") != std::string::npos,
              "banner prints exact weights + SSD Engram == disk footprint");
        CHECK(banner.find("RAM (w/ KV)") != std::string::npos, "banner prints separate RAM (w/ KV)");
    }

    // Case 4 (Tier 2 Semi-Enterprise Container): 2-socket 128p host w/ 30c cgroup EPYC 7763 (AVX2+FMA, 62 GB/s)
    // Must recommend 30 threads (NOT 15!), predict ~8-12 base / ~15-27 spec / ~55-85 prefill (real: 21.9 spec, 62.8 pf)!
    {
        HardwareProfile hw;
        hw.cpu_brand           = "AMD EPYC 7763 64-Core Processor (2S, 30c cgroup)";
        hw.isa_name            = "AVX2+FMA";
        hw.physical_cores      = 128;
        hw.logical_threads     = 256;
        hw.effective_cores     = 30;
        hw.numa_nodes          = 2;
        hw.single_socket_cores = hw_detail::compute_single_socket_cores(hw.physical_cores, hw.effective_cores, hw.numa_nodes);
        hw.l3_cache_mib        = 256.0;
        hw.total_ram_gib       = 256.0;
        hw.avail_ram_gib       = 180.0;
        hw.true_dram_bw_gbs    = 62.0;
        hw.best_bw_threads     = 24;
        hw.peak_gflops_est     = hw_detail::estimate_peak_gflops(hw.isa_name, hw.effective_cores);

        const BridgeReport rep = evaluate_hardware_model_bridge(hw, make_qwen4_profile(true), 20.0);
        std::printf("  [Case 4: Tier-2 EPYC 7763 30c] verdict=%s rec_threads=%d (single_socket=%d) "
                    "base=%.1f-%.1f spec=%.1f-%.1f prefill=%.1f tok/s\n",
                    bridge_verdict_name(rep.verdict), rep.recommended_threads, hw.single_socket_cores,
                    rep.est_base_tps_low, rep.est_base_tps_high,
                    rep.est_decode_tps_low, rep.est_decode_tps_high, rep.est_prefill_tps);
        CHECK(hw.single_socket_cores == 30, "2-socket 128p/30c container single_socket_cores == 30 (NOT 15!)");
        CHECK(rep.recommended_threads == 30, "Tier-2 EPYC 7763 30c container recommends 30 threads (NOT 15!)");
        CHECK(rep.dram_eff_low < 0.50 && rep.dram_eff_high < 0.60, "AVX2+FMA uses honest 42-54% DRAM eff");
        CHECK(rep.est_base_tps_low >= 7.5 && rep.est_base_tps_high <= 13.5,
              "Tier-2 EPYC 7763 base decode calibrated to ~8-13 tok/s (real ~10.5)");
        CHECK(rep.est_decode_tps_low >= 14.0 && rep.est_decode_tps_high <= 28.0,
              "Tier-2 EPYC 7763 spec decode calibrated to ~15-27 tok/s (real 21.9)");
        CHECK(rep.est_prefill_tps >= 55.0 && rep.est_prefill_tps <= 85.0,
              "Tier-2 EPYC 7763 AVX2 prefill calibrated to ~55-85 tok/s (real 62.8)");
    }

    // Case 5 (Tier 3 Datacenter KVM): 48C KVM EPYC 9474F (AVX-512 VNNI, 300 GB/s true, fake 16 MiB sysfs L3)
    // Must Pass (non-spec-dependent!), predict ~20-30 base / ~36-66 spec / ~220-320 prefill (real: 22.2/55.5-58.4/271.1)!
    {
        HardwareProfile hw;
        hw.cpu_brand           = "AMD EPYC 9474F 48-Core Processor (KVM)";
        hw.isa_name            = "AVX-512 VNNI";
        hw.physical_cores      = 48;
        hw.logical_threads     = 48;
        hw.effective_cores     = 48;
        hw.numa_nodes          = 1;
        hw.single_socket_cores = hw_detail::compute_single_socket_cores(hw.physical_cores, hw.effective_cores, hw.numa_nodes);
        hw.l3_cache_mib        = 16.0; // KVM under-reported L3!
        hw.total_ram_gib       = 192.0;
        hw.avail_ram_gib       = 160.0;
        hw.true_dram_bw_gbs    = 300.0;
        hw.best_bw_threads     = 48;
        hw.peak_gflops_est     = hw_detail::estimate_peak_gflops(hw.isa_name, hw.effective_cores);

        const size_t kvm_probe_b = hw_detail::choose_dram_probe_bytes(hw.l3_cache_mib, hw.avail_ram_gib, hw.effective_cores);
        const BridgeReport rep = evaluate_hardware_model_bridge(hw, make_qwen4_profile(true), 20.0);
        const std::string banner = rep.summary_banner();
        std::printf("  [Case 5: Tier-3 KVM EPYC 9474F 48C] verdict=%s spec_dep=%d rec_threads=%d probe=%zu MiB "
                    "base=%.1f-%.1f spec=%.1f-%.1f prefill=%.1f tok/s\n",
                    bridge_verdict_name(rep.verdict), rep.spec_dependent_pass ? 1 : 0,
                    rep.recommended_threads, static_cast<size_t>(kvm_probe_b / (1024ULL * 1024ULL)),
                    rep.est_base_tps_low, rep.est_base_tps_high,
                    rep.est_decode_tps_low, rep.est_decode_tps_high, rep.est_prefill_tps);
        CHECK(kvm_probe_b >= 512ULL * 1024ULL * 1024ULL, "KVM 48C EPYC DRAM probe buffer >= 512 MiB");
        CHECK(rep.verdict == BridgeVerdict::Pass, "Tier-3 EPYC 9474F 48C must Pass");
        CHECK(!rep.spec_dependent_pass, "Tier-3 EPYC 9474F base clears 20 tok/s -> not spec-dependent");
        CHECK(banner.find("ESTIMATED PASS (target >=") != std::string::npos,
              "non-spec-dependent banner prints ESTIMATED PASS (target >= ...)");
        CHECK(rep.est_base_tps_low >= 19.0 && rep.est_base_tps_high <= 32.0,
              "Tier-3 EPYC 9474F base decode calibrated to ~20-30 tok/s (real 22.2)");
        CHECK(rep.est_decode_tps_low >= 35.0 && rep.est_decode_tps_high <= 66.0,
              "Tier-3 EPYC 9474F spec decode calibrated to ~37-62 tok/s (real 55.5-58.4)");
        CHECK(rep.est_prefill_tps >= 220.0 && rep.est_prefill_tps <= 320.0,
              "Tier-3 EPYC 9474F prefill calibrated to ~220-320 tok/s (real 271.1)");
    }

    // Case 6: Dual-socket noisy 128-core bare-metal EPYC -> clamps recommended_threads to <= single_socket_cores (64)!
    {
        HardwareProfile hw;
        hw.cpu_brand           = "AMD EPYC 7763 64-Core Processor (2S Bare-Metal)";
        hw.isa_name            = "AVX2+FMA";
        hw.physical_cores      = 128;
        hw.logical_threads     = 256;
        hw.effective_cores     = 96;
        hw.numa_nodes          = 2;
        hw.single_socket_cores = hw_detail::compute_single_socket_cores(hw.physical_cores, hw.effective_cores, hw.numa_nodes);
        hw.l3_cache_mib        = 512.0;
        hw.total_ram_gib       = 256.0;
        hw.avail_ram_gib       = 220.0;
        hw.true_dram_bw_gbs    = 140.0;
        hw.best_bw_threads     = 80; // noisy dual-socket sweep peaked past single-socket!
        hw.peak_gflops_est     = hw_detail::estimate_peak_gflops(hw.isa_name, hw.effective_cores);

        const BridgeReport rep = evaluate_hardware_model_bridge(hw, make_qwen4_profile(true), 20.0);
        CHECK(hw.single_socket_cores == 64, "2-socket 128p/96c bare-metal clamps single_socket_cores to 64");
        CHECK(rep.recommended_threads == 64, "Dual-socket noisy sweep clamps recommended_threads to NUMA-clean 64");
    }
}

int main() {
    test_t1_hardware_probe();
    test_t2_gguf_model_profile();
    test_t3_bridge_verdicts();

    if (g_failures == 0) {
        std::printf("\n[PASS] test_cpu_model_bridge: ALL checks passed (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] test_cpu_model_bridge: %d failure(s)\n", g_failures);
    return 1;
}
