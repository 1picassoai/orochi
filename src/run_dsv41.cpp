// run_dsv41.cpp — Isolated translation unit for DeepSeek-V4.1-Flash-1214 (763B) Pure Vulkan 1.2 + AVX-512 Engine
#include "cli_dispatch.hpp"
#include "embedded_spv.hpp"
#include "engine/tiered_common.hpp"
#include "engine/tiered_moe_engine.hpp"
#include "server/tiered_http.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

int run_dsv41(const CliOptions& opt) {
    std::unique_ptr<StudentEngine> student;
    if (!opt.student_path.empty()) {
        student = create_student_engine(opt.student_path, opt.student_ctx, opt.threads, opt.use_cache);
        if (!student) {
            std::fprintf(stderr, "[MOLOCH ERR] Failed to initialize Student model: %s\n", opt.student_path.c_str());
            return 1;
        }
#ifndef _WIN32
        if (!std::getenv("OROCHI_VRAM_HEADROOM_MB")) {
            int hr_mb = std::max(1024, (int)(student->vram_gib() * 1024.0) + 1024);
            std::string hr_str = std::to_string(hr_mb);
            setenv("OROCHI_VRAM_HEADROOM_MB", hr_str.c_str(), 1);
            std::printf("[MOLOCH MemoryFabric] Co-resident VRAM budget: TinyBrain=%.2f GiB -> BigBrain headroom=%d MiB\n",
                        student->vram_gib(), hr_mb);
            std::fflush(stdout);
        }
#endif
    }

    orochi::dsv41::DeepSeek41Engine ds_eng;
    int ds_ctx = (opt.ctx > 0) ? opt.ctx : 262144;
    if (!ds_eng.load(opt.spec,
                     iq_gemv_q5k_spv, iq_gemv_q5k_spv_len,
                     iq_gemv_dense_spv, iq_gemv_dense_spv_len,
                     iq_gemv_q1_0_spv, iq_gemv_q1_0_spv_len,
                     iq_gemv_iq1_s_spv, iq_gemv_iq1_s_spv_len,
                     iq_elem_spv, iq_elem_spv_len,
                     iq_mla_attn_spv, iq_mla_attn_spv_len,
                     iq_gemv_q4_spv, iq_gemv_q4_spv_len,
                     iq_gemv_iq_ext_spv, iq_gemv_iq_ext_spv_len,
                     iq_mhc_spv, iq_mhc_spv_len,
                     iq_gemm_q4_spv, iq_gemm_q4_spv_len,
                     iq_gemm_dense_spv, iq_gemm_dense_spv_len,
                     iq_gemm_iq_spv, iq_gemm_iq_spv_len,
                     opt.ple_path, opt.threads, ds_ctx,
                     iq_gemv_q2k_spv, iq_gemv_q2k_spv_len,
                     iq_gemv_q3k_spv, iq_gemv_q3k_spv_len,
                     iq_gemm_q2k_spv, iq_gemm_q2k_spv_len,
                     iq_gemm_q3k_spv, iq_gemm_q3k_spv_len)) {
        return 1;
    }
    if (opt.run_selftest) {
        if (!ds_eng.run_kernel_selftest()) {
            std::fprintf(stderr, "[DSV41 ERR] Kernel selftest FAILED!\n");
            return 1;
        }
    }
    if (opt.port > 0) {
        const double ds_vram_gib = (double)ds_eng.vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0);
        const double stu_vram_gib = student ? student->vram_gib() : 0.0;
        const double vram_gib = ds_vram_gib + stu_vram_gib;
        const std::string mlabel = student
            ? ("MOLOCH SoC: " + student->label() + " + DeepSeek-V4.1 (763B)")
            : std::string("DeepSeek-V4.1-Flash-1214 (763B IQ1_S)");
        char hbuf[768];
        std::snprintf(hbuf, sizeof(hbuf),
            "{\"status\":\"ok\",\"version\":\"" OROCHI_VERSION "\",\"moloch\":\"0.1\",\"mode\":\"%s\",\"model\":\"%s\",\"student\":\"%s\",\"vram_gib\":%.2f,\"student_vram_gib\":%.2f,\"bigbrain_vram_gib\":%.2f,\"max_ctx\":%d,\"active_experts\":%d,\"cuda_pct\":0,\"engram\":%s,\"dspark\":%s,\"dp4a\":false,\"prefill_b\":64}",
            student ? "student-teacher-compiler" : "bigbrain-compiler",
            mlabel.c_str(), student ? student->label().c_str() : "",
            vram_gib, stu_vram_gib, ds_vram_gib,
            ds_eng.max_ctx_limit, ds_eng.shards.cfg.n_expert_used,
            ds_eng.shards.ple_fd >= 0 ? "true" : "false",
            ds_eng.dspark.loaded ? "true" : "false");
        auto format_dsv41_msgs = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) -> std::string {
            std::string sys = "You are a helpful AI assistant. Respond in English.";
            for (const auto& m : msgs) if (m.first == "system" && !m.second.empty()) sys = m.second;
            std::string out = "<｜begin▁of▁sentence｜><｜System｜>";
            if (thinking) out += "Reasoning Effort: 80 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            out += sys;
            bool had_turn = false;
            for (const auto& m : msgs) {
                if (m.first == "system") continue;
                if (m.first == "user") { out += "<｜User｜>" + m.second; had_turn = true; }
                else if (m.first == "assistant") out += "<｜Assistant｜></think>" + orochi::tiered::strip_think_blocks(m.second) + "<｜end▁of▁sentence｜>";
            }
            if (!had_turn) out += "<｜User｜>Hello!";
            out += thinking ? "<｜Assistant｜><think>" : "<｜Assistant｜></think>";
            return out;
        };
        TieredHttpAdapter hk;
        hk.host = opt.host; hk.port = opt.port; hk.mlabel = mlabel; hk.chat_id = "chatcmpl-dsv41";
        hk.health_json = hbuf; hk.size_bytes = 111500000000ULL;
        hk.max_ctx = ds_eng.max_ctx_limit; hk.vram_gib = vram_gib;
        hk.total_vram_gib = (double)ds_eng.vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0);
        hk.dspark_active = ds_eng.dspark.loaded;
        hk.engram_active = (ds_eng.shards.ple_fd >= 0);
        hk.format_msgs = format_dsv41_msgs;
        hk.count_tokens = [&](const std::string& fp) -> int { return (int)ds_eng.shards.tok.encode(fp).size(); };
        hk.set_temp = [&](float t) { ds_eng.samp_temp = t; };
        hk.reset_state = [&]() { ds_eng.reset_kv(); if (student) student->reset_state(); };
        hk.generate_stream = [&](const std::string& fp, int mt,
                                 std::function<bool(const std::string&, int, double)> on_p,
                                 std::function<bool(int, int)> on_pf,
                                 double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
            double vpct = 0, rgib = 0;
            return ds_eng.generate_stream(fp, mt, std::move(on_p), std::move(on_pf),
                                          pf_tps, dec_tps, vpct, rgib, gtok, true, ptok, heos);
        };
        if (student) {
            hk.student_active = true;
            hk.student_label = student->label();
            hk.student_vram_gib = stu_vram_gib;
            hk.student_format_msgs = [&](const std::vector<std::pair<std::string, std::string>>& m, bool th) {
                return student->format_msgs(m, th);
            };
            hk.student_set_temp = [&](float t) { student->set_temp(t); };
            hk.student_reset_state = [&]() { student->reset_state(); };
            hk.student_generate_stream = [&](const std::string& fp, int mt,
                                             std::function<bool(const std::string&, int, double)> on_p,
                                             std::function<bool(int, int)> on_pf,
                                             double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
                return student->generate_stream(fp, mt, std::move(on_p), std::move(on_pf),
                                                pf_tps, dec_tps, gtok, ptok, heos);
            };
        }
        return serve_tiered_http(hk);
    }
    if (!opt.prompt.empty()) {
        if (opt.temp_set) ds_eng.samp_temp = opt.temp;
        int gen_n = (opt.max_tok > 0) ? std::min(opt.max_tok, ds_ctx) : 128;
        for (int rep = 0; rep < opt.dec_repeat; ++rep) {
            if (opt.dec_repeat > 1) std::printf("\n=== PASS %d/%d ===\n", rep + 1, opt.dec_repeat);
            ds_eng.generate(opt.prompt, gen_n, true);
        }
    }
    return 0;
}

} // namespace orochi
