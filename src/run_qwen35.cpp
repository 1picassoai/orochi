// run_qwen35.cpp — Isolated translation unit for Qwen3.5-397B-A17B Pure Vulkan 1.2 + AVX-512 Engine
#include "cli_dispatch.hpp"
#include "embedded_spv.hpp"
#include "engine/tiered_common.hpp"
#include "engine/tiered_qwen35_engine.hpp"
#include "server/tiered_http.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

int run_qwen35(const CliOptions& opt) {
    orochi::qwen35::TieredQwen35Engine q35_eng;
    int q35_ctx = (opt.ctx > 0) ? opt.ctx : 32768;
    if (!q35_eng.load(opt.spec,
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
                      iq_qwen35_ops_spv, iq_qwen35_ops_spv_len,
                      opt.threads, q35_ctx,
                      iq_gemv_q2k_spv, iq_gemv_q2k_spv_len,
                      iq_gemv_q3k_spv, iq_gemv_q3k_spv_len,
                      iq_gemm_q2k_spv, iq_gemm_q2k_spv_len,
                      iq_gemm_q3k_spv, iq_gemm_q3k_spv_len)) {
        return 1;
    }
    if (opt.run_selftest) {
        if (!q35_eng.run_kernel_selftest()) {
            std::fprintf(stderr, "[QWEN35 ERR] Kernel selftest FAILED!\n");
            return 1;
        }
    }
    auto format_q35_msgs = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) -> std::string {
        std::string out;
        bool has_sys = false;
        for (const auto& m : msgs) {
            if (m.first == "system" && !m.second.empty()) {
                out += "<|im_start|>system\n" + m.second + "<|im_end|>\n";
                has_sys = true;
                break;
            }
        }
        if (!has_sys) out += "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n";
        bool had_user = false;
        for (const auto& m : msgs) {
            if (m.first == "system") continue;
            if (m.first == "user") {
                out += "<|im_start|>user\n" + m.second + "<|im_end|>\n";
                had_user = true;
            } else if (m.first == "assistant") {
                out += "<|im_start|>assistant\n" + orochi::tiered::strip_think_blocks(m.second) + "<|im_end|>\n";
            }
        }
        if (!had_user) out += "<|im_start|>user\nHello!<|im_end|>\n";
        out += thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        return out;
    };
    if (opt.port > 0) {
        const double vram_gib = (double)q35_eng.vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0);
        const std::string mlabel = "Qwen3.5-397B-A17B (UD-IQ2_XXS)";
        char hbuf[512];
        std::snprintf(hbuf, sizeof(hbuf),
            "{\"status\":\"ok\",\"version\":\"" OROCHI_VERSION "\",\"moloch\":\"0.1\",\"model\":\"%s\",\"vram_gib\":%.2f,\"max_ctx\":%d,\"active_experts\":%d,\"cuda_pct\":0,\"drop_thinking\":true,\"dp4a\":false,\"prefill_b\":%d}",
            mlabel.c_str(), vram_gib, q35_eng.max_ctx_limit, q35_eng.shards.cfg.n_expert_used,
            orochi::qwen35::TieredQwen35Engine::MAX_BATCH);
        TieredHttpAdapter hk;
        hk.host = opt.host; hk.port = opt.port; hk.mlabel = mlabel; hk.chat_id = "chatcmpl-q35";
        hk.health_json = hbuf; hk.size_bytes = 114872940736ULL;
        hk.max_ctx = q35_eng.max_ctx_limit; hk.vram_gib = vram_gib;
        hk.total_vram_gib = (double)q35_eng.vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0);
        hk.format_msgs = format_q35_msgs;
        hk.count_tokens = [&](const std::string& fp) -> int { return (int)q35_eng.shards.tok.encode(fp).size(); };
        hk.set_temp = [&](float t) { q35_eng.samp_temp = t; };
        hk.reset_state = [&]() { q35_eng.reset_state(); };
        hk.generate_stream = [&](const std::string& fp, int mt,
                                 std::function<bool(const std::string&, int, double)> on_p,
                                 std::function<bool(int, int)> on_pf,
                                 double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
            return q35_eng.generate_stream(fp, mt, std::move(on_p), std::move(on_pf), pf_tps, dec_tps, gtok, ptok, heos);
        };
        return serve_tiered_http(hk);
    }
    if (!opt.prompt.empty()) {
        if (opt.temp_set) q35_eng.samp_temp = opt.temp;
        int gen_n = (opt.max_tok > 0) ? std::min(opt.max_tok, q35_ctx) : 128;
        std::string fp = format_q35_msgs({{"user", opt.prompt}}, false);
        double pf_tps = 0, dec_tps = 0; int gtok = 0, ptok = 0;
        q35_eng.generate_stream(fp, gen_n,
            [](const std::string& s, int, double) { std::fwrite(s.data(), 1, s.size(), stdout); std::fflush(stdout); return true; },
            nullptr, pf_tps, dec_tps, gtok, &ptok);
        std::printf("\n");
    }
    return 0;
}

} // namespace orochi
