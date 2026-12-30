// run_kimi1t.cpp — Isolated translation unit for Kimi-K2 / K2.5 (1T) & DeepSeek-R1 / V3 (671B) (`deepseek2`)
// Pure Vulkan 1.2 + AVX-512 4-Tier Engine (Zero CUDA · Zero Python · OpenAI/WebUI HTTP + CLI)
#include "cli_dispatch.hpp"
#include "embedded_spv.hpp"
#include "engine/tiered_common.hpp"
#include "engine/tiered_kimi_1t_engine.hpp"
#include "server/tiered_http.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

int run_kimi1t(const CliOptions& opt) {
    orochi::kimi1t::TieredKimi1tEngine eng;
    int ctx_len = (opt.ctx > 0) ? opt.ctx : 16384;
    if (!eng.load(opt.spec,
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
                  iq_kimi1t_ops_spv, iq_kimi1t_ops_spv_len,
                  iq_gemv_q2k_spv, iq_gemv_q2k_spv_len,
                  iq_gemv_q3k_spv, iq_gemv_q3k_spv_len,
                  iq_gemm_q2k_spv, iq_gemm_q2k_spv_len,
                  iq_gemm_q3k_spv, iq_gemm_q3k_spv_len,
                  opt.threads, ctx_len, opt.vram_reserve_gb)) {
        return 1;
    }

    if (opt.run_selftest) {
        if (!eng.run_kernel_selftest()) {
            std::fprintf(stderr, "[KIMI1T ERR] Kernel selftest FAILED!\n");
            return 1;
        }
    }

    const auto& C = eng.shards.cfg;
    const std::string mlabel = !C.model_name.empty()
        ? (C.model_name + (C.is_kimi_k2() ? " (1T · 384E MLA)" : " (671B · 256E MLA)"))
        : (C.is_kimi_k2() ? std::string("Kimi-K2 (1T · 384E MLA)") : std::string("DeepSeek-R1/V3 (671B · 256E MLA)"));

    auto format_msgs = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) -> std::string {
        return eng.format_chat(msgs, thinking);
    };

    if (opt.port > 0) {
        const double vram_gib = eng.vram_gib();
        char hbuf[512];
        std::snprintf(hbuf, sizeof(hbuf),
            "{\"status\":\"ok\",\"version\":\"" OROCHI_VERSION "\",\"arch\":\"deepseek2\",\"model\":\"%s\",\"vram_gib\":%.2f,\"max_ctx\":%d,\"n_expert\":%d,\"active_experts\":%d,\"n_head\":%d,\"cuda_pct\":0,\"mla_absorbed\":true}",
            mlabel.c_str(), vram_gib, eng.max_ctx_limit, C.n_expert, C.n_expert_used, C.n_head);

        TieredHttpAdapter hk;
        hk.host = opt.host;
        hk.port = opt.port;
        hk.mlabel = mlabel;
        hk.chat_id = C.is_kimi_k2() ? "chatcmpl-kimi1t" : "chatcmpl-dsv3";
        hk.health_json = hbuf;
        hk.size_bytes = eng.shards.total_disk_bytes();
        hk.max_ctx = eng.max_ctx_limit;
        hk.vram_gib = vram_gib;
        hk.total_vram_gib = (double)eng.vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0);
        hk.format_msgs = format_msgs;
        hk.count_tokens = [&](const std::string& fp) -> int { return (int)eng.shards.tok.encode(fp).size(); };
        hk.set_temp = [&](float t) { eng.samp_temp = t; };
        hk.reset_state = [&]() { eng.reset_state(); };
        hk.generate_stream = [&](const std::string& fp, int mt,
                                 std::function<bool(const std::string&, int, double)> on_p,
                                 std::function<bool(int, int)> on_pf,
                                 double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
            return eng.generate_stream(fp, mt, std::move(on_p), std::move(on_pf), pf_tps, dec_tps, gtok, ptok, heos);
        };
        return serve_tiered_http(hk);
    }

    if (!opt.prompt.empty()) {
        if (opt.temp_set) eng.samp_temp = opt.temp;
        int gen_n = (opt.max_tok > 0) ? std::min(opt.max_tok, ctx_len) : 128;
        std::string fp = format_msgs({{"user", opt.prompt}}, false);
        double pf_tps = 0.0, dec_tps = 0.0;
        int gtok = 0, ptok = 0;
        bool hit_eos = false;
        eng.generate_stream(fp, gen_n,
            [](const std::string& s, int, double) {
                std::fwrite(s.data(), 1, s.size(), stdout);
                std::fflush(stdout);
                return true;
            },
            nullptr, pf_tps, dec_tps, gtok, &ptok, &hit_eos);
        std::printf("\n[KIMI1T] ptok=%d pf=%.2f tok/s | gtok=%d dec=%.2f tok/s | eos=%d | VRAM=%.2f GiB\n",
                    ptok, pf_tps, gtok, dec_tps, hit_eos ? 1 : 0, eng.vram_gib());
    }
    return 0;
}

} // namespace orochi
