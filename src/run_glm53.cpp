// run_glm53.cpp — Isolated translation unit for GLM-5.3-Flash (321B-A18B, glm5-next) Pure Vulkan 1.2 + AVX-512 Engine
#include "cli_dispatch.hpp"
#include "embedded_spv.hpp"
#include "engine/tiered_common.hpp"
#include "engine/tiered_glm53_engine.hpp"
#include "server/tiered_http.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

int run_glm53(const CliOptions& opt) {
    orochi::glm53::TieredGlm53Engine glm_eng;
    int glm_ctx = (opt.ctx > 0) ? opt.ctx : 32768;
    if (!glm_eng.load(opt.spec,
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
                      iq_gemv_q2k_spv, iq_gemv_q2k_spv_len,
                      iq_gemv_q3k_spv, iq_gemv_q3k_spv_len,
                      iq_gemm_q2k_spv, iq_gemm_q2k_spv_len,
                      iq_gemm_q3k_spv, iq_gemm_q3k_spv_len,
                      iq_glm53_ops_spv, iq_glm53_ops_spv_len,
                      opt.threads, glm_ctx)) {
        return 1;
    }
    if (opt.run_selftest) {
        if (!glm_eng.run_kernel_selftest()) {
            std::fprintf(stderr, "[GLM53 ERR] Kernel selftest FAILED!\n");
            return 1;
        }
    }
    auto format_glm53_msgs = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) -> std::string {
        return glm_eng.format_chat(msgs, thinking);
    };
    if (opt.port > 0) {
        const double vram_gib = glm_eng.vram_gib();
        const std::string mlabel = "GLM-5.3-Flash (321B-A18B, glm5-next)";
        char hbuf[512];
        std::snprintf(hbuf, sizeof(hbuf),
            "{\"status\":\"ok\",\"version\":\"" OROCHI_VERSION "\",\"moloch\":\"0.1\",\"model\":\"%s\",\"arch\":\"glm5-next\",\"vram_gib\":%.2f,\"max_ctx\":%d,\"active_experts\":%d,\"kda_layers\":%d,\"dsa_layers\":%d,\"indexer_kpool\":%d,\"indexer_topk\":%d,\"hc_mult\":%d,\"cuda_pct\":0,\"dp4a\":false,\"prefill_b\":%d}",
            mlabel.c_str(), vram_gib, glm_eng.max_ctx(), glm_eng.gcfg.n_expert_used,
            glm_eng.n_kda, glm_eng.n_dsa, glm_eng.gcfg.indexer_kpool, glm_eng.gcfg.indexer_top_k,
            glm_eng.gcfg.hc_mult, orochi::glm53::TieredGlm53Engine::MAX_BATCH);

        uint64_t total_disk_bytes = 0;
        for (size_t sz : glm_eng.shards.shard_sizes) total_disk_bytes += (uint64_t)sz;

        TieredHttpAdapter hk;
        hk.host = opt.host;
        hk.port = opt.port;
        hk.mlabel = mlabel;
        hk.chat_id = "chatcmpl-glm53";
        hk.health_json = hbuf;
        hk.size_bytes = total_disk_bytes;
        hk.max_ctx = glm_eng.max_ctx();
        hk.vram_gib = vram_gib;
        hk.total_vram_gib = (double)glm_eng.vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0);
        hk.format_msgs = format_glm53_msgs;
        hk.count_tokens = [&](const std::string& fp) -> int { return (int)glm_eng.shards.tok.encode(fp).size(); };
        hk.set_temp = [&](float t) { glm_eng.samp_temp = t; };
        hk.reset_state = [&]() { glm_eng.reset_state(); };
        hk.generate_stream = [&](const std::string& fp, int mt,
                                 std::function<bool(const std::string&, int, double)> on_p,
                                 std::function<bool(int, int)> on_pf,
                                 double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
            return glm_eng.generate_stream(fp, mt, std::move(on_p), std::move(on_pf), pf_tps, dec_tps, gtok, ptok, heos);
        };
        return serve_tiered_http(hk);
    }
    if (!opt.prompt.empty()) {
        if (opt.temp_set) glm_eng.samp_temp = opt.temp;
        int gen_n = (opt.max_tok > 0) ? std::min(opt.max_tok, glm_ctx) : 128;
        std::string fp = format_glm53_msgs({{"user", opt.prompt}}, false);
        double pf_tps = 0.0, dec_tps = 0.0;
        int gtok = 0, ptok = 0;
        glm_eng.generate_stream(fp, gen_n,
            [](const std::string& s, int, double) {
                std::fwrite(s.data(), 1, s.size(), stdout);
                std::fflush(stdout);
                return true;
            },
            nullptr, pf_tps, dec_tps, gtok, &ptok);
        std::printf("\n");
    }
    return 0;
}

} // namespace orochi
