// run_mgpu.cpp — Multi-GPU Pure-Vulkan Tensor & Pipeline Parallelism CLI & OpenAI HTTP Server Entrypoint
// Supports:
//   orochi run   <model.gguf> --gpus 0,1,2,3|all [--tp|--pp|--mode tp|pp] --prompt "..."
//   orochi serve <model.gguf> --gpus 0,1,2,3|all [--tp|--pp|--mode tp|pp] [--host 127.0.0.1] [--port 8080]
#include "cli_dispatch.hpp"
#include "embedded_spv.hpp"
#include "engine/mgpu/pipeline_runner.hpp"
#include "engine/mgpu/speculative_runner.hpp"
#include "engine/mgpu/tp_runner.hpp"
#include "server/tiered_http.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

namespace {

std::string format_mgpu_chat(const BpeTokenizer& tok,
                             const std::vector<std::pair<std::string, std::string>>& msgs,
                             bool thinking) {
    // Llama-3 / Llama-3.1 / Llama-3.3 chat template
    if (tok.token_to_id("<|start_header_id|>") >= 0 && tok.token_to_id("<|eot_id|>") >= 0) {
        std::string s = (tok.token_to_id("<|begin_of_text|>") >= 0) ? "<|begin_of_text|>" : "";
        for (const auto& m : msgs) {
            s += "<|start_header_id|>" + m.first + "<|end_header_id|>\n\n" + m.second + "<|eot_id|>";
        }
        s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return s;
    }
    // Qwen2 / Qwen3 ChatML template
    if (tok.token_to_id("<|im_start|>") >= 0) {
        bool has_think = (tok.token_to_id("<think>") >= 0 && tok.token_to_id("</think>") >= 0);
        std::string s;
        for (const auto& m : msgs) {
            s += "<|im_start|>" + m.first + "\n";
            if (m.first == "assistant") s += orochi::tiered::strip_think_blocks(m.second);
            else                        s += m.second;
            s += "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        if (has_think) s += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
        return s;
    }
    // Gemma-2 / Gemma-3 chat template
    if (tok.token_to_id("<start_of_turn>") >= 0 && tok.token_to_id("<end_of_turn>") >= 0) {
        std::string s = (tok.token_to_id("<bos>") >= 0) ? "<bos>" : "";
        for (const auto& m : msgs) {
            std::string role = (m.first == "assistant") ? "model" : m.first;
            s += "<start_of_turn>" + role + "\n" + m.second + "<end_of_turn>\n";
        }
        s += "<start_of_turn>model\n";
        return s;
    }
    // Mistral [INST] template
    if (tok.token_to_id("[INST]") >= 0) {
        std::string s = (tok.token_to_id("<s>") >= 0) ? "<s>" : "";
        std::string sys_txt;
        for (const auto& m : msgs) {
            if (m.first == "system") { sys_txt = m.second; continue; }
            if (m.first == "user") {
                s += "[INST] ";
                if (!sys_txt.empty()) { s += sys_txt + "\n\n"; sys_txt.clear(); }
                s += m.second + " [/INST]";
            } else if (m.first == "assistant") {
                s += m.second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
            }
        }
        return s;
    }
    // Clean generic fallback
    std::string s;
    for (const auto& m : msgs) s += m.first + ": " + m.second + "\n";
    return s + "assistant: ";
}

void print_mgpu_usage(const char* prog) {
    std::printf("OROCHI Multi-GPU Pure-Vulkan Tensor & Pipeline Parallelism (0%% CUDA · 0%% Python · Zero-Host-Mirror)\n");
    std::printf("Usage:\n");
    std::printf("  %s run   <model.gguf|dir> --gpus 0,1,2,3|all [--tp|--pp|--mode tp|pp] --prompt \"...\" [--max-tokens 256] [--ctx 8192] [--temp 0.0]\n", prog);
    std::printf("  %s serve <model.gguf|dir> --gpus 0,1,2,3|all [--tp|--pp|--mode tp|pp] [--host 127.0.0.1] [--port 8080] [--ctx 8192] [--temp 0.6]\n", prog);
}

} // namespace

int run_mgpu_cli(int argc, char** argv) {
    std::string subcmd;
    std::string model_path;
    std::string gpus_spec = "all";
    std::string draft_path;
    std::string draft_gpu_spec = "0";
    int spec_k = 6;
    std::string prompt;
    std::string host = "127.0.0.1";
    int port = 0;
    int ctx = 8192;
    int max_tokens = 256;
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    bool raw_prompt = false;
    bool use_tp = false;

    int i = 1;
    if (i < argc && (std::string(argv[i]) == "run" || std::string(argv[i]) == "serve")) {
        subcmd = argv[i++];
        if (i < argc && argv[i][0] != '-') model_path = argv[i++];
    }
    if (subcmd == "serve") port = 8080;

    for (; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-h" || a == "--help")) { print_mgpu_usage(argv[0]); return 0; }
        else if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--gpus" && i + 1 < argc) gpus_spec = argv[++i];
        else if (a == "--tp") use_tp = true;
        else if (a == "--pp") use_tp = false;
        else if (a == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "tp" || m == "TP" || m == "tensor") use_tp = true;
            else if (m == "pp" || m == "PP" || m == "pipeline") use_tp = false;
        }
        else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
        else if (a == "--draft-gpu" && i + 1 < argc) draft_gpu_spec = argv[++i];
        else if (a == "--spec-k" && i + 1 < argc) {
            spec_k = std::max(mgpu::SpeculativeMgpuRunner::MIN_SPEC_K,
                              std::min(mgpu::SpeculativeMgpuRunner::MAX_SPEC_K, std::atoi(argv[++i])));
        }
        else if ((a == "--prompt" || a == "-p") && i + 1 < argc) prompt = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if ((a == "--ctx" || a == "-c" || a == "--ctx-size" || a == "--max-ctx") && i + 1 < argc) ctx = std::atoi(argv[++i]);
        else if ((a == "--max-tokens" || a == "-n" || a == "--n-predict") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::strtof(argv[++i], nullptr);
        else if (a == "--top-p" && i + 1 < argc) top_p = std::strtof(argv[++i], nullptr);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
        else if (a == "--raw") raw_prompt = true;
    }

    if (model_path.empty()) {
        print_mgpu_usage(argv[0]);
        return 1;
    }

    mgpu::MgpuShaderPack shaders;
    shaders.gemv_q5k    = {iq_gemv_q5k_spv,    iq_gemv_q5k_spv_len};
    shaders.gemv_dense  = {iq_gemv_dense_spv,  iq_gemv_dense_spv_len};
    shaders.gemv_q4     = {iq_gemv_q4_spv,     iq_gemv_q4_spv_len};
    shaders.gemv_q1_0   = {iq_gemv_q1_0_spv,   iq_gemv_q1_0_spv_len};
    shaders.gemv_iq1_s  = {iq_gemv_iq1_s_spv,  iq_gemv_iq1_s_spv_len};
    shaders.gemv_iq_ext = {iq_gemv_iq_ext_spv, iq_gemv_iq_ext_spv_len};
    shaders.gemv_k23      = {mgpu_gemv_k23_spv,      mgpu_gemv_k23_spv_len};
    shaders.gemv_k24_dp4a = {mgpu_gemv_k24_dp4a_spv, mgpu_gemv_k24_dp4a_spv_len};
    shaders.gemm_dense  = {iq_gemm_dense_spv,  iq_gemm_dense_spv_len};
    shaders.gemm_iq     = {iq_gemm_iq_spv,     iq_gemm_iq_spv_len};
    shaders.gemm_q4     = {iq_gemm_q4_spv,     iq_gemm_q4_spv_len};
    shaders.gemm_k23    = {mgpu_gemm_k23_spv,  mgpu_gemm_k23_spv_len};
    shaders.ops         = {mgpu_ops_spv,       mgpu_ops_spv_len};
    shaders.attn_gqa    = {mgpu_attn_gqa_spv,  mgpu_attn_gqa_spv_len};

    // ---- True Multi-GPU Tensor Parallelism Mode (--tp / --mode tp) ----
    if (use_tp) {
        mgpu::TensorParallelRunner tp;
        tp.samp_temp  = temp;
        tp.samp_top_p = top_p;
        tp.samp_top_k = top_k;

        if (!tp.load(model_path, gpus_spec, ctx, shaders)) {
            return 1;
        }

        auto format_msgs = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) -> std::string {
            return format_mgpu_chat(tp.streamer.tok, msgs, thinking);
        };

        if (port > 0) {
            const std::string mlabel = tp.streamer.cfg.model_name;
            double rss_g = 0.0, hwm_g = 0.0;
            mgpu::read_proc_mem_gib(rss_g, hwm_g);
            char hbuf[768];
            std::snprintf(hbuf, sizeof(hbuf),
                "{\"status\":\"ok\",\"version\":\"" OROCHI_VERSION "\",\"mode\":\"mgpu-tp\",\"gpus\":%zu,\"tp\":%zu,"
                "\"model\":\"%s\",\"vram_gib\":%.2f,\"total_vram_gib\":%.2f,"
                "\"host_rss_gib\":%.3f,\"host_hwm_gib\":%.3f,\"max_ctx\":%d,\"cuda_pct\":0,\"prefill_b\":%u}",
                tp.gpus.size(), tp.gpus.size(), mlabel.c_str(),
                tp.total_alloc_vram_gib,
                (double)tp.plan.total_vram_bytes / 1073741824.0,
                rss_g, hwm_g, tp.plan.effective_ctx,
                mgpu::TensorParallelRunner::MAX_BATCH);

            TieredHttpAdapter hk;
            hk.host = host;
            hk.port = port;
            hk.mlabel = mlabel;
            hk.chat_id = "chatcmpl-orochi-tp";
            hk.health_json = hbuf;
            hk.size_bytes = tp.streamer.total_disk_bytes;
            hk.max_ctx = tp.plan.effective_ctx;
            hk.vram_gib = tp.total_alloc_vram_gib;
            hk.total_vram_gib = (double)tp.plan.total_vram_bytes / 1073741824.0;
            hk.format_msgs = format_msgs;
            hk.set_temp = [&](float t) { tp.samp_temp = t; };
            hk.reset_state = [&]() { tp.reset_state(); };
            hk.generate_stream = [&](const std::string& fp, int mt,
                                     std::function<bool(const std::string&, int, double)> on_p,
                                     std::function<bool(int, int)> on_pf,
                                     double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
                return tp.generate_stream(fp, mt, std::move(on_p), std::move(on_pf),
                                          pf_tps, dec_tps, gtok, ptok, heos);
            };
            return serve_tiered_http(hk);
        }

        if (prompt.empty()) {
            prompt = "Explain in two sentences what tensor parallelism across 4 GPUs does.";
        }
        std::string fp = raw_prompt ? prompt : format_msgs({{"user", prompt}}, false);
        double pf_tps = 0.0, dec_tps = 0.0;
        int gtok = 0, ptok = 0;
        bool hit_eos = false;

        tp.generate_stream(fp, max_tokens,
            [](const std::string& piece, int, double) {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                return true;
            },
            nullptr, pf_tps, dec_tps, gtok, &ptok, &hit_eos);

        double rss_g = 0.0, hwm_g = 0.0;
        mgpu::read_proc_mem_gib(rss_g, hwm_g);
        std::printf("\n\n[TP STATS] GPUs=%zu (TP) | VRAM=%.2f/%.2f GiB | Host VmRSS=%.3f GiB | Peak VmHWM=%.3f GiB\n",
                    tp.gpus.size(),
                    tp.total_alloc_vram_gib,
                    (double)tp.plan.total_vram_bytes / 1073741824.0,
                    rss_g, hwm_g);
        std::printf("[TP STATS] Prompt=%d tok (%.1f tok/s) | Gen=%d tok (%.2f tok/s) | AllReduce=%.3f ms/tok\n",
                    ptok, pf_tps, gtok, dec_tps, tp.last_allreduce_ms_per_tok);
        std::fflush(stdout);
        return 0;
    }

    // ---- Lossless Multi-GPU Speculative Decoding Mode (--draft <draft.gguf>) ----
    if (!draft_path.empty()) {
        mgpu::SpeculativeMgpuRunner spec;
        spec.samp_temp  = temp;
        spec.samp_top_p = top_p;
        spec.samp_top_k = top_k;

        if (!spec.load(model_path, gpus_spec, draft_path, draft_gpu_spec, ctx, spec_k, shaders)) {
            return 1;
        }

        auto format_msgs = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) -> std::string {
            return format_mgpu_chat(spec.target.streamer.tok, msgs, thinking);
        };

        if (port > 0) {
            const std::string mlabel = spec.target.streamer.cfg.model_name;
            const std::string dlabel = spec.draft.streamer.cfg.model_name;
            double rss_g = 0.0, hwm_g = 0.0;
            mgpu::read_proc_mem_gib(rss_g, hwm_g);
            char hbuf[1024];
            std::snprintf(hbuf, sizeof(hbuf),
                "{\"status\":\"ok\",\"version\":\"" OROCHI_VERSION "\",\"mode\":\"mgpu-pp-spec\",\"gpus\":%zu,"
                "\"model\":\"%s\",\"draft_model\":\"%s\",\"spec_k\":%d,"
                "\"vram_gib\":%.2f,\"target_vram_gib\":%.2f,\"draft_vram_gib\":%.2f,"
                "\"total_vram_gib\":%.2f,\"host_rss_gib\":%.3f,\"host_hwm_gib\":%.3f,"
                "\"max_ctx\":%d,\"cuda_pct\":0,\"prefill_b\":%u}",
                spec.target.stages.size(), mlabel.c_str(), dlabel.c_str(), spec.spec_k,
                spec.total_alloc_vram_gib, spec.target.total_alloc_vram_gib, spec.draft.total_alloc_vram_gib,
                (double)spec.target.plan.total_vram_bytes / 1073741824.0,
                rss_g, hwm_g, spec.effective_ctx,
                mgpu::MultiGpuPipelineRunner::MAX_BATCH);

            TieredHttpAdapter hk;
            hk.host = host;
            hk.port = port;
            hk.mlabel = mlabel;
            hk.chat_id = "chatcmpl-orochi-mgpu-spec";
            hk.health_json = hbuf;
            hk.size_bytes = spec.target.streamer.total_disk_bytes;
            hk.max_ctx = spec.effective_ctx;
            hk.vram_gib = spec.total_alloc_vram_gib;
            hk.total_vram_gib = (double)spec.target.plan.total_vram_bytes / 1073741824.0;
            hk.format_msgs = format_msgs;
            hk.set_temp = [&](float t) { spec.set_temp(t); };
            hk.reset_state = [&]() { spec.reset_state(); };
            hk.generate_stream = [&](const std::string& fp, int mt,
                                     std::function<bool(const std::string&, int, double)> on_p,
                                     std::function<bool(int, int)> on_pf,
                                     double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
                std::string res = spec.generate_stream(fp, mt, std::move(on_p), std::move(on_pf),
                                                       pf_tps, dec_tps, gtok, ptok, heos);
                spec.print_spec_stats();
                return res;
            };
            return serve_tiered_http(hk);
        }

        if (prompt.empty()) {
            prompt = "Explain in two sentences what pipeline parallelism across 4 GPUs does.";
        }
        std::string fp = raw_prompt ? prompt : format_msgs({{"user", prompt}}, false);
        double pf_tps = 0.0, dec_tps = 0.0;
        int gtok = 0, ptok = 0;
        bool hit_eos = false;

        spec.generate_stream(fp, max_tokens,
            [](const std::string& piece, int, double) {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                return true;
            },
            nullptr, pf_tps, dec_tps, gtok, &ptok, &hit_eos);

        std::printf("\n\n");
        spec.print_spec_stats();
        std::printf("[MGPU STATS] Prompt=%d tok (%.1f tok/s) | Gen=%d tok (%.2f tok/s) | Inter-GPU Xfer=%.3f ms/tok\n",
                    ptok, pf_tps, gtok, dec_tps, spec.last_xfer_ms_per_tok);
        std::fflush(stdout);
        return 0;
    }

    // ---- Standard Multi-GPU Pipeline Parallelism Mode (no --draft) ----
    mgpu::MultiGpuPipelineRunner runner;
    runner.samp_temp  = temp;
    runner.samp_top_p = top_p;
    runner.samp_top_k = top_k;

    if (!runner.load(model_path, gpus_spec, ctx, shaders)) {
        return 1;
    }

    auto format_msgs = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) -> std::string {
        return format_mgpu_chat(runner.streamer.tok, msgs, thinking);
    };

    // OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models, /health)
    if (port > 0) {
        const std::string mlabel = runner.streamer.cfg.model_name;
        double rss_g = 0.0, hwm_g = 0.0;
        mgpu::read_proc_mem_gib(rss_g, hwm_g);
        char hbuf[768];
        std::snprintf(hbuf, sizeof(hbuf),
            "{\"status\":\"ok\",\"version\":\"" OROCHI_VERSION "\",\"mode\":\"mgpu-pp\",\"gpus\":%zu,"
            "\"model\":\"%s\",\"vram_gib\":%.2f,\"total_vram_gib\":%.2f,"
            "\"host_rss_gib\":%.3f,\"host_hwm_gib\":%.3f,\"max_ctx\":%d,\"cuda_pct\":0,\"prefill_b\":%u}",
            runner.stages.size(), mlabel.c_str(),
            runner.total_alloc_vram_gib,
            (double)runner.plan.total_vram_bytes / 1073741824.0,
            rss_g, hwm_g, runner.plan.effective_ctx,
            mgpu::MultiGpuPipelineRunner::MAX_BATCH);

        TieredHttpAdapter hk;
        hk.host = host;
        hk.port = port;
        hk.mlabel = mlabel;
        hk.chat_id = "chatcmpl-orochi-mgpu";
        hk.health_json = hbuf;
        hk.size_bytes = runner.streamer.total_disk_bytes;
        hk.max_ctx = runner.plan.effective_ctx;
        hk.vram_gib = runner.total_alloc_vram_gib;
        hk.total_vram_gib = (double)runner.plan.total_vram_bytes / 1073741824.0;
        hk.format_msgs = format_msgs;
        hk.set_temp = [&](float t) { runner.samp_temp = t; };
        hk.reset_state = [&]() { runner.reset_state(); };
        hk.generate_stream = [&](const std::string& fp, int mt,
                                 std::function<bool(const std::string&, int, double)> on_p,
                                 std::function<bool(int, int)> on_pf,
                                 double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
            return runner.generate_stream(fp, mt, std::move(on_p), std::move(on_pf),
                                          pf_tps, dec_tps, gtok, ptok, heos);
        };
        return serve_tiered_http(hk);
    }

    // Direct CLI prompt generation mode
    if (prompt.empty()) {
        prompt = "Explain in two sentences what pipeline parallelism across 4 GPUs does.";
    }
    std::string fp = raw_prompt ? prompt : format_msgs({{"user", prompt}}, false);
    double pf_tps = 0.0, dec_tps = 0.0;
    int gtok = 0, ptok = 0;
    bool hit_eos = false;

    runner.generate_stream(fp, max_tokens,
        [](const std::string& piece, int, double) {
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return true;
        },
        nullptr, pf_tps, dec_tps, gtok, &ptok, &hit_eos);

    double rss_g = 0.0, hwm_g = 0.0;
    mgpu::read_proc_mem_gib(rss_g, hwm_g);
    std::printf("\n\n[MGPU STATS] GPUs=%zu | VRAM=%.2f/%.2f GiB | Host VmRSS=%.3f GiB | Peak VmHWM=%.3f GiB\n",
                runner.stages.size(),
                runner.total_alloc_vram_gib,
                (double)runner.plan.total_vram_bytes / 1073741824.0,
                rss_g, hwm_g);
    std::printf("[MGPU STATS] Prompt=%d tok (%.1f tok/s) | Gen=%d tok (%.2f tok/s) | Inter-GPU Xfer=%.3f ms/tok\n",
                ptok, pf_tps, gtok, dec_tps, runner.last_xfer_ms_per_tok);
    std::fflush(stdout);
    return 0;
}

} // namespace orochi
