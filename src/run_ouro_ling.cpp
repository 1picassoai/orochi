// run_ouro_ling.cpp — Unified Pure Vulkan 1.2 Co-Resident Runtime for:
//   ByteDance Ouro-2.6B-Thinking (4-loop Universal Transformer = 192 effective layers)
//   + Ling-3.0-Flash (124B / 5.1B active coding teacher)
//   + Ephemeral Per-Task Live GPU TTT (disposable ~10.3 MB FP32 Side-Brain, RAII zero-wipe)
// 0% CUDA · 0% Python · Strictly <= 15.6 GiB Co-Resident VRAM
#include "cli_dispatch.hpp"
#include "embedded_spv.hpp"
#include "engine/tiered_ling3_engine.hpp"
#include "ouro/ephemeral_ttt.hpp"
#include "ouro/ouro_engine.hpp"
#include "ouro/ouro_ling_coordinator.hpp"
#include "server/tiered_http.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace orochi {
namespace {

std::string hex_checksum(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", (unsigned long long)v);
    return std::string(buf);
}

// ============================================================================
// Concrete Adapter 1: Ling-3.0-Flash Teacher (TieredLing3Engine)
// ============================================================================
class Ling3TeacherAdapter final : public orochi::ouro_ling::ILingTeacher {
public:
    explicit Ling3TeacherAdapter(orochi::ling3::TieredLing3Engine& eng) : eng_(eng) {}

    std::string label() const override {
        return "Ling-3.0-Flash (124B/5.1B Q4_K_M)";
    }

    orochi::ouro_ling::LingOutput generate(const std::string& system_prompt,
                                           const std::string& user_prompt,
                                           const orochi::ouro_ling::LingGenParams& params,
                                           orochi::ouro_ling::LingStreamCallbacks cbs) override {
        orochi::ouro_ling::LingOutput out;
        auto t0 = std::chrono::steady_clock::now();

        eng_.samp_temp = params.temperature;
        std::vector<std::pair<std::string, std::string>> msgs;
        if (!system_prompt.empty()) msgs.emplace_back("system", system_prompt);
        msgs.emplace_back("user", user_prompt);
        std::string fprompt = eng_.format_chat(msgs, params.enable_thinking);

        auto t_pf0 = std::chrono::steady_clock::now();
        double pf_tps = 0.0, dec_tps = 0.0;
        int gtok = 0, ptok = 0;
        bool hit_eos = false;

        out.text = eng_.generate_stream(
            fprompt, params.max_tokens,
            [&](const std::string& piece, int tc, double live_tps) -> bool {
                if (params.cancel_req && params.cancel_req->load()) {
                    out.cancelled = true;
                    return false;
                }
                if (cbs.on_piece && !cbs.on_piece(piece, tc, live_tps)) {
                    if (params.cancel_req && params.cancel_req->load()) out.cancelled = true;
                    return false;
                }
                return true;
            },
            [&](int done, int total) -> bool {
                if (params.cancel_req && params.cancel_req->load()) {
                    out.cancelled = true;
                    return false;
                }
                double pf_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_pf0).count();
                double cur_pf_tps = (done > 0 && pf_ms > 1.0) ? ((double)done / (pf_ms / 1000.0)) : 0.0;
                if (cbs.on_prefill && !cbs.on_prefill(done, total, pf_ms, cur_pf_tps)) {
                    if (params.cancel_req && params.cancel_req->load()) out.cancelled = true;
                    return false;
                }
                return true;
            },
            pf_tps, dec_tps, gtok, &ptok, &hit_eos);

        out.tokens_generated = gtok;
        out.prompt_tokens = ptok;
        out.prefill_tps = pf_tps;
        out.prefill_ms = (pf_tps > 1e-6 && ptok > 0) ? ((double)ptok / pf_tps * 1000.0) : 0.0;
        out.decode_tps = dec_tps;
        out.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (params.cancel_req && params.cancel_req->load()) out.cancelled = true;
        return out;
    }

private:
    orochi::ling3::TieredLing3Engine& eng_;
};

// ============================================================================
// Concrete Adapter 2: Ouro-2.6B Looped Student (OuroVulkanEngine + EphemeralTTT)
// ============================================================================
class OuroStudentAdapter final : public orochi::ouro_ling::IOuroStudent {
public:
    OuroStudentAdapter(orochi::ouro::OuroVulkanEngine& ouro, orochi::ttt::EphemeralTTT* ttt)
        : ouro_(ouro), ttt_(ttt) {}

    std::string label() const override {
        return "Ouro-2.6B-Thinking (4x48=192L LoopLM)";
    }
    int max_loops() const override { return ouro_.num_ut_steps(); }
    int layers_per_loop() const override { return orochi::ouro::OuroVulkanEngine::L; }
    int max_seq_len() const override { return std::min(3584, ouro_.max_ctx()); }

    void set_adapter_enabled(bool enabled) override {
        adapter_enabled_ = enabled;
        if (!enabled) {
            ouro_.live_delta_hook = nullptr;
        }
    }

    orochi::ouro_ling::OuroGenOutput generate(const std::string& system_prompt,
                                              const std::string& user_prompt,
                                              const orochi::ouro_ling::OuroGenParams& params,
                                              orochi::ouro_ling::OuroStreamCallbacks cbs) override {
        orochi::ouro_ling::OuroGenOutput out;
        auto t0 = std::chrono::steady_clock::now();

        const bool use_hook = (params.use_ephemeral_adapter && adapter_enabled_ && ttt_ && ttt_->is_active());
        if (use_hook) {
            ttt_->reset_live_kv();
            ouro_.live_delta_hook = [this](const float* taps_4xH, int pos, float* out_delta_h) {
                ttt_->forward_step_live(taps_4xH, pos, out_delta_h);
            };
        } else {
            ouro_.live_delta_hook = nullptr;
        }

        std::vector<std::pair<std::string, std::string>> msgs;
        if (!system_prompt.empty()) msgs.emplace_back("system", system_prompt);
        msgs.emplace_back("user", user_prompt);
        std::string fprompt = ouro_.format_chat(msgs, /*thinking=*/false);
        if (!params.assistant_prefix.empty()) {
            fprompt += params.assistant_prefix;
        }

        auto t_pf0 = std::chrono::steady_clock::now();
        double pf_tps = 0.0, dec_tps = 0.0, avg_loops = 4.0;
        int gtok = 0, ptok = 0;
        bool hit_eos = false;

        out.text = ouro_.generate_stream(
            fprompt, params.max_tokens, params.temperature, params.exit_threshold,
            [&](const std::string& piece, int tok_idx, double live_tps,
                const orochi::ouro::StepTelemetry& tel) -> bool {
                int step = std::clamp(tel.exit_step, 1, 4);
                out.exit_histogram[(size_t)(step - 1)] += 1;
                if (params.cancel_req && params.cancel_req->load()) {
                    out.cancelled = true;
                    return false;
                }
                if (cbs.on_token && !cbs.on_token(piece, tok_idx + 1, live_tps, step)) {
                    if (params.cancel_req && params.cancel_req->load()) out.cancelled = true;
                    else out.repeat_loop_tripped = true;
                    return false;
                }
                return true;
            },
            [&](int done, int total) -> bool {
                if (params.cancel_req && params.cancel_req->load()) {
                    out.cancelled = true;
                    return false;
                }
                double pf_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_pf0).count();
                double cur_pf_tps = (done > 0 && pf_ms > 1.0) ? ((double)done / (pf_ms / 1000.0)) : 0.0;
                if (cbs.on_prefill && !cbs.on_prefill(done, total, pf_ms, cur_pf_tps)) {
                    if (params.cancel_req && params.cancel_req->load()) out.cancelled = true;
                    return false;
                }
                return true;
            },
            pf_tps, dec_tps, gtok, &ptok, &hit_eos, &avg_loops);

        // Always clear hook after generation call so taps/other calls are clean
        ouro_.live_delta_hook = nullptr;

        out.tokens_generated = gtok;
        out.prompt_tokens = ptok;
        out.prefill_tps = pf_tps;
        out.prefill_ms = (pf_tps > 1e-6 && ptok > 0) ? ((double)ptok / pf_tps * 1000.0) : 0.0;
        out.decode_tps = dec_tps;
        out.avg_loops = (avg_loops > 0.0) ? avg_loops : 4.0;
        out.effective_layers = out.avg_loops * (double)orochi::ouro::OuroVulkanEngine::L;
        out.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (params.cancel_req && params.cancel_req->load()) out.cancelled = true;
        return out;
    }

private:
    orochi::ouro::OuroVulkanEngine& ouro_;
    orochi::ttt::EphemeralTTT* ttt_ = nullptr;
    bool adapter_enabled_ = false;
};

// ============================================================================
// Concrete Adapter 3: Ephemeral Live GPU TTT Trainer (EphemeralTTT + Ouro taps)
// ============================================================================
class EphemeralTTTAdapter final : public orochi::ouro_ling::IEphemeralTrainer {
public:
    EphemeralTTTAdapter(orochi::ouro::OuroVulkanEngine& ouro, orochi::ttt::EphemeralTTT& ttt)
        : ouro_(ouro), ttt_(ttt), base_cksum_init_(ouro.base_weights_checksum()) {}

    double adapter_size_mb() const override {
        return ttt_.adapter_mb();
    }

    std::string base_weights_checksum() const override {
        return hex_checksum(ouro_.base_weights_checksum());
    }

    bool has_active_adapter() const override {
        return ttt_.is_active();
    }

    orochi::ouro_ling::TrainResult train_on_supervision(
        const std::vector<orochi::ouro_ling::TrainingChunk>& chunks,
        const orochi::ouro_ling::TrainConfig& cfg,
        orochi::ouro_ling::TrainStepCallback on_step,
        std::atomic<bool>* cancel_req) override {
        orochi::ouro_ling::TrainResult agg;
        agg.adapter_mb = ttt_.adapter_mb();
        if (chunks.empty()) return agg;

        // Allocate steps across chunks so multi-file tasks don't explode training time,
        // while every chunk still gets strong convergence (>= 16 steps/chunk).
        const int n_chunks = (int)chunks.size();
        const int steps_per_chunk = (n_chunks == 1)
            ? std::max(1, cfg.steps)
            : std::max(16, (cfg.steps + n_chunks - 1) / n_chunks);

        auto t_all0 = std::chrono::steady_clock::now();
        int global_steps = 0;

        for (int ci = 0; ci < n_chunks; ++ci) {
            if (cancel_req && cancel_req->load()) {
                agg.cancelled = true;
                break;
            }
            const bool continue_flag = (ci > 0) || cfg.is_reinforcement;
            auto cr = run_single_chunk(chunks[(size_t)ci], steps_per_chunk, cfg, continue_flag,
                                       on_step, cancel_req);
            global_steps += cr.steps_completed;
            if (ci == 0) {
                agg.loss_start = cr.loss_start;
                agg.full_vocab_loss_before = cr.full_vocab_loss_before;
            }
            if (cr.steps_completed > 0) {
                agg.loss_end = cr.loss_end;
                agg.full_vocab_loss_after = cr.full_vocab_loss_after;
            }
            agg.history.insert(agg.history.end(), cr.history.begin(), cr.history.end());
            if (cr.cancelled) {
                agg.cancelled = true;
                break;
            }
        }
        agg.steps_completed = global_steps;
        agg.train_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_all0).count();
        return agg;
    }

    orochi::ouro_ling::TrainResult reinforce_on_fix(
        const orochi::ouro_ling::TrainingChunk& fix_chunk,
        const orochi::ouro_ling::TrainConfig& cfg,
        orochi::ouro_ling::TrainStepCallback on_step,
        std::atomic<bool>* cancel_req) override {
        // Fresh Adam moments on the matched repair prompt converge 3x faster (CE < 0.015 in ~8-15s)
        return run_single_chunk(fix_chunk, std::max(1, cfg.steps), cfg, /*continue_adapter=*/false,
                                on_step, cancel_req);
    }

    orochi::ouro_ling::WipeProof wipe_task() override {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t after_cksum = ouro_.base_weights_checksum();
        auto p = ttt_.wipe_task(base_cksum_init_, after_cksum);
        double wipe_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        orochi::ouro_ling::WipeProof out;
        out.wiped = p.wiped;
        out.bytes_retained = (uint64_t)p.bytes_retained;
        out.max_abs_param = (double)std::max(p.max_abs_param_after, p.max_abs_adam_after);
        out.base_untouched = p.base_untouched;
        out.base_checksum_before = hex_checksum(p.base_checksum_before);
        out.base_checksum_after = hex_checksum(p.base_checksum_after);
        out.wipe_ms = wipe_ms;

        std::printf("[OURO-TTT WIPE] wiped=%d retained=%lluB max|w|=%.6f base_untouched=%d (%s) in %.2fms\n",
                    out.wiped ? 1 : 0, (unsigned long long)out.bytes_retained,
                    out.max_abs_param, out.base_untouched ? 1 : 0,
                    out.base_checksum_after.c_str(), out.wipe_ms);
        std::fflush(stdout);
        return out;
    }

private:
    orochi::ouro_ling::TrainResult run_single_chunk(
        const orochi::ouro_ling::TrainingChunk& chunk,
        int steps,
        const orochi::ouro_ling::TrainConfig& cfg,
        bool continue_adapter,
        const orochi::ouro_ling::TrainStepCallback& on_step,
        std::atomic<bool>* cancel_req) {
        orochi::ouro_ling::TrainResult out;
        out.adapter_mb = ttt_.adapter_mb();

        const int max_seq = std::clamp(cfg.max_seq_len, 256, std::min(3584, ouro_.max_ctx()));

        // Use chunk.system_prompt VERBATIM so Stage 2 training tokens & RoPE positions match Stage 3 bit-for-bit!
        const std::string sys = !chunk.system_prompt.empty()
            ? chunk.system_prompt
            : std::string("You are Ouro-2.6B (4-loop Universal Transformer, 192 effective layers) with an active "
                          "ephemeral task adapter trained on Ling-3.0-Flash supervision. Output complete, clean, "
                          "runnable code with exact types and zero placeholders.");
        std::string fprompt = ouro_.format_chat({{"system", sys}, {"user", chunk.prompt_text}}, /*thinking=*/false);
        if (!chunk.assistant_prefix.empty()) {
            fprompt += chunk.assistant_prefix;
        }

        std::vector<int> prompt_ids = ouro_.tokenize(fprompt);
        std::vector<int> target_ids = ouro_.tokenize(chunk.target_text);
        target_ids.push_back(orochi::ouro::OuroVulkanEngine::TOK_IM_END);

        if (prompt_ids.empty() || target_ids.empty()) return out;

        // Preserve FULL prompt_ids (100% exact RoPE alignment with Stage 3!) unless combined length > max_seq.
        if ((int)(prompt_ids.size() + target_ids.size()) > max_seq) {
            int max_prompt = std::max(128, max_seq - std::min<int>((int)target_ids.size(), (max_seq * 2) / 3));
            if ((int)prompt_ids.size() > max_prompt) {
                int head_n = std::min(64, max_prompt / 4);
                int tail_n = max_prompt - head_n;
                std::vector<int> trimmed;
                trimmed.reserve((size_t)max_prompt);
                trimmed.insert(trimmed.end(), prompt_ids.begin(), prompt_ids.begin() + head_n);
                trimmed.insert(trimmed.end(), prompt_ids.end() - tail_n, prompt_ids.end());
                prompt_ids.swap(trimmed);
            }
            int rem_target = max_seq - (int)prompt_ids.size();
            if (rem_target < 16) return out;
            if ((int)target_ids.size() > rem_target) {
                target_ids.resize((size_t)rem_target);
            }
        }

        const int prompt_len = (int)prompt_ids.size();
        std::vector<int> full_ids;
        full_ids.reserve((size_t)(prompt_len + (int)target_ids.size()));
        full_ids.insert(full_ids.end(), prompt_ids.begin(), prompt_ids.end());
        full_ids.insert(full_ids.end(), target_ids.begin(), target_ids.end());
        const int T = (int)full_ids.size();
        if (T < 4) return out;

        std::vector<int> next_targets((size_t)T, -1);
        std::vector<uint8_t> loss_mask((size_t)T, 0u);
        for (int t = 0; t + 1 < T; ++t) {
            next_targets[(size_t)t] = full_ids[(size_t)(t + 1)];
            if (t >= prompt_len - 1) {
                loss_mask[(size_t)t] = 1u;
            }
        }

        // Extract clean 4-UT-loop BF16 taps from frozen base Ouro-2.6B
        auto saved_hook = ouro_.live_delta_hook;
        ouro_.live_delta_hook = nullptr;
        std::vector<uint16_t> taps_bf16;
        ouro_.extract_sequence_taps(full_ids, T, taps_bf16);
        ouro_.live_delta_hook = saved_hook;

        if (cancel_req && cancel_req->load()) {
            out.cancelled = true;
            return out;
        }

        orochi::ttt::TrainConfig tcfg;
        tcfg.steps = steps;
        tcfg.lr = (cfg.learning_rate > 1e-5f) ? cfg.learning_rate : 4.5e-3f;
        tcfg.weight_decay = 0.01f;
        tcfg.prompt_anchor_lambda = 0.05f;
        tcfg.grad_clip = 1.0f;
        tcfg.active_vocab_cap = 2048;
        tcfg.refresh_every = std::max(10, steps / 2);
        tcfg.max_seq_len = T;
        tcfg.alpha = 1.0f;
        tcfg.continue_adapter = continue_adapter;

        auto tr = ttt_.train_on_task(
            taps_bf16, T, full_ids, next_targets, loss_mask, tcfg,
            [&](const orochi::ttt::StepPoint& pt) {
                orochi::ouro_ling::TrainStepMetrics m;
                m.step = pt.step;
                m.total_steps = steps;
                m.chunk_index = chunk.chunk_index;
                m.total_chunks = chunk.total_chunks;
                m.ce_loss = (double)pt.ce_loss;
                m.train_ms = pt.elapsed_ms;
                m.adapter_mb = ttt_.adapter_mb();
                m.is_reinforcement = cfg.is_reinforcement;
                m.reinforce_round = cfg.reinforce_round;
                out.history.push_back(m);
                if (on_step) (void)on_step(m);
            });

        out.steps_completed = tr.steps_run;
        out.loss_start = (double)tr.loss_before;
        out.loss_end = (double)tr.loss_after;
        out.full_vocab_loss_before = (double)tr.full_vocab_loss_before;
        out.full_vocab_loss_after = (double)tr.full_vocab_loss_after;
        out.train_ms = tr.train_ms;
        out.adapter_mb = tr.adapter_mb;
        if (cancel_req && cancel_req->load()) out.cancelled = true;

        std::printf("[OURO-TTT] chunk %d/%d (%s) T=%d (sup=%d) steps=%d backend=%s | CE %.4f -> %.4f | Full-Vocab %.4f -> %.4f | %.1fms | %.2f MB\n",
                    chunk.chunk_index + 1, std::max(1, chunk.total_chunks),
                    chunk.file_path.empty() ? "single" : chunk.file_path.c_str(),
                    T, tr.target_tokens, tr.steps_run, tr.backend.c_str(),
                    tr.loss_before, tr.loss_after,
                    tr.full_vocab_loss_before, tr.full_vocab_loss_after,
                    tr.train_ms, tr.adapter_mb);
        std::fflush(stdout);
        return out;
    }

    orochi::ouro::OuroVulkanEngine& ouro_;
    orochi::ttt::EphemeralTTT& ttt_;
    uint64_t base_cksum_init_ = 0;
};

} // namespace

// ============================================================================
// Entrypoint: run_ouro_ling(const CliOptions& opt)
// ============================================================================
int run_ouro_ling(const CliOptions& opt) {
    // Fallback: Ling-3.0-Flash standalone (no --ouro)
    if (opt.ouro_path.empty() && !opt.ling_path.empty()) {
        orochi::ling3::TieredLing3Engine ling;
        int lctx = (opt.ctx > 0) ? opt.ctx : 16384;
        if (!ling.load(opt.ling_path,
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
                       iq_ling3_ops_spv, iq_ling3_ops_spv_len,
                       opt.threads, lctx)) {
            return 1;
        }
        if (opt.run_selftest && !ling.run_kernel_selftest()) return 1;
        if (!opt.prompt.empty()) {
            if (opt.temp_set) ling.samp_temp = opt.temp;
            std::string fp = ling.format_chat({{"user", opt.prompt}}, false);
            double pf_tps = 0, dec_tps = 0; int gtok = 0, ptok = 0; bool eos = false;
            ling.generate_stream(fp, opt.max_tok,
                [](const std::string& p, int, double) { std::fwrite(p.data(), 1, p.size(), stdout); std::fflush(stdout); return true; },
                nullptr, pf_tps, dec_tps, gtok, &ptok, &eos);
            std::printf("\n");
            return 0;
        }
        if (opt.port > 0) {
            const double vram_gib = ling.vram_gib();
            const std::string mlabel = "Ling-3.0-Flash (124B/5.1B Q4_K_M)";
            char hbuf[512];
            std::snprintf(hbuf, sizeof(hbuf),
                "{\"status\":\"ok\",\"version\":\"" OROCHI_VERSION "\",\"model\":\"%s\",\"vram_gib\":%.2f,\"max_ctx\":%d,\"cuda_pct\":0}",
                mlabel.c_str(), vram_gib, ling.max_ctx());
            TieredHttpAdapter hk;
            hk.host = opt.host; hk.port = opt.port; hk.mlabel = mlabel; hk.chat_id = "chatcmpl-ling3";
            hk.health_json = hbuf; hk.size_bytes = 76200000000ULL;
            hk.max_ctx = ling.max_ctx(); hk.vram_gib = vram_gib;
            hk.total_vram_gib = (double)ling.vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0);
            hk.format_msgs = [&](const std::vector<std::pair<std::string, std::string>>& m, bool th) { return ling.format_chat(m, th); };
            hk.set_temp = [&](float t) { ling.samp_temp = t; };
            hk.reset_state = [&]() { ling.reset_state(); };
            hk.generate_stream = [&](const std::string& fp, int mt,
                                     std::function<bool(const std::string&, int, double)> on_p,
                                     std::function<bool(int, int)> on_pf,
                                     double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
                return ling.generate_stream(fp, mt, std::move(on_p), std::move(on_pf), pf_tps, dec_tps, gtok, ptok, heos);
            };
            return serve_tiered_http(hk);
        }
        return 0;
    }

    // ========================================================================
    // Full Co-Resident Pure Vulkan Boot:
    //   1. Ouro-2.6B-Thinking (<= 4.3 GiB VRAM)
    //   2. EphemeralTTT (~10.3 MB Side-Brain, shared VkDevice, <= 0.06 GiB VRAM)
    //   3. Ling-3.0-Flash (co-resident <= 10.1 GiB VRAM -> TOTAL <= 15.0 GiB!)
    // ========================================================================
    const int ouro_ctx = (opt.student_ctx == 16384) ? 6144 : std::clamp(opt.student_ctx, 2048, 8192);
    orochi::ouro::OuroVulkanEngine ouro;
    if (!ouro.load(opt.ouro_path, ouro_ctx, opt.threads, ouro_ops_spv, ouro_ops_spv_len)) {
        std::fprintf(stderr, "[OURO-LING ERR] Failed to load Ouro-2.6B from %s\n", opt.ouro_path.c_str());
        return 1;
    }

    orochi::ttt::EphemeralTTT ttt;
    if (!ttt.init(ouro.vk_device(), ouro.vk_phys(), ouro.vk_queue(), ouro.vk_qfamily(),
                  train_matmul_spv, train_matmul_spv_len,
                  train_adamw_spv, train_adamw_spv_len,
                  ouro.hidden_size(), ouro.vocab_size(), ouro.lm_head_bf16_ptr(),
                  /*side_rank=*/256, /*num_blocks=*/2, /*k_taps=*/4)) {
        std::fprintf(stderr, "[OURO-LING ERR] Failed to initialize EphemeralTTT on shared Vulkan device!\n");
        return 1;
    }
    std::printf("[OURO-TTT] Shared Vulkan device ready | Side-Brain=%.2f MB FP32 (K_taps=4, R=256, D=2)\n",
                ttt.adapter_mb());
    std::fflush(stdout);

    std::unique_ptr<orochi::ling3::TieredLing3Engine> ling;
    if (!opt.ling_path.empty()) {
#ifndef _WIN32
        if (!std::getenv("OROCHI_VRAM_HEADROOM_MB")) {
            // Reserve Ouro VRAM + EphemeralTTT + driver guard so total nvidia-smi VRAM <= 15.6 GiB!
            int hr_mb = std::max(5800, (int)(ouro.vram_gib() * 1024.0) + 1450);
            std::string hr_str = std::to_string(hr_mb);
            setenv("OROCHI_VRAM_HEADROOM_MB", hr_str.c_str(), 1);
            std::printf("[OURO-LING] Co-resident VRAM budget: Ouro=%.2f GiB -> Ling headroom=%d MiB\n",
                        ouro.vram_gib(), hr_mb);
            std::fflush(stdout);
        }
#endif
        ling = std::make_unique<orochi::ling3::TieredLing3Engine>();
        int lctx = (opt.ctx > 0) ? opt.ctx : 16384;
        if (!ling->load(opt.ling_path,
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
                        iq_ling3_ops_spv, iq_ling3_ops_spv_len,
                        opt.threads, lctx)) {
            std::fprintf(stderr, "[OURO-LING ERR] Failed to load Ling-3.0-Flash from %s\n", opt.ling_path.c_str());
            return 1;
        }
        if (opt.run_selftest && !ling->run_kernel_selftest()) {
            std::fprintf(stderr, "[OURO-LING ERR] Ling-3.0-Flash kernel selftest FAILED!\n");
            return 1;
        }
    }

    const double ouro_vram = ouro.vram_gib();
    const double ling_vram = ling ? ling->vram_gib() : 0.0;
    const double total_alloc_vram = ouro_vram + ling_vram + ttt.vram_mb() / 1024.0;
    const double gpu_total_vram = ling
        ? ((double)ling->vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0))
        : 16.0;

    std::printf("[OURO-LING READY] Ouro=%.2f GiB + Ling=%.2f GiB + TTT=%.3f GiB = %.2f / %.2f GiB VRAM | 0%% CUDA | 0%% Python\n",
                ouro_vram, ling_vram, ttt.vram_mb() / 1024.0, total_alloc_vram, gpu_total_vram);
    std::fflush(stdout);

    std::unique_ptr<Ling3TeacherAdapter> teacher_adapter;
    if (ling) teacher_adapter = std::make_unique<Ling3TeacherAdapter>(*ling);
    OuroStudentAdapter student_adapter(ouro, &ttt);
    EphemeralTTTAdapter ttt_adapter(ouro, ttt);
    orochi::ouro_ling::OuroLingCoordinator coordinator(
        teacher_adapter.get(), student_adapter, ling ? &ttt_adapter : nullptr);

    // One-shot CLI prompt execution
    if (!opt.prompt.empty() && opt.port <= 0) {
        orochi::ouro_ling::PipelineConfig pcfg;
        pcfg.mode = ling ? orochi::ouro_ling::PipelineMode::LingEphemeralTTT
                         : orochi::ouro_ling::PipelineMode::RawOuro;
        pcfg.exit_threshold = opt.exit_threshold;
        if (opt.temp_set) {
            pcfg.ling_temperature = opt.temp;
            pcfg.ouro_temperature = opt.temp;
        }
        auto res = coordinator.run(opt.prompt, pcfg);
        std::printf("\n%s\n", res.final_text.c_str());
        std::printf("\n[TELEMETRY] %s\n", res.to_telemetry_json().c_str());
        return 0;
    }

    // Unified HTTP + Live 4-Stage Web UI Server
    if (opt.port > 0) {
        const std::string mlabel = ling
            ? std::string("Ouro-2.6B (192L LoopLM) + Ling-3.0-Flash (124B) + Ephemeral GPU TTT")
            : std::string("Ouro-2.6B-Thinking (192L LoopLM)");
        char hbuf[1024];
        std::snprintf(hbuf, sizeof(hbuf),
            "{\"status\":\"ok\",\"version\":\"" OROCHI_VERSION "\",\"ouro_ling\":true,\"mode\":\"%s\",\"model\":\"%s\",\"ouro_vram_gib\":%.2f,\"ling_vram_gib\":%.2f,\"vram_gib\":%.2f,\"total_vram_gib\":%.2f,\"max_ctx\":%d,\"ouro_max_ctx\":%d,\"adapter_mb\":%.2f,\"base_checksum\":\"%s\",\"cuda_pct\":0}",
            ling ? "ling_ttt" : "raw_ouro",
            mlabel.c_str(),
            ouro_vram, ling_vram, total_alloc_vram, gpu_total_vram,
            ling ? ling->max_ctx() : ouro.max_ctx(),
            ouro.max_ctx(),
            ttt.adapter_mb(),
            hex_checksum(ouro.base_weights_checksum()).c_str());

        TieredHttpAdapter hk;
        hk.host = opt.host;
        hk.port = opt.port;
        hk.mlabel = mlabel;
        hk.chat_id = "chatcmpl-ouroling";
        hk.health_json = hbuf;
        hk.size_bytes = ling ? 81200000000ULL : 5000000000ULL;
        hk.max_ctx = ling ? ling->max_ctx() : ouro.max_ctx();
        hk.vram_gib = total_alloc_vram;
        hk.total_vram_gib = gpu_total_vram;
        hk.ouro_ling_active = true;

        hk.format_msgs = [&](const std::vector<std::pair<std::string, std::string>>& m, bool th) {
            return ouro.format_chat(m, th);
        };
        hk.set_temp = [&](float t) {
            if (ling) ling->samp_temp = t;
        };
        hk.reset_state = [&]() {
            ouro.reset_kv();
            ttt.reset_live_kv();
            if (ling) ling->reset_state();
        };
        hk.generate_stream = [&](const std::string& fp, int mt,
                                 std::function<bool(const std::string&, int, double)> on_p,
                                 std::function<bool(int, int)> on_pf,
                                 double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* heos) {
            ouro.live_delta_hook = nullptr;
            double avg_l = 4.0;
            return ouro.generate_stream(
                fp, mt, 0.15f, opt.exit_threshold,
                [&](const std::string& piece, int idx, double tps, const orochi::ouro::StepTelemetry&) {
                    return on_p ? on_p(piece, idx + 1, tps) : true;
                },
                std::move(on_pf), pf_tps, dec_tps, gtok, ptok, heos, &avg_l);
        };

        hk.ouro_ling_run = [&](const OuroPipelineRequest& req) -> OuroPipelineResponse {
            orochi::ouro_ling::PipelineConfig pcfg;
            pcfg.mode = orochi::ouro_ling::parse_pipeline_mode(req.mode);
            if (!ling) pcfg.mode = orochi::ouro_ling::PipelineMode::RawOuro;
            pcfg.exit_threshold = std::clamp(req.exit_threshold, 0.1f, 1.0f);
            // Low-temp Ling prevents filename typos & greedy infinite loops in supervision blueprint
            pcfg.ling_temperature = 0.05f;
            pcfg.ouro_temperature = (pcfg.mode == orochi::ouro_ling::PipelineMode::LingEphemeralTTT)
                ? 0.0f : std::clamp(req.temperature, 0.0f, 1.5f);
            pcfg.verify_after_generation = req.verify;
            pcfg.verify_raw_baseline = req.verify;
            if (req.max_tokens > 0 && req.max_tokens < pcfg.ouro_single_max_tokens) {
                pcfg.ouro_single_max_tokens = req.max_tokens;
            }

            coordinator.set_telemetry_callback(
                [&](const orochi::ouro_ling::TelemetrySnapshot& snap, const std::string& live_text) {
                    if (!req.on_update) return;
                    int tok = (snap.stage == "ling_blueprint") ? snap.ling_tokens : snap.ouro_tokens;
                    double tps = (snap.stage == "ling_blueprint") ? snap.ling_decode_tps : snap.ouro_decode_tps;
                    double pf_ms = (snap.stage == "ling_blueprint") ? snap.ling_prefill_ms : snap.ouro_prefill_ms;
                    req.on_update(snap.stage, live_text, snap.to_json(), tok, tps, pf_ms);
                });

            auto res = coordinator.run(req.user_prompt, pcfg, nullptr, req.cancel_req);
            coordinator.set_telemetry_callback(nullptr);

            OuroPipelineResponse out;
            out.final_text = std::move(res.final_text);
            out.telemetry_json = res.to_telemetry_json();
            out.tokens = res.telemetry.ouro_tokens;
            out.tps = res.telemetry.ouro_decode_tps;
            out.pf_ms = res.telemetry.ouro_prefill_ms;
            out.cancelled = res.cancelled;
            return out;
        };

        return serve_tiered_http(hk);
    }

    return 0;
}

} // namespace orochi
