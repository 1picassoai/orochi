#pragma once
// http_server.hpp — OpenAI (/v1/*) + Ollama (/api/*) + llama-server (/health, /props) + Zero-Leak Hot-Switch HTTP Server
#include "http_common.hpp"
#include "chat_format.hpp"
#include "anthropic_api.hpp"
#include "ollama_api.hpp"
#include "orochi_studio_ui.hpp"
#include "../decision.hpp"
#include "../vk_dense_engine.hpp"
#include "../engine/batch_scheduler.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orochi {

struct TokenChannel {
    std::mutex                         mu;
    std::condition_variable            cv;
    std::deque<std::string>            pieces;
    bool                               heartbeat_pending = false;
    bool                               done              = false;
    SlotMetrics                        metrics{};
    std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
};

struct ServerConfig {
    int port = 8080;
    std::string host = "0.0.0.0";
    std::string initial_spec;
    std::string model_name;
    std::string models_dir;
    std::string brain_path;
    std::string brains_dir;
    int default_ctx = 0;
    int threads = 8;
    bool use_cache = true;
    int slots = 1;
    oro_sock_t prebound_fd = ORO_INVALID_SOCK;
};

static std::string execute_decision_json(DenseVulkanEngine& eng, const BpeTokenizer& tok,
                                         const std::string& model_name, const std::string& body,
                                         int& out_http_code) {
    DecisionRequest dreq;
    std::string err;
    if (!parse_decision_request(body, eng.model.cfg, tok, dreq, err)) {
        out_http_code = 400;
        return "{\"error\":\"" + json_escape(err) + "\"}";
    }
    auto t0 = std::chrono::steady_clock::now();
    auto batches = prepare_decision_batches(dreq, eng.model.cfg, tok);
    std::vector<DecisionAnswer> answers(dreq.questions.size());
    int total_in_toks = 0;

    for (const auto& b : batches) {
        total_in_toks += (int)b.input_ids.size();
        auto hiddens = eng.forward_bidir_hidden(b.input_ids, b.pos_ids, b.seg_ids, b.layout_mode, b.readout_indices);
        for (size_t ri = 0; ri < b.question_indices.size(); ++ri) {
            int qi = b.question_indices[ri];
            const auto& q = dreq.questions[qi];
            std::vector<float> probs = eng.score_candidate_tokens(hiddens[ri].data(), q.candidate_tok_ids, q.temperature);
            int best = 0;
            double exp_sc = 0.0;
            for (size_t k = 0; k < probs.size(); ++k) {
                if (probs[k] > probs[best]) best = (int)k;
                exp_sc += (double)k * (double)probs[k];
            }
            DecisionAnswer ans;
            ans.name = q.name;
            ans.type = q.type;
            ans.options = q.options;
            ans.probs = std::move(probs);
            ans.best_idx = best;
            ans.expected_score = exp_sc;
            answers[qi] = std::move(ans);
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out_http_code = 200;
    return format_decision_response_json(model_name, answers, total_in_toks, ms, eng.vram_used_gib);
}

static void run_http_server(DenseVulkanEngine& eng, BpeTokenizer& tok, const ServerConfig& scfg) {
    oro_sock_t srv = (scfg.prebound_fd != ORO_INVALID_SOCK)
                   ? scfg.prebound_fd
                   : oro_bind_listen_socket(scfg.host, scfg.port, 128);
    if (srv == ORO_INVALID_SOCK) {
        fprintf(stderr, "[OROCHI ERR] Cannot bind %s:%d\n", scfg.host.c_str(), scfg.port); std::exit(1);
    }

    std::string active_spec = scfg.initial_spec;
    std::string active_name = scfg.model_name.empty() ? display_name_for_spec(active_spec) : scfg.model_name;
    std::string models_dir  = scfg.models_dir.empty() ? default_models_dir_for_spec(active_spec) : scfg.models_dir;
    std::string brains_dir  = scfg.brains_dir;
    if (brains_dir.empty() && !eng.brain_path.empty()) {
        std::filesystem::path bp(eng.brain_path);
        if (bp.has_parent_path()) brains_dir = bp.parent_path().string();
    }
    if (brains_dir.empty()) brains_dir = ".";

    // Continuous-batching scheduler (active whenever --slots > 1)
    const bool use_batch_sched = (eng.active_num_slots() > 1);
    BatchScheduler batch_sched;
    std::vector<std::vector<int>> slot_recents;
    std::vector<std::mt19937_64>  slot_rngs;
    if (use_batch_sched) {
        const int n_slots = eng.active_num_slots();
        slot_recents.resize((size_t)n_slots);
        slot_rngs.resize((size_t)n_slots);
        const int eot_id = tok.token_to_id("<|eot|>");
        const int eom_id = tok.token_to_id("<|eom|>");

        BatchBackend backend;
        backend.max_decode_batch   = eng.max_decode_batch_size();
        backend.prefill_chunk_size = std::min(64, std::max(1, eng.prefill_batch_size()));

        backend.prefill_chunk = [&](int slot_id, const int* tok_ids, int n_toks, int pos0) {
            eng.prefill_slot_chunk(slot_id, tok_ids, n_toks, pos0);
        };

        backend.prefill_last_and_sample = [&](KvSlot& sl, int last_tok, int pos) -> int {
            const int sid = sl.slot_id;
            slot_recents[(size_t)sid].clear();
            slot_rngs[(size_t)sid].seed(
                sl.sampling.seed ^ (uint64_t)(sl.request_id * 0x9E3779B97F4A7C15ULL + (uint64_t)sid + 1ULL));
            std::vector<int>* rec_ptr = &slot_recents[(size_t)sid];
            std::mt19937_64*  rng_ptr = &slot_rngs[(size_t)sid];
            int first_tok = 0;
            eng.decode_slots_batch(&sid, &pos, &last_tok, 1, &first_tok, &sl.sampling, &rec_ptr, &rng_ptr);
            return first_tok;
        };

        backend.decode_batch_and_sample = [&](KvSlot* const* batch_slots,
                                              const int* tok_ids,
                                              const int* slot_ids,
                                              const int* slot_pos,
                                              int B,
                                              int* out_next_toks) {
            SlotSamplingParams sps[MAX_BATCH_SLOTS];
            std::vector<int>*  recs[MAX_BATCH_SLOTS];
            std::mt19937_64*   rngs[MAX_BATCH_SLOTS];
            for (int b = 0; b < B; ++b) {
                const int sid = slot_ids[b];
                sps[b]  = batch_slots[b]->sampling;
                recs[b] = &slot_recents[(size_t)sid];
                rngs[b] = &slot_rngs[(size_t)sid];
            }
            eng.decode_slots_batch(slot_ids, slot_pos, tok_ids, B, out_next_toks, sps, recs, rngs);
        };

        backend.decode_token = [&](int tok_id) -> std::string {
            return tok.decode_token(tok_id);
        };

        backend.is_stop_token = [&, eot_id, eom_id](int tok_id, const KvSlot& sl) -> bool {
            if (!is_eos(eng.model.cfg, tok_id)) return false;
            if (sl.sampling.enable_thinking && (tok_id == eot_id || (eom_id >= 0 && tok_id == eom_id)) &&
                sl.full_text.find("<|start|>assistant to=user<|message|>") == std::string::npos) {
                return false;
            }
            return true;
        };

        batch_sched.start(n_slots, eng.max_ctx_per_slot(), std::move(backend));
    }

    auto submit_batch_req = [&](std::vector<int> ids, int max_tok, const SlotSamplingParams& sp) -> std::shared_ptr<TokenChannel> {
        auto chan = std::make_shared<TokenChannel>();
        BatchRequest req;
        req.prompt_tokens = std::move(ids);
        req.max_tokens    = max_tok;
        req.sampling      = sp;
        req.cancel_flag   = chan->cancel;

        req.on_token = [chan](const std::string& piece, int, int, double) -> bool {
            if (chan->cancel->load(std::memory_order_acquire)) return false;
            {
                std::lock_guard<std::mutex> lk(chan->mu);
                chan->pieces.push_back(piece);
            }
            chan->cv.notify_one();
            return true;
        };
        req.on_heartbeat = [chan]() {
            {
                std::lock_guard<std::mutex> lk(chan->mu);
                chan->heartbeat_pending = true;
            }
            chan->cv.notify_one();
        };
        req.on_done = [chan](const SlotMetrics& m) {
            {
                std::lock_guard<std::mutex> lk(chan->mu);
                chan->metrics = m;
                chan->done    = true;
            }
            chan->cv.notify_one();
        };

        batch_sched.submit(std::move(req));
        return chan;
    };

    printf("[OROCHI v%s SERVER] Live on http://%s:%d\n",
           OROCHI_VERSION,
           (scfg.host == "0.0.0.0") ? "127.0.0.1" : scfg.host.c_str(), scfg.port);
    printf("  Routes: OpenAI (/v1/*) · Anthropic (/v1/messages) · Ollama (/api/*) · Health (/health,/v1/status) · Repo Brains (/api/brains,/api/brain/mount,/api/brain/reset) · Hot-Switch (/api/switch)\n");
    if (use_batch_sched) {
        printf("  Batching: Continuous Batching ACTIVE (slots=%d x ctx=%d | MaxB=%d | KV Slabs=%d | 1-Pass Batched Decode)\n",
               eng.active_num_slots(), eng.max_ctx_per_slot(), eng.max_decode_batch_size(), eng.num_kv_slabs);
    }
    if (!models_dir.empty()) printf("  Models Dir: %s\n", models_dir.c_str());
    if (eng.has_brain()) printf("  Mounted Brain: %s (%zu tok · %.1f ms cold mount)\n",
                                eng.brain_name.c_str(), eng.brain_base_tok_ids.size(), eng.brain_mount_ms);
    fflush(stdout);

    std::mutex gpu_mu;
    BgJobState bg;
    std::thread bg_worker;
    uint64_t next_job_id = 1;
    std::vector<std::pair<std::string, std::string>> cached_msgs;
    std::vector<int> cached_tok_ids;
    std::string cached_tools_sig;

    // Zero-Leak Model Hot-Switch (caller MUST hold gpu_mu and have stopped bg_worker!)
    auto hot_switch_model_locked = [&](const std::string& target, int req_ctx, std::string& err_out, double& load_sec_out) -> bool {
        if (target.empty() || target == active_name || target == active_spec) {
            load_sec_out = 0.0;
            return true;
        }
        std::string resolved_path;
        auto avail = discover_local_models(models_dir, active_spec, active_name);
        for (const auto& e : avail) {
            if (e.name == target || e.path == target) { resolved_path = e.path; break; }
        }
        if (resolved_path.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(target, ec)) resolved_path = target;
            else if (!models_dir.empty() && std::filesystem::exists(models_dir + "/" + target, ec))
                resolved_path = models_dir + "/" + target;
        }
        if (resolved_path.empty()) {
            err_out = "Model not found: " + target;
            return false;
        }
        auto t0 = std::chrono::steady_clock::now();
        printf("[OROCHI HOT-SWITCH] Unloading %s (VRAM=%.2f GiB) -> Loading %s ...\n",
               active_name.c_str(), eng.vram_used_gib, resolved_path.c_str());
        fflush(stdout);

        cached_msgs.clear();
        cached_tok_ids.clear();
        eng.unload_model();
        printf("[OROCHI HOT-SWITCH] Unloaded cleanly -> VRAM=%.3f GiB\n", eng.vram_used_gib);
        fflush(stdout);

        BpeTokenizer new_tok;
        bool tok_ok = gguf::is_gguf_spec(resolved_path)
            ? gguf::load_tokenizer_from_gguf(resolved_path, new_tok)
            : new_tok.load(resolved_path);
        if (!tok_ok) {
            err_out = "Failed to load tokenizer for " + resolved_path;
            return false;
        }
        int use_ctx = (req_ctx > 0) ? req_ctx : scfg.default_ctx;
        if (!eng.load_model(resolved_path, "", use_ctx, scfg.threads, scfg.use_cache)) {
            err_out = "Failed to load model " + resolved_path;
            return false;
        }
        tok = std::move(new_tok);
        pin_core_lm_tokens(eng, tok);
        active_spec = resolved_path;
        active_name = display_name_for_spec(resolved_path);
        load_sec_out = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI HOT-SWITCH] Ready: %s in %.2fs (VRAM=%.2f GiB · DP4A=%s · Spec=%s)\n",
               active_name.c_str(), load_sec_out, eng.vram_used_gib,
               eng.has_dp4a ? "ON" : "OFF", eng.spec_enabled() ? "ON" : "OFF");
        fflush(stdout);
        return true;
    };

    auto build_prompt_ids = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool think,
                                const std::vector<OpenAIToolDef>& tools = {}) -> std::vector<int> {
        std::string cur_tools_sig = tools_cache_signature(tools);
        if (!cached_msgs.empty() && msgs.size() > cached_msgs.size() &&
            cur_tools_sig == cached_tools_sig &&
            !cached_tok_ids.empty() && cached_tok_ids.size() == eng.kv_tok_ids.size()) {
            bool match = true;
            for (size_t i = 0; i < cached_msgs.size(); ++i) {
                if (msgs[i].first != cached_msgs[i].first) { match = false; break; }
                if (msgs[i].second != cached_msgs[i].second) {
                    if (msgs[i].first == "assistant" && strip_think_block(msgs[i].second) == strip_think_block(cached_msgs[i].second)) continue;
                    match = false; break;
                }
            }
            if (match) {
                std::vector<int> out = cached_tok_ids;
                std::string sfx = format_chat_suffix(tok, eng.model.cfg, msgs, cached_msgs.size(), think);
                std::vector<int> s_ids = tok.encode(sfx);
                out.insert(out.end(), s_ids.begin(), s_ids.end());
                return out;
            }
        }
        if (eng.has_brain() && tools.empty()) {
            std::vector<int> out = eng.brain_base_tok_ids;
            std::string fup = format_brain_followup(tok, eng.model.cfg, msgs, think);
            std::vector<int> f_ids = tok.encode(fup);
            out.insert(out.end(), f_ids.begin(), f_ids.end());
            return out;
        }
        std::string chat = format_chat_msgs(tok, eng.model.cfg, msgs, think, tools);
        return tok.encode(chat);
    };

    auto prepare_kv_prefix_locked = [&](const std::vector<int>& ids) -> size_t {
        if (eng.jit_active()) {
            eng.reset();
            eng.jit_ttt.reset_live_kv();
            return 0;
        }
        size_t pf_start = eng.match_prefix(ids);
        if (pf_start > 0) return pf_start;
        if (eng.has_brain() && ids.size() > eng.brain_base_tok_ids.size() &&
            std::equal(eng.brain_base_tok_ids.begin(), eng.brain_base_tok_ids.end(), ids.begin())) {
            eng.restore_brain();
            return eng.brain_base_tok_ids.size();
        }
        eng.reset();
        return 0;
    };

    auto prefill_tokens_locked = [&](oro_sock_t sock, const std::vector<int>& tok_ids, size_t start_pos, bool& cancelled,
                                     const std::function<bool()>& on_prefill_tick = nullptr) {
        cancelled = false;
        eng.cancel_requested.store(false, std::memory_order_relaxed);
        const int pbs = eng.prefill_batch_size();
        size_t pf_new = (tok_ids.size() > start_pos + 1) ? (tok_ids.size() - 1 - start_pos) : 0;
        bool do_probe = (eng.dual_brain_active && !eng.gpu_s2_active && !eng.pcie_cold_active && pf_new >= 64 && (!eng.prompt_recycled_once || start_pos == 0));
        int p_target = (pf_new >= 256) ? 24 : 12;
        if (const char* pt = std::getenv("OROCHI_PROBE_TOKS")) p_target = std::max(4, std::atoi(pt));
        size_t p_stride = do_probe ? std::max<size_t>(1, pf_new / (size_t)p_target) : 1;
        if (do_probe) eng.begin_prompt_probe();
        if (!eng.jit_active() && (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe)) {
            size_t pf_end = tok_ids.size() - 1;
            size_t batch_end = eng.kv_vault.active
                ? ((pf_end > start_pos + 64) ? (pf_end - 64) : (eng.kv_vault.has_vault_pages() ? start_pos : pf_end))
                : pf_end;
            size_t i = start_pos;
            while (i < batch_end) {
                if (sock != ORO_INVALID_SOCK && oro_client_disconnected(sock)) { cancelled = true; break; }
                if (on_prefill_tick && !on_prefill_tick()) { cancelled = true; break; }
                if (do_probe && ((i - start_pos) % std::max<size_t>(1, p_stride) < 8) && eng.prompt_hm_toks < p_target) {
                    eng.probe_prompt_hm = true; eng.step(tok_ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                    i++;
                } else {
                    int bs = (int)std::min<size_t>((size_t)pbs, batch_end - i);
                    if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&tok_ids[i], bs, (int)i);
                    else                      eng.verify_batch(&tok_ids[i], bs, (int)i, true, nullptr);
                    i += (size_t)bs;
                }
            }
            if (!cancelled && i < pf_end) {
                if (eng.kv_vault.has_vault_pages()) {
                    for (; i < pf_end; ++i) {
                        if ((i & 7u) == 0u && sock != ORO_INVALID_SOCK && oro_client_disconnected(sock)) { cancelled = true; break; }
                        if ((i & 7u) == 0u && on_prefill_tick && !on_prefill_tick()) { cancelled = true; break; }
                        eng.step(tok_ids[i], (int)i, true);
                    }
                    eng.kv_vault.fresh_decode_tokens = 0u;
                    eng.kv_vault.decode_ticks_since_recall = 0u;
                } else {
                    while (i < pf_end) {
                        if (sock != ORO_INVALID_SOCK && oro_client_disconnected(sock)) { cancelled = true; break; }
                        if (on_prefill_tick && !on_prefill_tick()) { cancelled = true; break; }
                        int bs = (int)std::min<size_t>((size_t)pbs, pf_end - i);
                        if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&tok_ids[i], bs, (int)i);
                        else                      eng.verify_batch(&tok_ids[i], bs, (int)i, true, nullptr);
                        i += (size_t)bs;
                    }
                }
            }
        } else {
            for (size_t i = start_pos; i + 1 < tok_ids.size(); ++i) {
                if ((i & 15u) == 0u && sock != ORO_INVALID_SOCK && oro_client_disconnected(sock)) { cancelled = true; break; }
                if ((i & 15u) == 0u && on_prefill_tick && !on_prefill_tick()) { cancelled = true; break; }
                if (do_probe && (i % p_stride == 0) && eng.prompt_hm_toks < p_target) {
                    eng.probe_prompt_hm = true; eng.step(tok_ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                } else { eng.step(tok_ids[i], (int)i, true); }
            }
        }
        if (cancelled) {
            printf("[OROCHI CANCEL] Client disconnected mid-prefill — releasing GPU cleanly!\n");
            fflush(stdout);
            if (eng.has_brain()) eng.restore_brain();
            else                 eng.reset();
            cached_msgs.clear();
            cached_tok_ids.clear();
            return;
        }
        if (do_probe) eng.maybe_recycle_from_probe();
    };

    // Unified decode loop helper (supports both plain B=1 and zero-tax lossless --spec!)
    // Includes zero-false-positive 96-token verbatim document-replay guard AND bounded thinking-to-answer pivot
    // so long reasoning turns cleanly close thinking and write the final answer instead of looping in thought.
    auto run_decode_loop_locked = [&](int first_tok, int pos0, int max_tok,
                                      const std::function<bool(int)>& on_token,
                                      int* out_dup_trim_toks = nullptr,
                                      bool started_in_think = false,
                                      bool* out_hit_eos = nullptr) -> bool {
        if (out_dup_trim_toks) *out_dup_trim_toks = 0;
        if (out_hit_eos) *out_hit_eos = false;
        std::vector<int> gen_hist;
        gen_hist.reserve(std::min(max_tok, 4096));
        int think_end_id = -1;
        std::vector<int> pivot_ids;
        if (started_in_think) {
            if (tok.token_to_id("<|eom|>") >= 0 && tok.token_to_id("<|start|>") >= 0 && tok.token_to_id("<|message|>") >= 0) {
                think_end_id = tok.token_to_id("<|eom|>");
                pivot_ids = tok.encode("<|eom|><|start|>assistant to=user<|message|>");
            } else if (tok.token_to_id("</think>") >= 0) {
                think_end_id = tok.token_to_id("</think>");
                pivot_ids = tok.encode("\n</think>\n\n");
            } else if (tok.token_to_id("<channel|>") >= 0) {
                think_end_id = tok.token_to_id("<channel|>");
                pivot_ids = tok.encode("<channel|>");
            }
        }
        int think_cap = 1024;
        if (const char* tc = std::getenv("OROCHI_THINK_CAP")) think_cap = std::max(128, std::atoi(tc));
        bool in_think = (started_in_think && think_end_id >= 0 && !pivot_ids.empty());
        int think_toks = 0;
        auto is_doc_replay = [&]() -> bool {
            const size_t W = 96;
            const size_t MIN_DIST = 512;
            const size_t n = gen_hist.size();
            if (n < W + MIN_DIST) return false;
            const int a0 = gen_hist[n - 1], a1 = gen_hist[n - 2], a2 = gen_hist[n - 3];
            const size_t lim = n - MIN_DIST;
            for (size_t s = 0; s + W <= lim; ++s) {
                if (gen_hist[s + W - 1] != a0 || gen_hist[s + W - 2] != a1 || gen_hist[s + W - 3] != a2) continue;
                bool ok = true;
                for (size_t k = 0; k + 3 < W; ++k) {
                    if (gen_hist[s + k] != gen_hist[n - W + k]) { ok = false; break; }
                }
                if (ok) {
                    if (out_dup_trim_toks) *out_dup_trim_toks = (int)W;
                    return true;
                }
            }
            return false;
        };
        int nxt = first_tok;
        int n_gen = 0;
        int pos_cur = pos0;
        auto do_think_pivot = [&]() -> bool {
            in_think = false;
            if (out_dup_trim_toks) *out_dup_trim_toks = 0;
            for (size_t pi = 0; pi < pivot_ids.size() && pos_cur < eng.max_ctx - 2; ++pi) {
                int pt = pivot_ids[pi];
                if (!on_token(pt)) return false;
                gen_hist.push_back(pt);
                n_gen++;
                bool skip_lm = (pi + 1 < pivot_ids.size());
                int out_t = eng.step(pt, pos_cur++, skip_lm);
                if (!skip_lm) nxt = out_t;
            }
            return true;
        };
        if (eng.spec_enabled()) {
            std::vector<int> emitted;
            bool stop_hit = false;
            while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && !stop_hit) {
                if (is_eos(eng.model.cfg, nxt)) { if (out_hit_eos) *out_hit_eos = true; break; }
                if (!on_token(nxt)) return false;
                if (in_think) { if (nxt == think_end_id) in_think = false; else think_toks++; }
                gen_hist.push_back(nxt);
                n_gen++;
                bool replay = is_doc_replay();
                if (in_think && (replay || think_toks >= think_cap)) {
                    if (!do_think_pivot()) return false;
                    continue;
                }
                if (replay) break;
                if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2) break;
                eng.step_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
                pos_cur += (int)emitted.size();
                for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                    int t_em = emitted[ei];
                    if (is_eos(eng.model.cfg, t_em)) { if (out_hit_eos) *out_hit_eos = true; stop_hit = true; break; }
                    if (!on_token(t_em)) return false;
                    if (in_think) { if (t_em == think_end_id) in_think = false; else think_toks++; }
                    gen_hist.push_back(t_em);
                    n_gen++;
                    if (is_doc_replay()) { stop_hit = true; break; }
                    if (n_gen >= max_tok) { stop_hit = true; break; }
                }
                nxt = emitted.back();
            }
        } else {
            for (int k = 0; k < max_tok && pos_cur < eng.max_ctx - 1; ++k) {
                if (is_eos(eng.model.cfg, nxt)) { if (out_hit_eos) *out_hit_eos = true; break; }
                if (!on_token(nxt)) return false;
                if (in_think) { if (nxt == think_end_id) in_think = false; else think_toks++; }
                gen_hist.push_back(nxt);
                n_gen++;
                bool replay = is_doc_replay();
                if (in_think && (replay || think_toks >= think_cap)) {
                    // Advance KV for the just-emitted token, then inject clean end-of-thought transition
                    eng.step(nxt, pos_cur++, true);
                    if (!do_think_pivot()) return false;
                    continue;
                }
                if (replay) break;
                nxt = eng.step(nxt, pos_cur++, false);
            }
        }
        return true;
    };

    while (true) {
        oro_sock_t cli = accept(srv, nullptr, nullptr);
        if (cli == ORO_INVALID_SOCK) continue;
        int nd = 1; setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, (const char*)&nd, sizeof(nd));

        std::string req;
        char buf[8192];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && req.size() < 65536) {
            auto n = recv(cli, buf, (int)sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            hdr_end = req.find("\r\n\r\n");
        }
        std::string body_str;
        if (hdr_end != std::string::npos) {
            std::string hdrs_low = req.substr(0, hdr_end);
            for (char& c : hdrs_low) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            size_t clp = hdrs_low.find("content-length:");
            if (clp != std::string::npos) {
                size_t cl = std::strtoull(hdrs_low.c_str() + clp + 15, nullptr, 10);
                while (req.size() < hdr_end + 4 + cl) {
                    auto m = recv(cli, buf, (int)sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, (size_t)m);
                }
                body_str = req.substr(hdr_end + 4, cl);
            } else if (hdrs_low.find("transfer-encoding: chunked") != std::string::npos) {
                while (req.find("\r\n0\r\n", hdr_end) == std::string::npos && req.find("0\r\n\r\n", hdr_end) == std::string::npos) {
                    auto m = recv(cli, buf, (int)sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, (size_t)m);
                }
                std::string raw = req.substr(hdr_end + 4);
                size_t p = 0;
                while (p < raw.size()) {
                    size_t crlf = raw.find("\r\n", p);
                    if (crlf == std::string::npos) break;
                    size_t csz = std::strtoull(raw.substr(p, crlf - p).c_str(), nullptr, 16);
                    p = crlf + 2;
                    if (csz == 0) break;
                    if (p + csz <= raw.size()) body_str.append(raw, p, csz);
                    p += csz + 2;
                }
            } else {
                body_str = req.substr(hdr_end + 4);
            }
        }

        auto reply_raw = [&](int code, const char* ctype, const std::string& body) {
            const char* reason = (code == 200) ? "OK" : ((code == 400) ? "Bad Request" : ((code == 404) ? "Not Found" : "Error"));
            std::ostringstream os;
            os << "HTTP/1.1 " << code << " " << reason << "\r\nContent-Type: " << ctype
               << "\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: "
               << body.size() << "\r\nConnection: close\r\n\r\n" << body;
            std::string s = os.str();
            send_all(cli, s.data(), s.size());
            oro_close_sock(cli);
        };
        auto reply_http = [&](int code, const std::string& body) { reply_raw(code, "application/json", body); };

        if (req.rfind("OPTIONS ", 0) == 0) {
            std::string r = std::string("HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: ") +
                            kAnthropicCorsAllowHeaders + "\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
            send_all(cli, r.data(), r.size()); oro_close_sock(cli); continue;
        }
        if (req.rfind("GET / ", 0) == 0 || req.rfind("GET /?", 0) == 0 || req.rfind("GET /index.html", 0) == 0) {
            reply_raw(200, "text/html; charset=utf-8", std::string(OROCHI_STUDIO_HTML, sizeof(OROCHI_STUDIO_HTML) - 1)); continue;
        }
        if (req.rfind("GET /legacy", 0) == 0 || req.rfind("GET /moloch", 0) == 0) {
            reply_raw(200, "text/html; charset=utf-8", OROCHI_CHAT_UI_HTML); continue;
        }

        // ---- Health & llama-server /props ----
        if (req.rfind("GET /health", 0) == 0 || req.rfind("GET /v1/status", 0) == 0) {
            SchedulerStatus ss{};
            if (use_batch_sched) {
                ss = batch_sched.status();
            } else {
                bool busy = false;
                {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    busy = (bg.phase == "prefill" || bg.phase == "stream");
                }
                ss.total_slots      = 1;
                ss.active_slots     = busy ? 1 : 0;
                ss.free_slots       = busy ? 0 : 1;
                ss.prefill_slots    = 0;
                ss.decode_slots     = ss.active_slots;
                ss.queued_requests  = 0;
                ss.max_ctx_per_slot = eng.max_ctx;
            }
            std::ostringstream os;
            const char* qstr = (eng.gpu_s2_active || (eng.dual_brain_active && eng.use_cold_s2))
                             ? "Mixed 4-bit / 2-bit"
                             : ((eng.dual_brain_active && eng.use_cold_s3) ? "Mixed 4-bit / 3-bit" : "4-bit S4");
            char vbuf[32]; std::snprintf(vbuf, sizeof(vbuf), "%.3f", eng.vram_used_gib);
            char mbuf[32]; std::snprintf(mbuf, sizeof(mbuf), "%.1f", eng.brain_mount_ms);
            os << "{\"status\":\"ok\",\"ok\":true,\"ready\":true,\"version\":\"" << OROCHI_VERSION << "\""
               << ",\"model\":\"" << json_escape(active_name) << "\""
               << ",\"gpu\":\"" << json_escape(eng.gpu_name) << "\""
               << ",\"decision_model\":" << (eng.model.cfg.is_decision_model ? "true" : "false")
               << ",\"quant\":\"" << qstr << "\""
               << ",\"backend\":\"Vulkan 1.2 (0% CUDA, 0% Python)\""
               << ",\"vram_gib\":" << vbuf
               << ",\"max_ctx\":" << eng.max_ctx
               << ",\"dp4a\":" << (eng.has_dp4a ? "true" : "false")
               << ",\"prefill_b\":" << eng.prefill_batch_size()
               << ",\"batch_mode\":\"" << (use_batch_sched ? "continuous" : "single") << "\""
               << ",\"total_slots\":" << ss.total_slots
               << ",\"active_slots\":" << ss.active_slots
               << ",\"free_slots\":" << ss.free_slots
               << ",\"prefill_slots\":" << ss.prefill_slots
               << ",\"decode_slots\":" << ss.decode_slots
               << ",\"queued_requests\":" << ss.queued_requests
               << ",\"max_ctx_per_slot\":" << ss.max_ctx_per_slot
               << ",\"kv_slabs\":" << eng.num_kv_slabs
               << ",\"brain\":\"" << json_escape(eng.has_brain() ? eng.brain_name : "") << "\""
               << ",\"brain_tokens\":" << (eng.has_brain() ? eng.brain_base_tok_ids.size() : 0)
               << ",\"brain_mount_ms\":" << mbuf
               << ",\"kv_mode\":\"" << (eng.kv_vault.active ? "kv_vault_vram" : (eng.kv_on_host ? (eng.kv_int8 ? "host_pcie_int8" : "host_pcie_4bit") : (eng.kv_int8 ? "gpu_vram_int8" : "gpu_vram_4bit"))) << "\"}";
            reply_http(200, os.str()); continue;
        }
        if (req.rfind("GET /props", 0) == 0) {
            reply_http(200, llama_props_json(active_name, eng)); continue;
        }

        // ---- Ollama Native Metadata Endpoints ----
        if (req.rfind("GET /api/version", 0) == 0) {
            reply_http(200, ollama_version_json()); continue;
        }
        if (req.rfind("GET /api/tags", 0) == 0) {
            auto avail = discover_local_models(models_dir, active_spec, active_name);
            reply_http(200, ollama_tags_json(avail, active_name, eng)); continue;
        }
        if (req.rfind("GET /api/ps", 0) == 0) {
            reply_http(200, ollama_ps_json(active_name, eng)); continue;
        }
        if (req.rfind("POST /api/show", 0) == 0) {
            reply_http(200, ollama_show_json(active_name, eng)); continue;
        }

        // ---- OpenAI /v1/models & Web UI /api/models ----
        if (req.rfind("GET /v1/models", 0) == 0 || req.rfind("GET /models", 0) == 0) {
            auto avail = discover_local_models(models_dir, active_spec, active_name);
            std::ostringstream os;
            os << "{\"object\":\"list\",\"data\":[";
            for (size_t i = 0; i < avail.size(); ++i) {
                if (i > 0) os << ",";
                os << "{\"id\":\"" << json_escape(avail[i].name) << "\",\"object\":\"model\",\"owned_by\":\"orochi\"}";
            }
            os << "]}";
            reply_http(200, os.str()); continue;
        }
        if (req.rfind("GET /api/models", 0) == 0) {
            auto avail = discover_local_models(models_dir, active_spec, active_name);
            std::ostringstream os;
            char vbuf[32]; std::snprintf(vbuf, sizeof(vbuf), "%.3f", eng.vram_used_gib);
            os << "{\"active\":\"" << json_escape(active_name) << "\",\"vram_gib\":" << vbuf
               << ",\"spec\":" << (eng.spec_enabled() ? "true" : "false")
               << ",\"dp4a\":" << (eng.has_dp4a ? "true" : "false")
               << ",\"models\":[";
            for (size_t i = 0; i < avail.size(); ++i) {
                if (i > 0) os << ",";
                os << "{\"name\":\"" << json_escape(avail[i].name) << "\",\"size_bytes\":" << avail[i].size_bytes << "}";
            }
            os << "]}";
            reply_http(200, os.str()); continue;
        }

        // ---- Persistent Repo Brains (.orokv): GET /api/brains, POST /api/brain/mount, POST /api/brain/reset ----
        auto brains_status_json = [&]() -> std::string {
            auto avail = discover_local_brains(brains_dir, eng.brain_path);
            uint64_t cur_arch = compute_model_arch_hash(eng.model.cfg);
            std::ostringstream os;
            char mbuf[32]; std::snprintf(mbuf, sizeof(mbuf), "%.1f", eng.brain_mount_ms);
            os << "{\"active\":\"" << json_escape(eng.has_brain() ? eng.brain_name : "") << "\""
               << ",\"active_path\":\"" << json_escape(eng.has_brain() ? eng.brain_path : "") << "\""
               << ",\"active_tokens\":" << (eng.has_brain() ? eng.brain_base_tok_ids.size() : 0)
               << ",\"active_bytes\":" << (eng.has_brain() ? eng.brain_file_bytes : 0)
               << ",\"mount_ms\":" << mbuf
               << ",\"manifest\":" << (eng.has_brain() && !eng.brain_manifest_json.empty() ? eng.brain_manifest_json : "null")
               << ",\"brains\":[";
            for (size_t i = 0; i < avail.size(); ++i) {
                if (i > 0) os << ",";
                os << "{\"name\":\"" << json_escape(avail[i].name) << "\""
                   << ",\"path\":\"" << json_escape(avail[i].path) << "\""
                   << ",\"size_bytes\":" << avail[i].size_bytes
                   << ",\"n_tokens\":" << avail[i].n_tokens
                   << ",\"compatible\":" << (avail[i].arch_hash == cur_arch ? "true" : "false") << "}";
            }
            os << "]}";
            return os.str();
        };
        if (req.rfind("GET /api/brains", 0) == 0) {
            reply_http(200, brains_status_json()); continue;
        }
        if (req.rfind("POST /api/brain/reset", 0) == 0) {
            if (use_batch_sched) {
                batch_sched.cancel_all();
                reply_http(200, "{\"ok\":true,\"batch_mode\":\"continuous\"}");
                continue;
            }
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            cached_msgs.clear();
            cached_tok_ids.clear();
            if (eng.has_brain()) eng.restore_brain();
            else                 eng.reset();
            reply_http(200, "{\"ok\":true,\"brain_tokens\":" + std::to_string(eng.has_brain() ? eng.brain_base_tok_ids.size() : 0) + "}");
            continue;
        }
        if (req.rfind("POST /api/brain/mount", 0) == 0) {
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::string target = extract_json_string_field(body_str, "brain");
            std::lock_guard<std::mutex> lk(gpu_mu);
            cached_msgs.clear();
            cached_tok_ids.clear();
            if (target.empty() || target == "none") {
                eng.unmount_brain();
                reply_http(200, "{\"ok\":true,\"status\":" + brains_status_json() + "}");
                continue;
            }
            std::string resolved;
            auto avail = discover_local_brains(brains_dir, eng.brain_path);
            for (const auto& b : avail) {
                if (b.name == target || b.path == target) { resolved = b.path; break; }
            }
            if (resolved.empty()) {
                std::error_code ec;
                if (std::filesystem::exists(target, ec)) resolved = target;
                else if (std::filesystem::exists(brains_dir + "/" + target, ec)) resolved = brains_dir + "/" + target;
            }
            if (resolved.empty()) {
                reply_http(400, "{\"ok\":false,\"error\":\"Brain file not found: " + json_escape(target) + "\"}");
                continue;
            }
            std::string err;
            if (!eng.load_brain(resolved, err)) {
                reply_http(400, "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}");
                continue;
            }
            reply_http(200, "{\"ok\":true,\"status\":" + brains_status_json() + "}");
            continue;
        }

        // ---- Live --spec Toggle & Zero-Leak Model Hot-Switch ----
        if (req.rfind("POST /api/spec", 0) == 0) {
            bool en = ModelConfig::get_bool(body_str, "enabled", !eng.enable_ngram_spec);
            eng.enable_ngram_spec = en;
            reply_http(200, std::string("{\"ok\":true,\"spec\":") + (eng.spec_enabled() ? "true" : "false") + "}");
            continue;
        }
        if (req.rfind("POST /api/switch", 0) == 0) {
            if (use_batch_sched) {
                reply_http(400, "{\"ok\":false,\"error\":\"hot-switch disabled while --slots > 1 continuous batching is active\"}");
                continue;
            }
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::string target = extract_json_string_field(body_str, "model");
            int req_ctx = ModelConfig::get_int(body_str, "ctx", 0);
            std::lock_guard<std::mutex> lk(gpu_mu);
            std::string err;
            double lsec = 0.0;
            if (!hot_switch_model_locked(target, req_ctx, err, lsec)) {
                reply_http(400, "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}");
                continue;
            }
            char resp[512];
            std::snprintf(resp, sizeof(resp),
                          "{\"ok\":true,\"model\":\"%s\",\"vram_gib\":%.3f,\"max_ctx\":%d,\"load_sec\":%.2f,\"dp4a\":%s,\"prefill_b\":%d,\"spec\":%s}",
                          json_escape(active_name).c_str(), eng.vram_used_gib, eng.max_ctx, lsec,
                          eng.has_dp4a ? "true" : "false", eng.prefill_batch_size(), eng.spec_enabled() ? "true" : "false");
            reply_http(200, resp); continue;
        }

        if (req.rfind("POST /v1/decisions", 0) == 0 && hdr_end != std::string::npos) {
            std::lock_guard<std::mutex> lk(gpu_mu);
            int code = 200;
            std::string resp = execute_decision_json(eng, tok, active_name, body_str, code);
            reply_http(code, resp);
            continue;
        }

        // ---- Safari-Proof Background Job API: POST /api/start, GET /api/poll, POST /api/stop ----
        if (req.rfind("POST /api/stop", 0) == 0) {
            bg.cancel_req.store(true);
            reply_http(200, "{\"ok\":true}"); continue;
        }
        if (req.rfind("GET /api/poll", 0) == 0) {
            std::lock_guard<std::mutex> lk(bg.state_mu);
            char hdr[384];
            std::snprintf(hdr, sizeof(hdr),
                          "{\"job_id\":%llu,\"phase\":\"%s\",\"pf_done\":%d,\"pf_total\":%d,\"pf_cached\":%d,\"pf_ms\":%.1f,\"tok\":%d,\"tps\":%.2f,\"sec\":%.2f,\"vram_gib\":%.3f,\"text\":\"",
                          (unsigned long long)bg.job_id, bg.phase.c_str(), bg.pf_done, bg.pf_total, bg.pf_cached, bg.pf_ms,
                          bg.tok_count, bg.tps, bg.sec, eng.vram_used_gib);
            reply_http(200, std::string(hdr) + json_escape(bg.text) + "\"}");
            continue;
        }
        if (req.rfind("POST /api/start", 0) == 0) {
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();

            auto msgs = parse_messages(body_str);
            int max_tok = ModelConfig::get_int(body_str, "max_tokens", eng.max_ctx);
            bool think  = ModelConfig::get_bool(body_str, "think", false);
            double def_t = (think && eng.model.cfg.default_temp > 0.0f) ? (double)eng.model.cfg.default_temp : 0.6;
            double temp = ModelConfig::get_double(body_str, "temperature", def_t);

            uint64_t jid = next_job_id++;
            {
                std::lock_guard<std::mutex> lk(bg.state_mu);
                bg.job_id = jid;
                bg.phase = "prefill";
                bg.pf_done = 0; bg.pf_total = 0; bg.pf_cached = 0; bg.pf_ms = 0.0;
                bg.tok_count = 0; bg.tps = 0.0; bg.sec = 0.0;
                bg.text.clear();
                bg.cancel_req.store(false);
            }

            bg_worker = std::thread([&, msgs, max_tok, temp, think]() {
                std::lock_guard<std::mutex> glk(gpu_mu);
                auto t_all = std::chrono::steady_clock::now();
                eng.samp_temp = (float)temp;
                std::vector<int> ids = build_prompt_ids(msgs, think);
                if ((int)ids.size() >= eng.max_ctx - 128) {
                    ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (eng.max_ctx - 512)));
                }
                size_t pf_start = prepare_kv_prefix_locked(ids);
                if (pf_start > 0) printf("[OROCHI PREFIX CACHE HIT] Reused %zu/%zu cached KV+DeltaNet tokens (0s re-prefill!)\n", pf_start, ids.size());
                fflush(stdout);
                {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.pf_total = (int)ids.size();
                    bg.pf_done = (int)pf_start;
                    bg.pf_cached = (int)pf_start;
                }
                const int pbs = eng.prefill_batch_size();
                size_t pf_new = (ids.size() > pf_start + 1) ? (ids.size() - 1 - pf_start) : 0;
                bool do_probe = (eng.dual_brain_active && !eng.gpu_s2_active && !eng.pcie_cold_active && pf_new >= 64 && (!eng.prompt_recycled_once || pf_start == 0));
                int p_target = (pf_new >= 256) ? 24 : 12;
                if (const char* pt = std::getenv("OROCHI_PROBE_TOKS")) p_target = std::max(4, std::atoi(pt));
                size_t p_stride = do_probe ? std::max<size_t>(1, pf_new / (size_t)p_target) : 1;
                if (do_probe) eng.begin_prompt_probe();
                if (!eng.jit_active() && (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe)) {
                    size_t pf_end = ids.size() - 1;
                    size_t batch_end = eng.kv_vault.active
                        ? ((pf_end > pf_start + 64) ? (pf_end - 64) : (eng.kv_vault.has_vault_pages() ? pf_start : pf_end))
                        : pf_end;
                    size_t i = pf_start;
                    while (i < batch_end && !bg.cancel_req.load()) {
                        if (do_probe && ((i - pf_start) % std::max<size_t>(1, p_stride) < 8) && eng.prompt_hm_toks < p_target) {
                            eng.probe_prompt_hm = true; eng.step(ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                            i++;
                        } else {
                            int bs = (int)std::min<size_t>((size_t)pbs, batch_end - i);
                            if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&ids[i], bs, (int)i);
                            else                      eng.verify_batch(&ids[i], bs, (int)i, true, nullptr);
                            i += (size_t)bs;
                        }
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.pf_done = (int)i;
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    }
                    if (!bg.cancel_req.load() && i < pf_end) {
                        if (eng.kv_vault.has_vault_pages()) {
                            for (; i < pf_end && !bg.cancel_req.load(); ++i) {
                                eng.step(ids[i], (int)i, true);
                                if (((i + 1) & 7u) == 0u || i + 1 == pf_end) {
                                    std::lock_guard<std::mutex> lk(bg.state_mu);
                                    bg.pf_done = (int)(i + 1);
                                    bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                                }
                            }
                            eng.kv_vault.fresh_decode_tokens = 0u;
                            eng.kv_vault.decode_ticks_since_recall = 0u;
                        } else {
                            while (i < pf_end && !bg.cancel_req.load()) {
                                int bs = (int)std::min<size_t>((size_t)pbs, pf_end - i);
                                if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&ids[i], bs, (int)i);
                                else                      eng.verify_batch(&ids[i], bs, (int)i, true, nullptr);
                                i += (size_t)bs;
                                std::lock_guard<std::mutex> lk(bg.state_mu);
                                bg.pf_done = (int)i;
                                bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                            }
                        }
                    }
                } else {
                    for (size_t i = pf_start; i + 1 < ids.size(); ++i) {
                        if (bg.cancel_req.load()) break;
                        if (do_probe && (i % p_stride == 0) && eng.prompt_hm_toks < p_target) {
                            eng.probe_prompt_hm = true; eng.step(ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                        } else {
                            eng.step(ids[i], (int)i, true);
                        }
                        if (((i + 1) & 15u) == 0u || i + 2 == ids.size()) {
                            std::lock_guard<std::mutex> lk(bg.state_mu);
                            bg.pf_done = (int)(i + 1);
                            bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                        }
                    }
                }
                if (do_probe && !bg.cancel_req.load()) eng.maybe_recycle_from_probe();
                if (bg.cancel_req.load()) {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.phase = "stopped"; return;
                }
                int nxt = 0;
                if (!eng.jit_active() && eng.dual_brain_active && eng.spec_k > 0) {
                    int last_id = ids.back();
                    eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
                } else {
                    nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
                }
                auto t_dec = std::chrono::steady_clock::now();
                double pf_ms_val = std::chrono::duration<double, std::milli>(t_dec - t_all).count();
                int n_gen = 0;
                {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.phase = "stream";
                    bg.pf_done = (int)ids.size();
                    bg.pf_ms = pf_ms_val;
                }
                int dup_trim_toks = 0;
                std::vector<size_t> piece_lens;
                piece_lens.reserve(4096);
                run_decode_loop_locked(nxt, (int)ids.size(), max_tok, [&](int tid) -> bool {
                    if (bg.cancel_req.load()) return false;
                    std::string piece = tok.decode_token(tid);
                    piece_lens.push_back(piece.size());
                    n_gen++;
                    double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec).count());
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.text += piece;
                    bg.tok_count = n_gen;
                    bg.tps = (double)n_gen / dt;
                    bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    return true;
                }, &dup_trim_toks, think);
                {
                    std::string final_gen;
                    {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        if (dup_trim_toks > 0 && (int)piece_lens.size() >= dup_trim_toks) {
                            size_t trim_bytes = 0;
                            for (int ti = 0; ti < dup_trim_toks; ++ti) trim_bytes += piece_lens[piece_lens.size() - 1 - ti];
                            if (trim_bytes < bg.text.size()) bg.text.resize(bg.text.size() - trim_bytes);
                            while (!bg.text.empty() && (bg.text.back() == '\n' || bg.text.back() == ' ' || bg.text.back() == '\r')) bg.text.pop_back();
                            bg.tok_count = std::max(0, bg.tok_count - dup_trim_toks);
                        }
                        final_gen = bg.text;
                        bg.phase = bg.cancel_req.load() ? "stopped" : "done";
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    }
                    if (!bg.cancel_req.load() && !final_gen.empty()) {
                        cached_msgs = msgs;
                        cached_msgs.push_back({"assistant", final_gen});
                        cached_tok_ids = eng.kv_tok_ids;
                    } else {
                        cached_msgs.clear();
                        cached_tok_ids.clear();
                    }
                }
                eng.promote_hot_experts(2);
            });

            char resp[64];
            std::snprintf(resp, sizeof(resp), "{\"job_id\":%llu}", (unsigned long long)jid);
            reply_http(200, resp);
            continue;
        }

        // ---- Native Ollama POST /api/chat & POST /api/generate ----
        if ((req.rfind("POST /api/chat", 0) == 0 || req.rfind("POST /api/generate", 0) == 0) && hdr_end != std::string::npos) {
            bool is_gen = (req.rfind("POST /api/generate", 0) == 0);
            bool stream = ModelConfig::get_bool(body_str, "stream", true);
            bool think  = ModelConfig::get_bool(body_str, "think", false);
            int max_tok = eng.max_ctx;
            double temp = 0.2;
            parse_ollama_options(body_str, eng.max_ctx, 0.2, max_tok, temp);
            std::string req_model = extract_json_string_field(body_str, "model");

            if (use_batch_sched) {
                std::string mname_copy = active_name;
                std::thread([&, cli, body = std::move(body_str), is_gen, stream, think, max_tok, temp, mname_copy]() {
                    std::vector<std::pair<std::string, std::string>> msgs;
                    if (is_gen) {
                        std::string sys = extract_json_string_field(body, "system");
                        std::string pr  = extract_json_string_field(body, "prompt");
                        if (!sys.empty()) msgs.push_back({"system", sys});
                        msgs.push_back({"user", pr});
                    } else {
                        msgs = parse_messages(body);
                    }
                    bool raw_mode = is_gen && ModelConfig::get_bool(body, "raw", false);
                    std::vector<int> ids = raw_mode
                        ? tok.encode(extract_json_string_field(body, "prompt"))
                        : tok.encode(format_chat_msgs(tok, eng.model.cfg, msgs, think));
                    if (ids.empty()) ids.push_back(1);
                    SlotSamplingParams sp{};
                    sp.temp            = std::max(0.0f, (float)temp);
                    sp.top_p           = eng.samp_top_p;
                    sp.top_k           = eng.samp_top_k;
                    sp.repeat_penalty  = eng.samp_rep_pen;
                    sp.enable_thinking = think;
                    auto t_sub = std::chrono::steady_clock::now();
                    auto chan = submit_batch_req(std::move(ids), max_tok, sp);
                    if (stream) {
                        std::string sh = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\n"
                                         "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                        if (!send_all(cli, sh.data(), sh.size())) {
                            chan->cancel->store(true, std::memory_order_release);
                            oro_close_sock(cli);
                            return;
                        }
                        bool broken = false;
                        while (!broken) {
                            std::deque<std::string> local_pieces;
                            bool is_done = false;
                            {
                                std::unique_lock<std::mutex> lk(chan->mu);
                                chan->cv.wait_for(lk, std::chrono::milliseconds(100), [&]() {
                                    return !chan->pieces.empty() || chan->done;
                                });
                                local_pieces.swap(chan->pieces);
                                is_done = chan->done;
                            }
                            if (oro_client_disconnected(cli)) {
                                broken = true;
                                chan->cancel->store(true, std::memory_order_release);
                                break;
                            }
                            for (const auto& piece : local_pieces) {
                                std::string line = is_gen
                                    ? ollama_generate_chunk_json(mname_copy, piece, false)
                                    : ollama_chat_chunk_json(mname_copy, piece, false);
                                if (!send_all(cli, line.data(), line.size())) {
                                    broken = true;
                                    chan->cancel->store(true, std::memory_order_release);
                                    break;
                                }
                            }
                            if (broken || is_done) break;
                        }
                        if (!broken) {
                            SlotMetrics m{};
                            { std::lock_guard<std::mutex> lk(chan->mu); m = chan->metrics; }
                            uint64_t tot_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t_sub).count();
                            uint64_t pf_ns = (uint64_t)(m.ttft_ms * 1e6);
                            uint64_t eval_ns = (tot_ns > pf_ns) ? (tot_ns - pf_ns) : 1ULL;
                            std::string fin = is_gen
                                ? ollama_generate_chunk_json(mname_copy, "", true, (size_t)m.prompt_toks, m.gen_toks, pf_ns, eval_ns)
                                : ollama_chat_chunk_json(mname_copy, "", true, (size_t)m.prompt_toks, m.gen_toks, pf_ns, eval_ns);
                            send_all(cli, fin.data(), fin.size());
                        }
                        oro_close_sock(cli);
                    } else {
                        while (true) {
                            bool is_done = false;
                            {
                                std::unique_lock<std::mutex> lk(chan->mu);
                                chan->cv.wait_for(lk, std::chrono::milliseconds(150), [&]() { return chan->done; });
                                is_done = chan->done;
                            }
                            if (is_done) break;
                            if (oro_client_disconnected(cli)) {
                                chan->cancel->store(true, std::memory_order_release);
                                oro_close_sock(cli);
                                return;
                            }
                        }
                        SlotMetrics m{};
                        { std::lock_guard<std::mutex> lk(chan->mu); m = chan->metrics; }
                        uint64_t tot_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t_sub).count();
                        uint64_t pf_ns = (uint64_t)(m.ttft_ms * 1e6);
                        uint64_t eval_ns = (tot_ns > pf_ns) ? (tot_ns - pf_ns) : 1ULL;
                        std::string resp = is_gen
                            ? ollama_generate_chunk_json(mname_copy, m.full_text, true, (size_t)m.prompt_toks, m.gen_toks, pf_ns, eval_ns)
                            : ollama_chat_chunk_json(mname_copy, m.full_text, true, (size_t)m.prompt_toks, m.gen_toks, pf_ns, eval_ns);
                        std::ostringstream os;
                        os << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store\r\n"
                           << "Access-Control-Allow-Origin: *\r\nContent-Length: " << resp.size()
                           << "\r\nConnection: close\r\n\r\n" << resp;
                        std::string s = os.str();
                        send_all(cli, s.data(), s.size());
                        oro_close_sock(cli);
                    }
                }).detach();
                continue;
            }

            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);

            if (!req_model.empty() && req_model != active_name && req_model != active_spec) {
                std::string sw_err; double lsec = 0.0;
                // Auto-switch only if requested model matches an actual local file/model
                auto avail = discover_local_models(models_dir, active_spec, active_name);
                for (const auto& e : avail) {
                    if (e.name == req_model || e.path == req_model) {
                        if (!hot_switch_model_locked(req_model, 0, sw_err, lsec)) {
                            reply_http(400, "{\"error\":\"" + json_escape(sw_err) + "\"}");
                            goto done_req;
                        }
                        break;
                    }
                }
            }

            {
                std::vector<std::pair<std::string, std::string>> msgs;
                if (is_gen) {
                    std::string sys = extract_json_string_field(body_str, "system");
                    std::string pr  = extract_json_string_field(body_str, "prompt");
                    if (!sys.empty()) msgs.push_back({"system", sys});
                    msgs.push_back({"user", pr});
                } else {
                    msgs = parse_messages(body_str);
                }

                eng.samp_temp = (float)temp;
                bool raw_mode = is_gen && ModelConfig::get_bool(body_str, "raw", false);
                std::vector<int> ids = raw_mode ? tok.encode(extract_json_string_field(body_str, "prompt"))
                                                : build_prompt_ids(msgs, think);
                if (ids.empty()) ids.push_back(1);
                if ((int)ids.size() >= eng.max_ctx - 64) {
                    ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (eng.max_ctx - 256)));
                }
                size_t pf_start = prepare_kv_prefix_locked(ids);

                auto t_pf0 = std::chrono::steady_clock::now();
                bool cancelled = false;
                if (stream) {
                    std::string sh = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\n"
                                     "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                    if (!send_all(cli, sh.data(), sh.size())) { oro_close_sock(cli); continue; }
                }
                prefill_tokens_locked(cli, ids, pf_start, cancelled);
                if (cancelled) { oro_close_sock(cli); continue; }

                int nxt = 0;
                if (!eng.jit_active() && eng.dual_brain_active && eng.spec_k > 0) {
                    int last_id = ids.back();
                    eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
                } else {
                    nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
                }
                auto t_dec0 = std::chrono::steady_clock::now();
                uint64_t pf_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t_dec0 - t_pf0).count();

                int n_gen = 0;
                std::string final_gen;
                bool alive = run_decode_loop_locked(nxt, (int)ids.size(), max_tok, [&](int tid) -> bool {
                    std::string piece = tok.decode_token(tid);
                    final_gen += piece;
                    n_gen++;
                    if (stream) {
                        std::string line = is_gen
                            ? ollama_generate_chunk_json(active_name, piece, false)
                            : ollama_chat_chunk_json(active_name, piece, false);
                        return send_all(cli, line.data(), line.size());
                    }
                    return true;
                });
                uint64_t eval_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_dec0).count();

                if (stream) {
                    if (alive) {
                        std::string fin = is_gen
                            ? ollama_generate_chunk_json(active_name, "", true, ids.size(), n_gen, pf_ns, eval_ns)
                            : ollama_chat_chunk_json(active_name, "", true, ids.size(), n_gen, pf_ns, eval_ns);
                        send_all(cli, fin.data(), fin.size());
                    }
                    oro_close_sock(cli);
                } else {
                    std::string resp = is_gen
                        ? ollama_generate_chunk_json(active_name, final_gen, true, ids.size(), n_gen, pf_ns, eval_ns)
                        : ollama_chat_chunk_json(active_name, final_gen, true, ids.size(), n_gen, pf_ns, eval_ns);
                    reply_http(200, resp);
                }

                if (alive && !raw_mode && !final_gen.empty()) {
                    cached_msgs = msgs;
                    cached_msgs.push_back({"assistant", final_gen});
                    cached_tok_ids = eng.kv_tok_ids;
                } else {
                    cached_msgs.clear();
                    cached_tok_ids.clear();
                }
                eng.promote_hot_experts(2);
            }
            done_req:
            continue;
        }

        // ---- Pure-Vulkan Live JIT Trainer Endpoints (/v1/jit/status, /v1/jit/reset, /v1/jit/train) ----
        if (req.rfind("GET /v1/jit/status", 0) == 0) {
            std::lock_guard<std::mutex> lk(gpu_mu);
            char jb[512];
            std::snprintf(jb, sizeof(jb),
                "{\"ok\":true,\"initialized\":%s,\"active\":%s,\"adapter_mb\":%.2f,\"vram_mb\":%.2f,"
                "\"steps_total\":%d,\"last_loss_before\":%.4f,\"last_loss_after\":%.4f,\"last_train_ms\":%.1f}",
                eng.jit_ttt_init ? "true" : "false",
                eng.jit_active() ? "true" : "false",
                eng.jit_ttt_init ? eng.jit_ttt.adapter_mb() : 0.0,
                eng.jit_ttt_init ? eng.jit_ttt.vram_mb() : 0.0,
                eng.jit_steps_total, eng.jit_last_loss_before, eng.jit_last_loss_after, eng.jit_last_train_ms);
            reply_http(200, jb);
            continue;
        }

        if (req.rfind("POST /v1/jit/reset", 0) == 0) {
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            auto wp = eng.jit_reset_adapter();
            cached_msgs.clear();
            cached_tok_ids.clear();
            char jb[256];
            std::snprintf(jb, sizeof(jb),
                "{\"ok\":true,\"wiped\":%s,\"max_abs_param_after\":%.6f,\"bytes_retained\":%zu}",
                wp.wiped ? "true" : "false", wp.max_abs_param_after, wp.bytes_retained);
            reply_http(200, jb);
            continue;
        }

        if (req.rfind("POST /v1/jit/train", 0) == 0 && hdr_end != std::string::npos) {
            std::string body = body_str;
            std::string prompt_txt = extract_json_string_field(body, "prompt");
            std::string target_txt = extract_json_string_field(body, "target");
            std::string sys_txt    = extract_json_string_field(body, "system");
            if (prompt_txt.empty() || target_txt.empty()) {
                reply_http(400, "{\"ok\":false,\"error\":\"prompt and target are required\"}");
                continue;
            }
            orochi::ttt::TrainConfig tcfg;
            tcfg.steps = std::clamp(ModelConfig::get_int(body, "steps", 35), 1, 200);
            tcfg.lr = (float)ModelConfig::get_double(body, "lr", 0.004);
            tcfg.alpha = (float)ModelConfig::get_double(body, "alpha", 1.0);
            tcfg.prompt_anchor_lambda = (float)ModelConfig::get_double(body, "anchor_lambda", 0.08);
            tcfg.continue_adapter = ModelConfig::get_bool(body, "continue_adapter", true);
            tcfg.max_seq_len = std::clamp(ModelConfig::get_int(body, "max_seq_len", 4096), 64, 8192);

            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);

            std::vector<std::pair<std::string, std::string>> pmsgs;
            if (!sys_txt.empty()) pmsgs.push_back({"system", sys_txt});
            pmsgs.push_back({"user", prompt_txt});
            std::vector<int> p_ids = build_prompt_ids(pmsgs, false);
            std::vector<int> t_ids = tok.encode(target_txt);
            if (!eng.model.cfg.eos_token_ids.empty()) {
                t_ids.push_back(eng.model.cfg.eos_token_ids[0]);
            }

            auto tres = eng.jit_train_pair(p_ids, t_ids, tcfg);
            cached_msgs.clear();
            cached_tok_ids.clear();

            char jb[640];
            std::snprintf(jb, sizeof(jb),
                "{\"ok\":%s,\"backend\":\"%s\",\"steps_run\":%d,\"total_tokens\":%d,\"target_tokens\":%d,"
                "\"active_vocab_size\":%d,\"loss_before\":%.4f,\"loss_after\":%.4f,"
                "\"full_vocab_loss_before\":%.4f,\"full_vocab_loss_after\":%.4f,"
                "\"train_ms\":%.1f,\"adapter_mb\":%.2f,\"vram_mb\":%.2f,\"steps_total\":%d}",
                (tres.steps_run > 0) ? "true" : "false", tres.backend.c_str(),
                tres.steps_run, tres.total_tokens, tres.target_tokens, tres.active_vocab_size,
                tres.loss_before, tres.loss_after, tres.full_vocab_loss_before, tres.full_vocab_loss_after,
                tres.train_ms, tres.adapter_mb, tres.vram_mb, eng.jit_steps_total);
            reply_http(200, jb);
            continue;
        }

        // ---- ONI-JIT v3: Pure-Vulkan 36-Layer In-Place TTT + LISA-LoRA Endpoints (Lock-Free Status!) ----
        if (req.rfind("GET /v1/lora/status", 0) == 0) {
            bool is_tr = eng.lora_is_training.load();
            int  cstep = eng.lora_cur_step.load();
            int  tstep = eng.lora_tot_steps.load();
            float sloss = eng.lora_start_loss.load();
            float closs = eng.lora_cur_loss.load();
            char jb[1024];
            std::snprintf(jb, sizeof(jb),
                "{\"ok\":true,\"initialized\":%s,\"active\":%s,\"training\":%s,\"cur_step\":%d,\"tot_steps\":%d,"
                "\"start_loss\":%.4f,\"cur_loss\":%.4f,\"rank\":%d,\"layers\":%d,\"lisa_gamma\":%d,"
                "\"params_millions\":%.2f,\"vram_mb\":%.2f,\"steps_total\":%d,"
                "\"last_loss_before\":%.4f,\"last_loss_after\":%.4f,\"last_train_ms\":%.1f,"
                "\"early_shift\":%.5f,\"mid_shift\":%.5f,\"late_shift\":%.5f,"
                "\"attn_shift\":%.5f,\"mlp_shift\":%.5f,"
                "\"repo_prune_active\":%s,\"repo_pruned_channels\":%d,\"repo_total_channels\":%d,\"repo_energy_retained\":%.2f}",
                eng.lora_init ? "true" : "false",
                eng.lora_active() ? "true" : "false",
                is_tr ? "true" : "false", cstep, tstep, sloss, closs,
                eng.lora_rank, eng.model.cfg.num_hidden_layers, eng.lora_last_gamma,
                eng.lora_init ? ((double)eng.lora_total_floats / 1e6) : 0.0,
                eng.lora_vram_mb, eng.lora_steps_total,
                eng.lora_last_loss_before, eng.lora_last_loss_after, eng.lora_last_train_ms,
                eng.lora_early_shift, eng.lora_mid_shift, eng.lora_late_shift,
                eng.lora_attn_shift, eng.lora_mlp_shift,
                eng.repo_prune_active ? "true" : "false",
                eng.repo_pruned_channels, eng.repo_total_channels, eng.repo_energy_retained);
            reply_http(200, jb);
            continue;
        }

        if (req.rfind("POST /v1/lora/prune_repo", 0) == 0 && hdr_end != std::string::npos) {
            std::string corpus = extract_json_string_field(body_str, "corpus");
            float ratio = (float)ModelConfig::get_double(body_str, "prune_ratio", 0.10);
            if (corpus.empty()) {
                reply_http(400, "{\"ok\":false,\"error\":\"corpus text is required\"}");
                continue;
            }
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            cached_msgs.clear();
            cached_tok_ids.clear();
            std::vector<int> all_ids = tok.encode(corpus);
            std::vector<std::vector<int>> seqs;
            const int chunk_cap = 2048;
            for (size_t off = 0; off < all_ids.size(); off += chunk_cap) {
                size_t end = std::min(all_ids.size(), off + chunk_cap);
                seqs.emplace_back(all_ids.begin() + off, all_ids.begin() + end);
            }
            auto pres = eng.lora_profile_and_prune_repo(seqs, ratio);
            cached_msgs.clear();
            cached_tok_ids.clear();
            char jb[512];
            if (pres.ok) {
                std::snprintf(jb, sizeof(jb),
                    "{\"ok\":true,\"chunks_profiled\":%d,\"tokens_profiled\":%d,\"channels_total\":%d,"
                    "\"channels_pruned\":%d,\"prune_ratio\":%.4f,\"energy_retained_pct\":%.2f,\"elapsed_ms\":%.1f}",
                    pres.chunks_profiled, pres.tokens_profiled, pres.channels_total,
                    pres.channels_pruned, pres.prune_ratio, pres.energy_retained_pct, pres.elapsed_ms);
                reply_http(200, jb);
            } else {
                reply_http(500, "{\"ok\":false,\"error\":\"" + json_escape(pres.error) + "\"}");
            }
            continue;
        }

        if (req.rfind("POST /v1/lora/reset", 0) == 0) {
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            auto wp = eng.lora_reset_adapter();
            cached_msgs.clear();
            cached_tok_ids.clear();
            char jb[256];
            std::snprintf(jb, sizeof(jb),
                "{\"ok\":true,\"wiped\":%s,\"max_abs_b_after\":%.6f,\"bytes_retained\":%zu}",
                wp.wiped ? "true" : "false", wp.max_abs_b_after, wp.bytes_retained);
            reply_http(200, jb);
            continue;
        }

        if (req.rfind("POST /v1/lora/save", 0) == 0 && hdr_end != std::string::npos) {
            std::string path = extract_json_string_field(body_str, "path");
            if (path.empty()) path = "/root/oni-jit/adapters/latest.onilora";
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            std::string err;
            bool ok = eng.lora_save_file(path, err);
            std::string jb = ok
                ? ("{\"ok\":true,\"path\":\"" + json_escape(path) + "\",\"steps_total\":" + std::to_string(eng.lora_steps_total) + "}")
                : ("{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}");
            reply_http(ok ? 200 : 400, jb);
            continue;
        }

        if (req.rfind("POST /v1/lora/load", 0) == 0 && hdr_end != std::string::npos) {
            std::string path = extract_json_string_field(body_str, "path");
            if (path.empty()) path = "/root/oni-jit/adapters/latest.onilora";
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            std::string err;
            bool ok = eng.lora_load_file(path, err);
            cached_msgs.clear();
            cached_tok_ids.clear();
            char jb[512];
            if (ok) {
                std::snprintf(jb, sizeof(jb),
                    "{\"ok\":true,\"path\":\"%s\",\"steps_total\":%d,\"early_shift\":%.5f,\"mid_shift\":%.5f,\"late_shift\":%.5f}",
                    json_escape(path).c_str(), eng.lora_steps_total, eng.lora_early_shift, eng.lora_mid_shift, eng.lora_late_shift);
            } else {
                std::snprintf(jb, sizeof(jb), "{\"ok\":false,\"error\":\"%s\"}", json_escape(err).c_str());
            }
            reply_http(ok ? 200 : 400, jb);
            continue;
        }

        if (req.rfind("POST /v1/lora/train", 0) == 0 && hdr_end != std::string::npos) {
            std::string body = body_str;
            std::string prompt_txt = extract_json_string_field(body, "prompt");
            std::string target_txt = extract_json_string_field(body, "target");
            std::string sys_txt    = extract_json_string_field(body, "system");
            if (prompt_txt.empty() || target_txt.empty()) {
                reply_http(400, "{\"ok\":false,\"error\":\"prompt and target are required\"}");
                continue;
            }
            DenseVulkanEngine::LisaLoraConfig lcfg;
            lcfg.steps            = std::clamp(ModelConfig::get_int(body, "steps", 20), 1, 100);
            lcfg.lr               = (float)ModelConfig::get_double(body, "lr", 4.0e-4);
            lcfg.alpha            = (float)ModelConfig::get_double(body, "alpha", 32.0);
            lcfg.weight_decay     = (float)ModelConfig::get_double(body, "weight_decay", 0.01);
            lcfg.lisa_gamma       = std::clamp(ModelConfig::get_int(body, "lisa_gamma", 12), 2, std::min(16, std::max(2, eng.model.cfg.num_hidden_layers)));
            lcfg.max_seq_len      = std::clamp(ModelConfig::get_int(body, "max_seq_len", 4096), 64, 8192);
            lcfg.surprisal_beta   = (float)ModelConfig::get_double(body, "surprisal_beta", 0.50);
            lcfg.target_loss      = (float)ModelConfig::get_double(body, "target_loss", 0.03);
            lcfg.window_chunks    = std::clamp(ModelConfig::get_int(body, "window_chunks", 4), 1, 64);
            lcfg.continue_adapter = ModelConfig::get_bool(body, "continue_adapter", true);

            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);

            cached_msgs.clear();
            cached_tok_ids.clear();
            std::vector<std::pair<std::string, std::string>> pmsgs;
            if (!sys_txt.empty()) pmsgs.push_back({"system", sys_txt});
            pmsgs.push_back({"user", prompt_txt});
            bool think = ModelConfig::get_bool(body, "think", false);
            std::vector<int> p_ids = build_prompt_ids(pmsgs, think);
            std::vector<int> t_ids = tok.encode(target_txt);
            if (!eng.model.cfg.eos_token_ids.empty()) {
                t_ids.push_back(eng.model.cfg.eos_token_ids[0]);
            }

            auto lres = eng.lora_train_pair(p_ids, t_ids, lcfg);
            cached_msgs.clear();
            cached_tok_ids.clear();

            char jb[864];
            if (lres.ok) {
                std::snprintf(jb, sizeof(jb),
                    "{\"ok\":true,\"backend\":\"pure-vulkan-lisa-inplace-ttt-v3\",\"steps_run\":%d,\"updates_run\":%d,"
                    "\"total_tokens\":%d,\"target_tokens\":%d,\"rank\":%d,\"layers\":%d,\"lisa_gamma\":%d,"
                    "\"params_millions\":%.2f,\"vram_mb\":%.2f,\"loss_before\":%.4f,\"loss_after\":%.4f,"
                    "\"train_ms\":%.1f,\"early_shift\":%.5f,\"mid_shift\":%.5f,\"late_shift\":%.5f,\"steps_total\":%d}",
                    lres.steps_run, lres.updates_run, lres.total_tokens, lres.target_tokens, lres.rank, lres.layers_total,
                    lres.lisa_gamma, lres.params_millions, lres.vram_mb, lres.loss_before, lres.loss_after,
                    lres.train_ms, lres.early_shift, lres.mid_shift, lres.late_shift, eng.lora_steps_total);
                reply_http(200, jb);
            } else {
                std::snprintf(jb, sizeof(jb), "{\"ok\":false,\"error\":\"%s\"}", json_escape(lres.error).c_str());
                reply_http(500, jb);
            }
            continue;
        }

        // ---- Orochi X-Ray: Pure-Vulkan Neuron Hot-Path Profiler & Live CAST Steerer ----
        if (req.rfind("GET /v1/xray/status", 0) == 0) {
            std::lock_guard<std::mutex> lk(gpu_mu);
            reply_http(200, eng.xray_status_json());
            continue;
        }

        if (req.rfind("POST /v1/xray/profile", 0) == 0 && hdr_end != std::string::npos) {
            std::string pname = extract_json_string_field(body_str, "name");
            std::string ptext = extract_json_string_field(body_str, "text");
            if (pname.empty() || ptext.empty()) {
                reply_http(400, "{\"ok\":false,\"error\":\"name and text are required\"}");
                continue;
            }
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            cached_msgs.clear();
            cached_tok_ids.clear();
            std::vector<int> ids = tok.encode(ptext);
            std::string resp = eng.xray_profile_tokens(pname, ids);
            cached_msgs.clear();
            cached_tok_ids.clear();
            reply_http(resp.find("\"ok\":true") != std::string::npos ? 200 : 400, resp);
            continue;
        }

        if (req.rfind("POST /v1/xray/contrast", 0) == 0 && hdr_end != std::string::npos) {
            std::string pos_name = extract_json_string_field(body_str, "pos");
            std::string neg_name = extract_json_string_field(body_str, "neg");
            if (pos_name.empty() || neg_name.empty()) {
                reply_http(400, "{\"ok\":false,\"error\":\"pos and neg are required\"}");
                continue;
            }
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            cached_msgs.clear();
            cached_tok_ids.clear();
            std::string resp = eng.xray_contrast_profiles(pos_name, neg_name);
            reply_http(resp.find("\"ok\":true") != std::string::npos ? 200 : 400, resp);
            continue;
        }

        if (req.rfind("POST /v1/xray/pin", 0) == 0 && hdr_end != std::string::npos) {
            std::string pname = extract_json_string_field(body_str, "profile");
            float keep_pct    = (float)ModelConfig::get_double(body_str, "keep_pct", 100.0);
            bool invert       = ModelConfig::get_bool(body_str, "invert", false);
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            cached_msgs.clear();
            cached_tok_ids.clear();
            std::string resp = eng.xray_pin_hot_path(pname, keep_pct, invert);
            reply_http(resp.find("\"ok\":true") != std::string::npos ? 200 : 400, resp);
            continue;
        }

        if (req.rfind("POST /v1/xray/steer", 0) == 0 && hdr_end != std::string::npos) {
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);
            bool enabled      = ModelConfig::get_bool(body_str, "enabled", false);
            int layer_lo      = ModelConfig::get_int(body_str, "layer_lo", eng.xray_steer_lo);
            int layer_hi      = ModelConfig::get_int(body_str, "layer_hi", eng.xray_steer_hi);
            float alpha       = (float)ModelConfig::get_double(body_str, "alpha", (double)eng.xray_steer_alpha);
            float cond_thresh = (float)ModelConfig::get_double(body_str, "cond_thresh", -2.0);
            cached_msgs.clear();
            cached_tok_ids.clear();
            std::string resp = eng.xray_set_steering(enabled, layer_lo, layer_hi, alpha, cond_thresh);
            reply_http(resp.find("\"ok\":true") != std::string::npos ? 200 : 400, resp);
            continue;
        }

        // ---- OpenAI POST /v1/chat/completions ----
        if ((req.rfind("POST /v1/chat/completions", 0) == 0 || req.rfind("POST /chat/completions", 0) == 0) && hdr_end != std::string::npos) {
            if (use_batch_sched) {
                std::string mname_copy = active_name;
                std::thread([&, cli, body = std::move(body_str), mname_copy]() {
                    auto msgs = parse_messages(body);
                    auto tools = parse_openai_tools(body);
                    if (msgs.empty()) {
                        std::string prompt;
                        size_t cp = body.rfind("\"content\"");
                        if (cp != std::string::npos) {
                            size_t q = body.find('"', body.find(':', cp) + 1);
                            if (q != std::string::npos) BpeTokenizer::parse_json_str(body, q, prompt);
                        }
                        msgs.push_back({"user", prompt});
                    }
                    int max_tok = eng.max_ctx_per_slot();
                    {
                        int req_mt = 0;
                        if (top_level_json_try_int(body, "max_completion_tokens", req_mt) ||
                            top_level_json_try_int(body, "max_tokens", req_mt)) {
                            max_tok = std::max(1, std::min(eng.max_ctx_per_slot(), req_mt));
                        }
                    }
                    SlotSamplingParams sp{};
                    sp.temp            = std::max(0.0f, (float)top_level_json_double(body, "temperature", 0.2));
                    sp.top_p           = std::clamp((float)top_level_json_double(body, "top_p", (double)eng.samp_top_p), 0.05f, 1.0f);
                    sp.top_k           = std::max(1, top_level_json_int(body, "top_k", eng.samp_top_k));
                    sp.repeat_penalty  = std::max(1.0f, (float)top_level_json_double(body, "repeat_penalty", (double)eng.samp_rep_pen));
                    bool stream        = top_level_json_bool(body, "stream", false);
                    bool think         = parse_request_think_flag(body);
                    sp.enable_thinking = think;

                    std::string formatted = format_chat_msgs(tok, eng.model.cfg, msgs, think, tools);
                    const bool is_harmony = is_harmony_tokenizer(tok);
                    const bool start_in_reasoning = opens_reasoning_prefix(tok, eng.model.cfg, think);
                    std::vector<int> ids = tok.encode(formatted);
                    if (ids.empty()) ids.push_back(1);

                    long long ts = (long long)std::time(nullptr);
                    std::string cid = "chatcmpl-orochi-" + std::to_string(ts);
                    std::string model_esc = json_escape(mname_copy);

                    auto chan = submit_batch_req(std::move(ids), max_tok, sp);

                    if (stream) {
                        std::string sh = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                         "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                        if (!send_all(cli, sh.data(), sh.size())) {
                            chan->cancel->store(true, std::memory_order_release);
                            oro_close_sock(cli);
                            return;
                        }
                        std::string role_ev = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                            + std::to_string(ts) + ",\"model\":\"" + model_esc
                                            + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                        if (!send_all(cli, role_ev.data(), role_ev.size())) {
                            chan->cancel->store(true, std::memory_order_release);
                            oro_close_sock(cli);
                            return;
                        }

                        StreamChannelSplitter splitter(start_in_reasoning, is_harmony);
                        bool conn_broken = false;
                        auto emit_delta = [&](const char* field_name, const std::string& chunk_txt) {
                            if (chunk_txt.empty() || conn_broken) return;
                            std::string ev = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                           + std::to_string(ts) + ",\"model\":\"" + model_esc
                                           + "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field_name) + "\":\""
                                           + json_escape(chunk_txt) + "\"},\"finish_reason\":null}]}\n\n";
                            if (!send_all(cli, ev.data(), ev.size())) {
                                conn_broken = true;
                                chan->cancel->store(true, std::memory_order_release);
                            }
                        };

                        auto last_io = std::chrono::steady_clock::now();
                        while (!conn_broken) {
                            std::deque<std::string> local_pieces;
                            bool send_hb = false;
                            bool is_done = false;
                            {
                                std::unique_lock<std::mutex> lk(chan->mu);
                                chan->cv.wait_for(lk, std::chrono::milliseconds(100), [&]() {
                                    return !chan->pieces.empty() || chan->heartbeat_pending || chan->done;
                                });
                                local_pieces.swap(chan->pieces);
                                send_hb = chan->heartbeat_pending;
                                chan->heartbeat_pending = false;
                                is_done = chan->done;
                            }
                            if (oro_client_disconnected(cli)) {
                                conn_broken = true;
                                chan->cancel->store(true, std::memory_order_release);
                                break;
                            }
                            for (const auto& piece : local_pieces) {
                                std::string out_r, out_c;
                                splitter.push(piece, out_r, out_c);
                                if (!out_r.empty()) emit_delta("reasoning_content", out_r);
                                if (!out_c.empty()) emit_delta("content", out_c);
                                if (conn_broken) break;
                                last_io = std::chrono::steady_clock::now();
                            }
                            if (conn_broken || is_done) break;
                            auto now = std::chrono::steady_clock::now();
                            if (send_hb || std::chrono::duration<double, std::milli>(now - last_io).count() >= 1500.0) {
                                static const char kHb[] = ": keep-alive\n\n";
                                if (!send_all(cli, kHb, sizeof(kHb) - 1)) {
                                    conn_broken = true;
                                    chan->cancel->store(true, std::memory_order_release);
                                    break;
                                }
                                last_io = now;
                            }
                        }

                        SlotMetrics m{};
                        { std::lock_guard<std::mutex> lk(chan->mu); m = chan->metrics; }
                        if (!conn_broken) {
                            std::string out_r, out_c;
                            splitter.flush(out_r, out_c);
                            if (!out_r.empty()) emit_delta("reasoning_content", out_r);
                            if (!out_c.empty()) emit_delta("content", out_c);
                        }
                        if (!conn_broken) {
                            const char* fr = m.hit_eos ? "stop" : "length";
                            char tail[384];
                            std::snprintf(tail, sizeof(tail),
                                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                                "\"orochi_slot_id\":%d,\"orochi_ttft_ms\":%.1f,\"orochi_tps\":%.2f,\"orochi_vram_gib\":%.3f}\n\ndata: [DONE]\n\n",
                                fr, m.prompt_toks, m.gen_toks, m.prompt_toks + m.gen_toks,
                                m.slot_id, m.ttft_ms, m.dec_tps, eng.vram_used_gib);
                            std::string fin = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                            + std::to_string(ts) + ",\"model\":\"" + model_esc + tail;
                            send_all(cli, fin.data(), fin.size());
                        }
                        printf("[OROCHI VK /v1 slot=%d] stream=true pf=%d (%.1f t/s) ttft=%.0fms | gen=%d tok @ %.2f tok/s%s\n",
                               m.slot_id, m.prompt_toks, m.pf_tps, m.ttft_ms, m.gen_toks, m.dec_tps,
                               conn_broken ? " [CANCELLED]" : "");
                        fflush(stdout);
                        oro_close_sock(cli);
                        return;
                    }

                    // Non-streaming OpenAI POST /v1/chat/completions
                    while (true) {
                        bool is_done = false;
                        {
                            std::unique_lock<std::mutex> lk(chan->mu);
                            chan->cv.wait_for(lk, std::chrono::milliseconds(150), [&]() { return chan->done; });
                            is_done = chan->done;
                        }
                        if (is_done) break;
                        if (oro_client_disconnected(cli)) {
                            chan->cancel->store(true, std::memory_order_release);
                            oro_close_sock(cli);
                            return;
                        }
                    }
                    SlotMetrics m{};
                    { std::lock_guard<std::mutex> lk(chan->mu); m = chan->metrics; }
                    std::string reasoning_out, content_out;
                    split_reasoning_and_content(m.full_text, start_in_reasoning, is_harmony, reasoning_out, content_out);
                    std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(content_out) + "\"";
                    if (!reasoning_out.empty()) {
                        msg_json += ",\"reasoning_content\":\"" + json_escape(reasoning_out) + "\"";
                    }
                    msg_json += "}";
                    const char* fr = m.hit_eos ? "stop" : "length";
                    char meta[384];
                    std::snprintf(meta, sizeof(meta),
                        ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                        "\"timings\":{\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f,\"ttft_ms\":%.1f,\"slot_id\":%d},"
                        "\"orochi_tps\":%.2f,\"orochi_vram_gib\":%.3f}",
                        m.prompt_toks, m.gen_toks, m.prompt_toks + m.gen_toks,
                        m.pf_tps, m.dec_tps, m.ttft_ms, m.slot_id,
                        m.dec_tps, eng.vram_used_gib);
                    std::string resp = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":"
                                     + std::to_string(ts) + ",\"model\":\"" + model_esc
                                     + "\",\"choices\":[{\"index\":0,\"message\":" + msg_json
                                     + ",\"finish_reason\":\"" + fr + "\"}]" + meta;
                    std::ostringstream os;
                    os << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store\r\n"
                       << "Access-Control-Allow-Origin: *\r\nContent-Length: " << resp.size()
                       << "\r\nConnection: close\r\n\r\n" << resp;
                    std::string wire = os.str();
                    send_all(cli, wire.data(), wire.size());
                    printf("[OROCHI VK /v1 slot=%d] stream=false pf=%d (%.1f t/s) ttft=%.0fms | gen=%d tok @ %.2f tok/s\n",
                           m.slot_id, m.prompt_toks, m.pf_tps, m.ttft_ms, m.gen_toks, m.dec_tps);
                    fflush(stdout);
                    oro_close_sock(cli);
                }).detach();
                continue;
            }

            std::string body = body_str;
            auto msgs = parse_messages(body);
            auto tools = parse_openai_tools(body);
            if (msgs.empty()) {
                std::string prompt;
                size_t cp = body.rfind("\"content\"");
                if (cp != std::string::npos) {
                    size_t q = body.find('"', body.find(':', cp) + 1);
                    if (q != std::string::npos) BpeTokenizer::parse_json_str(body, q, prompt);
                }
                msgs.push_back({"user", prompt});
            }
            int max_tok = eng.max_ctx;
            {
                int req_mt = 0;
                if (top_level_json_try_int(body, "max_completion_tokens", req_mt) ||
                    top_level_json_try_int(body, "max_tokens", req_mt)) {
                    max_tok = std::max(1, std::min(eng.max_ctx, req_mt));
                }
            }
            double temp = top_level_json_double(body, "temperature", 0.2);
            bool stream = top_level_json_bool(body, "stream", false);
            bool think  = parse_request_think_flag(body);

            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);

            eng.samp_temp = (float)temp;
            std::vector<int> ids = build_prompt_ids(msgs, think, tools);
            if ((int)ids.size() >= eng.max_ctx - 64) {
                ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (eng.max_ctx - 256)));
            }
            size_t pf_start = prepare_kv_prefix_locked(ids);
            if (pf_start > 0) printf("[OROCHI PREFIX CACHE HIT] Reused %zu/%zu cached KV+DeltaNet tokens (0s re-prefill!)\n", pf_start, ids.size());
            fflush(stdout);

            const bool is_harmony = is_harmony_tokenizer(tok);
            const bool start_in_reasoning = opens_reasoning_prefix(tok, eng.model.cfg, think);

            if (stream) {
                std::string sh = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                 "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                if (!send_all(cli, sh.data(), sh.size())) { oro_close_sock(cli); continue; }
                bool cancelled = false;
                auto t_pf0 = std::chrono::steady_clock::now();
                prefill_tokens_locked(cli, ids, pf_start, cancelled);
                if (cancelled) { oro_close_sock(cli); continue; }
                int nxt = 0;
                if (!eng.jit_active() && eng.dual_brain_active && eng.spec_k > 0) {
                    int last_id = ids.back();
                    eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
                } else {
                    nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
                }
                auto t0 = std::chrono::steady_clock::now();
                double pf_ms = std::chrono::duration<double, std::milli>(t0 - t_pf0).count();
                int n_gen = 0;
                std::string final_gen;
                std::string model_esc = json_escape(active_name);
                StreamChannelSplitter splitter(start_in_reasoning, is_harmony);
                auto emit_delta = [&](const char* field_name, const std::string& chunk_txt) -> bool {
                    if (chunk_txt.empty()) return true;
                    double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    char tail[256];
                    std::snprintf(tail, sizeof(tail),
                                  "\"},\"finish_reason\":null}],\"orochi_tps\":%.2f,\"orochi_tok\":%d,\"orochi_vram_gib\":%.3f,\"orochi_cached_tokens\":%zu,\"orochi_prompt_tokens\":%zu,\"orochi_prefill_ms\":%.1f}\n\n",
                                  (double)n_gen / dt, n_gen, eng.vram_used_gib, pf_start, ids.size(), pf_ms);
                    std::string ev = "data: {\"id\":\"chatcmpl-orochi\",\"object\":\"chat.completion.chunk\",\"model\":\""
                                   + model_esc + "\",\"choices\":[{\"index\":0,\"delta\":{\""
                                   + field_name + "\":\"" + json_escape(chunk_txt) + tail;
                    return send_all(cli, ev.data(), ev.size());
                };
                bool alive = run_decode_loop_locked(nxt, (int)ids.size(), max_tok, [&](int tid) -> bool {
                    std::string piece = tok.decode_token(tid);
                    final_gen += piece;
                    n_gen++;
                    std::string out_r, out_c;
                    splitter.push(piece, out_r, out_c);
                    if (!out_r.empty() && !emit_delta("reasoning_content", out_r)) return false;
                    if (!out_c.empty() && !emit_delta("content", out_c)) return false;
                    return true;
                }, nullptr, start_in_reasoning);
                if (alive) {
                    std::string out_r, out_c;
                    splitter.flush(out_r, out_c);
                    if (!out_r.empty()) alive = emit_delta("reasoning_content", out_r);
                    if (alive && !out_c.empty()) alive = emit_delta("content", out_c);
                }
                if (alive) {
                    double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    char fin_tail[384];
                    std::snprintf(fin_tail, sizeof(fin_tail),
                                  "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d},\"orochi_cached_tokens\":%zu,\"orochi_prefill_ms\":%.1f,\"orochi_tps\":%.2f,\"orochi_vram_gib\":%.3f}\n\ndata: [DONE]\n\n",
                                  ids.size(), n_gen, pf_start, pf_ms, (double)n_gen / dt, eng.vram_used_gib);
                    std::string fin = "data: {\"id\":\"chatcmpl-orochi\",\"object\":\"chat.completion.chunk\",\"model\":\"" + model_esc + fin_tail;
                    send_all(cli, fin.data(), fin.size());
                }
                oro_close_sock(cli);
                if (alive && !final_gen.empty()) {
                    cached_msgs = msgs;
                    cached_msgs.push_back({"assistant", final_gen});
                    cached_tok_ids = eng.kv_tok_ids;
                    cached_tools_sig = tools_cache_signature(tools);
                } else {
                    cached_msgs.clear();
                    cached_tok_ids.clear();
                    cached_tools_sig.clear();
                }
                eng.promote_hot_experts(2);
                continue;
            }

            bool cancelled = false;
            auto t_pf0 = std::chrono::steady_clock::now();
            prefill_tokens_locked(cli, ids, pf_start, cancelled);
            if (cancelled) { oro_close_sock(cli); continue; }
            int nxt = 0;
            if (!eng.jit_active() && eng.dual_brain_active && eng.spec_k > 0) {
                int last_id = ids.back();
                eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
            } else {
                nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
            }
            std::vector<int> gen;
            auto t0 = std::chrono::steady_clock::now();
            run_decode_loop_locked(nxt, (int)ids.size(), max_tok, [&](int tid) -> bool {
                gen.push_back(tid);
                return true;
            }, nullptr, start_in_reasoning);
            double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            double pf_ms = std::chrono::duration<double, std::milli>(t0 - t_pf0).count();
            std::string text = tok.decode(gen);
            // Split reasoning channel into OpenAI-compatible reasoning_content + clean content
            // using the exact same StreamChannelSplitter used by SSE streaming.
            std::string reasoning_out;
            std::string content_out;
            split_reasoning_and_content(text, start_in_reasoning, is_harmony, reasoning_out, content_out);
            char meta[384];
            std::snprintf(meta, sizeof(meta), ",\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu},\"orochi_cached_tokens\":%zu,\"orochi_prefill_ms\":%.1f,\"orochi_tps\":%.2f,\"orochi_vram_gib\":%.3f}",
                          ids.size(), gen.size(), pf_start, pf_ms, (double)gen.size() / dt, eng.vram_used_gib);
            std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(content_out) + "\"";
            if (!reasoning_out.empty()) {
                msg_json += ",\"reasoning_content\":\"" + json_escape(reasoning_out) + "\"";
            }
            msg_json += "}";
            std::string resp = "{\"id\":\"chatcmpl-orochi\",\"object\":\"chat.completion\",\"model\":\"" + json_escape(active_name) +
                               "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                               ",\"finish_reason\":\"stop\"}]" + meta;
            reply_http(200, resp);
            if (!text.empty()) {
                cached_msgs = msgs;
                cached_msgs.push_back({"assistant", text});
                cached_tok_ids = eng.kv_tok_ids;
                cached_tools_sig = tools_cache_signature(tools);
            } else {
                cached_msgs.clear();
                cached_tok_ids.clear();
                cached_tools_sig.clear();
            }
            eng.promote_hot_experts(2);
            continue;
        }

        // ---- Anthropic Messages API: POST /v1/messages/count_tokens ----
        if ((http_req_matches_route(req, "POST", "/v1/messages/count_tokens") ||
             http_req_matches_route(req, "POST", "/messages/count_tokens")) && hdr_end != std::string::npos) {
            AnthropicRequest areq;
            std::string perr;
            if (!parse_anthropic_request(body_str, areq, perr, true)) {
                reply_http(400, anthropic_error_json("invalid_request_error", perr));
                continue;
            }
            if (use_batch_sched) {
                const bool is_harmony = is_harmony_tokenizer(tok);
                auto msgs = build_anthropic_chat_messages(areq, is_harmony);
                std::string formatted = format_chat_msgs(tok, eng.model.cfg, msgs, areq.thinking_enabled);
                int in_toks = (int)tok.encode(formatted).size();
                reply_http(200, build_anthropic_count_tokens_json(in_toks));
            } else {
                std::lock_guard<std::mutex> lk(gpu_mu);
                const bool is_harmony = is_harmony_tokenizer(tok);
                auto msgs = build_anthropic_chat_messages(areq, is_harmony);
                std::string formatted = format_chat_msgs(tok, eng.model.cfg, msgs, areq.thinking_enabled);
                int in_toks = (int)tok.encode(formatted).size();
                reply_http(200, build_anthropic_count_tokens_json(in_toks));
            }
            continue;
        }

        // ---- Anthropic Messages API: POST /v1/messages (Claude Code / Anthropic SDK drop-in!) ----
        if ((http_req_matches_route(req, "POST", "/v1/messages") ||
             http_req_matches_route(req, "POST", "/messages")) && hdr_end != std::string::npos) {
            AnthropicRequest areq;
            std::string perr;
            if (!parse_anthropic_request(body_str, areq, perr, true)) {
                reply_http(400, anthropic_error_json("invalid_request_error", perr));
                continue;
            }
            const std::string mid = make_anthropic_message_id();
            const std::string resp_model = areq.model.empty() ? active_name : areq.model;
            const bool has_tools = (!areq.tools.empty() && areq.tool_choice_type != "none");

            if (use_batch_sched) {
                std::thread([&, cli, areq = std::move(areq), mid, resp_model, has_tools]() {
                    const bool is_harmony = is_harmony_tokenizer(tok);
                    auto msgs = build_anthropic_chat_messages(areq, is_harmony);
                    std::string formatted = format_chat_msgs(tok, eng.model.cfg, msgs, areq.thinking_enabled);
                    const bool start_in_reasoning = opens_reasoning_prefix(tok, eng.model.cfg, areq.thinking_enabled);
                    std::vector<int> ids = tok.encode(formatted);
                    if (ids.empty()) ids.push_back(1);
                    const int prompt_toks = (int)ids.size();
                    const int max_tok = std::max(1, std::min(eng.max_ctx_per_slot(), areq.max_tokens));

                    SlotSamplingParams sp{};
                    sp.temp            = areq.has_temperature ? (float)areq.temperature : 0.2f;
                    sp.top_p           = areq.has_top_p ? std::clamp((float)areq.top_p, 0.05f, 1.0f) : eng.samp_top_p;
                    sp.top_k           = eng.samp_top_k;
                    sp.repeat_penalty  = eng.samp_rep_pen;
                    sp.enable_thinking = areq.thinking_enabled;
                    if (areq.thinking_budget_tokens > 0) sp.think_budget = areq.thinking_budget_tokens;

                    auto chan = submit_batch_req(std::move(ids), max_tok, sp);

                    if (areq.stream) {
                        std::string sh =
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                            "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                        if (!send_all(cli, sh.data(), sh.size())) {
                            chan->cancel->store(true, std::memory_order_release);
                            oro_close_sock(cli);
                            return;
                        }

                        bool conn_broken = false;
                        AnthropicStreamEmitter emitter(
                            mid, resp_model, prompt_toks,
                            start_in_reasoning, is_harmony, has_tools,
                            areq.stop_sequences,
                            [&](const std::string& frame) -> bool {
                                if (!send_all(cli, frame.data(), frame.size())) {
                                    conn_broken = true;
                                    chan->cancel->store(true, std::memory_order_release);
                                    return false;
                                }
                                return true;
                            });
                        if (!emitter.start()) {
                            chan->cancel->store(true, std::memory_order_release);
                            oro_close_sock(cli);
                            return;
                        }

                        auto last_io = std::chrono::steady_clock::now();
                        while (!conn_broken) {
                            std::deque<std::string> local_pieces;
                            bool send_hb = false;
                            bool is_done = false;
                            {
                                std::unique_lock<std::mutex> lk(chan->mu);
                                chan->cv.wait_for(lk, std::chrono::milliseconds(100), [&]() {
                                    return !chan->pieces.empty() || chan->heartbeat_pending || chan->done;
                                });
                                local_pieces.swap(chan->pieces);
                                send_hb = chan->heartbeat_pending;
                                chan->heartbeat_pending = false;
                                is_done = chan->done;
                            }
                            if (oro_client_disconnected(cli)) {
                                conn_broken = true;
                                chan->cancel->store(true, std::memory_order_release);
                                break;
                            }
                            for (const auto& piece : local_pieces) {
                                if (!emitter.push(piece)) {
                                    if (emitter.stopped_by_sequence()) {
                                        chan->cancel->store(true, std::memory_order_release);
                                    } else {
                                        conn_broken = true;
                                        chan->cancel->store(true, std::memory_order_release);
                                    }
                                    break;
                                }
                                last_io = std::chrono::steady_clock::now();
                            }
                            if (conn_broken || emitter.stopped_by_sequence() || is_done) break;
                            auto now = std::chrono::steady_clock::now();
                            if (send_hb || std::chrono::duration<double, std::milli>(now - last_io).count() >= 1500.0) {
                                if (!emitter.emit_ping()) {
                                    conn_broken = true;
                                    chan->cancel->store(true, std::memory_order_release);
                                    break;
                                }
                                last_io = now;
                            }
                        }

                        SlotMetrics m{};
                        { std::lock_guard<std::mutex> lk(chan->mu); m = chan->metrics; }
                        if (!conn_broken && !emitter.io_failed()) {
                            emitter.finish(m.hit_eos, m.gen_toks);
                        }
                        printf("[OROCHI VK /v1/messages slot=%d] stream=true pf=%d (%.1f t/s) ttft=%.0fms | gen=%d tok @ %.2f tok/s%s\n",
                               m.slot_id, m.prompt_toks, m.pf_tps, m.ttft_ms, m.gen_toks, m.dec_tps,
                               conn_broken ? " [CANCELLED]" : "");
                        fflush(stdout);
                        oro_close_sock(cli);
                        return;
                    }

                    // Non-streaming multi-slot POST /v1/messages
                    AnthropicStopMatcher stop_guard(areq.stop_sequences);
                    std::string acc_text;
                    int gen_toks = 0;
                    while (true) {
                        std::deque<std::string> local_pieces;
                        bool is_done = false;
                        {
                            std::unique_lock<std::mutex> lk(chan->mu);
                            chan->cv.wait_for(lk, std::chrono::milliseconds(150), [&]() {
                                return !chan->pieces.empty() || chan->done;
                            });
                            local_pieces.swap(chan->pieces);
                            is_done = chan->done;
                        }
                        bool hit_stop_seq = false;
                        for (const auto& piece : local_pieces) {
                            acc_text += piece;
                            gen_toks++;
                            if (!areq.stop_sequences.empty()) {
                                std::string safe_unused;
                                if (!stop_guard.push(piece, safe_unused)) {
                                    hit_stop_seq = true;
                                    chan->cancel->store(true, std::memory_order_release);
                                    break;
                                }
                            }
                        }
                        if (hit_stop_seq || is_done) break;
                        if (oro_client_disconnected(cli)) {
                            chan->cancel->store(true, std::memory_order_release);
                            oro_close_sock(cli);
                            return;
                        }
                    }
                    SlotMetrics m{};
                    { std::lock_guard<std::mutex> lk(chan->mu); m = chan->metrics; }
                    const std::string& final_raw = acc_text.empty() ? m.full_text : acc_text;
                    const int final_gen_toks = (m.gen_toks > 0) ? m.gen_toks : gen_toks;
                    std::string resp = build_anthropic_message_json(
                        mid, resp_model, final_raw,
                        start_in_reasoning, is_harmony, has_tools,
                        areq.stop_sequences, m.hit_eos,
                        m.prompt_toks > 0 ? m.prompt_toks : prompt_toks, final_gen_toks);
                    std::ostringstream os;
                    os << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store\r\n"
                       << "Access-Control-Allow-Origin: *\r\nContent-Length: " << resp.size()
                       << "\r\nConnection: close\r\n\r\n" << resp;
                    std::string wire = os.str();
                    send_all(cli, wire.data(), wire.size());
                    printf("[OROCHI VK /v1/messages slot=%d] stream=false pf=%d (%.1f t/s) ttft=%.0fms | gen=%d tok @ %.2f tok/s\n",
                           m.slot_id, m.prompt_toks, m.pf_tps, m.ttft_ms, final_gen_toks, m.dec_tps);
                    fflush(stdout);
                    oro_close_sock(cli);
                }).detach();
                continue;
            }

            // Single-slot POST /v1/messages
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            std::lock_guard<std::mutex> lk(gpu_mu);

            const bool is_harmony = is_harmony_tokenizer(tok);
            auto msgs = build_anthropic_chat_messages(areq, is_harmony);
            const int max_tok = std::max(1, std::min(eng.max_ctx, areq.max_tokens));
            eng.samp_temp = areq.has_temperature ? (float)areq.temperature : 0.2f;
            const float prev_top_p = eng.samp_top_p;
            if (areq.has_top_p) eng.samp_top_p = std::clamp((float)areq.top_p, 0.05f, 1.0f);

            std::vector<int> ids = build_prompt_ids(msgs, areq.thinking_enabled);
            if (ids.empty()) ids.push_back(1);
            if ((int)ids.size() >= eng.max_ctx - 64) {
                ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (eng.max_ctx - 256)));
            }
            const int prompt_toks = (int)ids.size();
            size_t pf_start = prepare_kv_prefix_locked(ids);
            if (pf_start > 0) {
                printf("[OROCHI PREFIX CACHE HIT /v1/messages] Reused %zu/%zu cached KV tokens\n", pf_start, ids.size());
                fflush(stdout);
            }
            const bool start_in_reasoning = opens_reasoning_prefix(tok, eng.model.cfg, areq.thinking_enabled);

            if (areq.stream) {
                std::string sh =
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                    "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                if (!send_all(cli, sh.data(), sh.size())) {
                    eng.samp_top_p = prev_top_p;
                    oro_close_sock(cli);
                    continue;
                }
                AnthropicStreamEmitter emitter(
                    mid, resp_model, prompt_toks,
                    start_in_reasoning, is_harmony, has_tools,
                    areq.stop_sequences,
                    [&](const std::string& frame) -> bool {
                        return send_all(cli, frame.data(), frame.size());
                    });
                if (!emitter.start()) {
                    eng.samp_top_p = prev_top_p;
                    oro_close_sock(cli);
                    continue;
                }

                bool cancelled = false;
                auto last_ping = std::chrono::steady_clock::now();
                prefill_tokens_locked(cli, ids, pf_start, cancelled, [&]() -> bool {
                    auto now = std::chrono::steady_clock::now();
                    if (std::chrono::duration<double, std::milli>(now - last_ping).count() >= 1500.0) {
                        if (!emitter.emit_ping()) return false;
                        last_ping = now;
                    }
                    return true;
                });
                if (cancelled) {
                    eng.samp_top_p = prev_top_p;
                    oro_close_sock(cli);
                    continue;
                }

                int nxt = 0;
                if (!eng.jit_active() && eng.dual_brain_active && eng.spec_k > 0) {
                    int last_id = ids.back();
                    eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
                } else {
                    nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
                }
                int n_gen = 0;
                bool hit_eos = false;
                std::string final_gen;
                bool alive = run_decode_loop_locked(nxt, (int)ids.size(), max_tok, [&](int tid) -> bool {
                    std::string piece = tok.decode_token(tid);
                    final_gen += piece;
                    n_gen++;
                    return emitter.push(piece);
                }, nullptr, start_in_reasoning, &hit_eos);

                if (!emitter.io_failed()) {
                    emitter.finish(hit_eos, n_gen);
                }
                oro_close_sock(cli);
                eng.samp_top_p = prev_top_p;
                if ((alive || emitter.stopped_by_sequence()) && !emitter.io_failed() && !final_gen.empty()) {
                    cached_msgs = msgs;
                    cached_msgs.push_back({"assistant", final_gen});
                    cached_tok_ids = eng.kv_tok_ids;
                    cached_tools_sig.clear();
                } else {
                    cached_msgs.clear();
                    cached_tok_ids.clear();
                    cached_tools_sig.clear();
                }
                eng.promote_hot_experts(2);
                continue;
            }

            // Single-slot non-streaming POST /v1/messages
            bool cancelled = false;
            prefill_tokens_locked(cli, ids, pf_start, cancelled);
            if (cancelled) {
                eng.samp_top_p = prev_top_p;
                oro_close_sock(cli);
                continue;
            }
            int nxt = 0;
            if (!eng.jit_active() && eng.dual_brain_active && eng.spec_k > 0) {
                int last_id = ids.back();
                eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
            } else {
                nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
            }
            AnthropicStopMatcher stop_guard(areq.stop_sequences);
            std::string raw_text;
            int n_gen = 0;
            bool hit_eos = false;
            bool aborted = false;
            run_decode_loop_locked(nxt, (int)ids.size(), max_tok, [&](int tid) -> bool {
                if ((n_gen & 15) == 0 && oro_client_disconnected(cli)) { aborted = true; return false; }
                std::string piece = tok.decode_token(tid);
                raw_text += piece;
                n_gen++;
                if (!areq.stop_sequences.empty()) {
                    std::string safe_unused;
                    if (!stop_guard.push(piece, safe_unused)) return false;
                }
                return true;
            }, nullptr, start_in_reasoning, &hit_eos);

            eng.samp_top_p = prev_top_p;
            if (!aborted) {
                std::string resp = build_anthropic_message_json(
                    mid, resp_model, raw_text,
                    start_in_reasoning, is_harmony, has_tools,
                    areq.stop_sequences, hit_eos, prompt_toks, n_gen);
                reply_http(200, resp);
            } else {
                oro_close_sock(cli);
            }
            if (!aborted && !raw_text.empty()) {
                cached_msgs = msgs;
                cached_msgs.push_back({"assistant", raw_text});
                cached_tok_ids = eng.kv_tok_ids;
                cached_tools_sig.clear();
            } else {
                cached_msgs.clear();
                cached_tok_ids.clear();
                cached_tools_sig.clear();
            }
            eng.promote_hot_experts(2);
            continue;
        }

        reply_http(404, "{\"error\":\"not found\"}");
    }
}

} // namespace orochi
