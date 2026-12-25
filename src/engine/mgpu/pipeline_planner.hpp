#pragma once
// pipeline_planner.hpp — Multi-GPU Layer Sharding Planner for Pure-Vulkan Pipeline Parallelism
// Queries real per-GPU DEVICE_LOCAL VRAM (including VK_EXT_memory_budget), computes exact
// layer weights + FP16 KV cache + LM head VRAM footprint, and balances contiguous layer stages
// proportionally across GPUs with safe driver headroom (1.5 GiB/card).
#include "gguf_direct_streamer.hpp"
#include "vk_device_ctx.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace orochi::mgpu {

struct GpuStagePlan {
    GpuInfo gpu;
    int stage_idx = 0;
    int layer_start = 0; // inclusive
    int layer_end = 0;   // exclusive
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t lm_head_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t est_used_bytes = 0;
    uint64_t est_free_bytes = 0;
    int num_layers() const { return std::max(0, layer_end - layer_start); }
};

struct PipelinePlan {
    std::vector<GpuStagePlan> stages;
    int effective_ctx = 4096;
    uint64_t total_vram_bytes = 0;
    uint64_t total_weight_bytes = 0;
    uint64_t total_kv_bytes = 0;
    uint64_t total_lm_head_bytes = 0;
};

// Parse "--gpus all" or "--gpus 0,1,2,3" into selected GPU list
static inline bool select_gpus_from_spec(const std::vector<GpuInfo>& all_gpus,
                                         const std::string& spec,
                                         std::vector<GpuInfo>& out) {
    out.clear();
    if (all_gpus.empty()) return false;
    if (spec.empty() || spec == "all" || spec == "ALL" || spec == "*") {
        out = all_gpus;
        return true;
    }
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        int id = std::atoi(tok.c_str());
        if (id < 0 || id >= (int)all_gpus.size()) {
            std::fprintf(stderr, "[MGPU ERR] Invalid GPU index %d (found %zu Vulkan GPU(s))\n",
                         id, all_gpus.size());
            return false;
        }
        bool dup = false;
        for (const auto& g : out) if (g.ordinal == all_gpus[id].ordinal) { dup = true; break; }
        if (!dup) out.push_back(all_gpus[id]);
    }
    if (out.empty()) {
        std::fprintf(stderr, "[MGPU ERR] Empty --gpus selection: '%s'\n", spec.c_str());
        return false;
    }
    return true;
}

static inline uint64_t compute_layer_gpu_bytes(const GgufDirectStreamer& s, int l) {
    std::string bp = "blk." + std::to_string(l) + ".";
    uint64_t sum = 0;
    const char* mats[7] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };
    for (const char* m : mats) {
        size_t b = s.tensor_gpu_bytes(bp + m);
        sum += (b + 15ULL) & ~15ULL;
    }
    return sum;
}

static inline bool build_pipeline_plan(const std::vector<GpuInfo>& selected_gpus,
                                       const GgufDirectStreamer& streamer,
                                       int requested_ctx,
                                       uint64_t per_gpu_scratch_bytes,
                                       PipelinePlan& plan) {
    plan = PipelinePlan{};
    const auto& cfg = streamer.cfg;
    const int G = (int)selected_gpus.size();
    const int L = cfg.n_layers;
    if (G <= 0 || L <= 0) return false;

    int ctx = (requested_ctx > 0) ? requested_ctx : std::min(8192, std::max(4096, cfg.context_length));
    if (ctx > cfg.context_length && cfg.context_length > 0) {
        ctx = std::min(ctx, std::max(cfg.context_length, requested_ctx));
    }

    // Safe driver headroom per GPU (default 1.5 GiB, overridable via OROCHI_MGPU_HEADROOM_MB)
    uint64_t headroom = 1536ULL * 1024ULL * 1024ULL;
    if (const char* env_h = std::getenv("OROCHI_MGPU_HEADROOM_MB")) {
        int mb = std::atoi(env_h);
        if (mb >= 256 && mb <= 8192) headroom = (uint64_t)mb * 1024ULL * 1024ULL;
    }

    std::vector<uint64_t> layer_w(L, 0);
    uint64_t total_layer_w = 0;
    for (int l = 0; l < L; ++l) {
        layer_w[l] = compute_layer_gpu_bytes(streamer, l);
        total_layer_w += layer_w[l];
    }

    const std::string lm_name = cfg.tie_embeddings ? "token_embd.weight" : "output.weight";
    uint64_t lm_head_bytes = (streamer.tensor_gpu_bytes(lm_name) + 15ULL) & ~15ULL;

    // FP16 KV bytes per layer: n_kv_heads * head_dim * 2 (K+V) * 2 (FP16) * ctx
    auto kv_bytes_per_layer_for = [&](int c) -> uint64_t {
        return (uint64_t)cfg.n_kv_heads * (uint64_t)cfg.head_dim * 4ULL * (uint64_t)c;
    };

    // Check max single-buffer SSBO range for b_kv on any GPU (cap at 3.5 GiB per GPU)
    uint64_t max_kv_buf = 3584ULL * 1024ULL * 1024ULL;
    for (const auto& g : selected_gpus) {
        if (g.max_ssbo_range >= 256ULL * 1024ULL * 1024ULL) {
            max_kv_buf = std::min<uint64_t>(max_kv_buf, (uint64_t)g.max_ssbo_range & ~4095ULL);
        }
    }
    int approx_max_layers_per_gpu = (L + G - 1) / G + 2;
    uint64_t kv_1tok_gpu = (uint64_t)approx_max_layers_per_gpu * (uint64_t)cfg.n_kv_heads * (uint64_t)cfg.head_dim * 4ULL;
    if (kv_1tok_gpu > 0 && (uint64_t)ctx * kv_1tok_gpu > max_kv_buf) {
        int safe_ctx = (int)(max_kv_buf / kv_1tok_gpu);
        safe_ctx = std::max(512, (safe_ctx / 256) * 256);
        std::printf("[MGPU PLAN] Capping --ctx from %d to %d so per-GPU FP16 KV fits within %.2f GiB SSBO limit\n",
                    ctx, safe_ctx, (double)max_kv_buf / 1073741824.0);
        ctx = safe_ctx;
    }

    uint64_t kv_per_layer = kv_bytes_per_layer_for(ctx);
    uint64_t total_kv = kv_per_layer * (uint64_t)L;

    // Compute per-GPU usable budget for layers (weights + KV)
    std::vector<uint64_t> cap(G, 0);
    uint64_t total_cap = 0;
    uint64_t total_vram = 0;
    for (int g = 0; g < G; ++g) {
        uint64_t avail = selected_gpus[g].avail_vram_bytes;
        total_vram += selected_gpus[g].total_vram_bytes;
        uint64_t fixed = headroom + per_gpu_scratch_bytes + ((g == G - 1) ? lm_head_bytes : 0ULL);
        cap[g] = (avail > fixed) ? (avail - fixed) : 0ULL;
        total_cap += cap[g];
    }

    // Add 3% slab fragmentation safety margin when checking fit
    uint64_t total_needed = (uint64_t)((double)total_layer_w * 1.02) + total_kv;
    if (total_needed > total_cap) {
        // Try relaxing headroom to 1.0 GiB if close, otherwise fail with clear diagnostic
        uint64_t min_headroom = 1024ULL * 1024ULL * 1024ULL;
        uint64_t relaxed_cap = 0;
        for (int g = 0; g < G; ++g) {
            uint64_t avail = selected_gpus[g].avail_vram_bytes;
            uint64_t fixed = min_headroom + per_gpu_scratch_bytes + ((g == G - 1) ? lm_head_bytes : 0ULL);
            cap[g] = (avail > fixed) ? (avail - fixed) : 0ULL;
            relaxed_cap += cap[g];
        }
        if (total_needed > relaxed_cap) {
            std::fprintf(stderr,
                "[MGPU ERR] Model + FP16 KV (ctx=%d) requires %.2f GiB VRAM across %d GPU(s), "
                "but only %.2f GiB usable VRAM available (total %.2f GiB, LM head %.2f GiB)!\n"
                "           Try lowering --ctx or adding more GPUs via --gpus.\n",
                ctx,
                (double)(total_layer_w + total_kv + lm_head_bytes) / 1073741824.0,
                G,
                (double)(relaxed_cap + lm_head_bytes) / 1073741824.0,
                (double)total_vram / 1073741824.0,
                (double)lm_head_bytes / 1073741824.0);
            return false;
        }
        headroom = min_headroom;
        total_cap = relaxed_cap;
    }

    // Proportional contiguous layer partitioning by usable VRAM capacity
    // Uses cumulative cost targets so every GPU gets balanced load and stays within cap[g].
    std::vector<uint64_t> layer_cost(L, 0);
    uint64_t total_cost = 0;
    for (int l = 0; l < L; ++l) {
        layer_cost[l] = layer_w[l] + kv_per_layer;
        total_cost += layer_cost[l];
    }

    std::vector<int> starts(G, 0), ends(G, 0);
    double cap_sum_d = (total_cap > 0) ? (double)total_cap : 1.0;
    uint64_t cum_target = 0;
    uint64_t cum_assigned = 0;
    int cur_l = 0;

    for (int g = 0; g < G; ++g) {
        starts[g] = cur_l;
        if (g == G - 1) {
            ends[g] = L;
            break;
        }
        double frac = (double)cap[g] / cap_sum_d;
        cum_target += (uint64_t)(frac * (double)total_cost);
        uint64_t gpu_used = 0;
        while (cur_l < L) {
            uint64_t lc = layer_cost[cur_l];
            // Never exceed this GPU's cap or SSBO KV limit
            bool would_exceed_cap = (gpu_used + lc > cap[g]);
            bool would_exceed_kv  = ((uint64_t)(cur_l - starts[g] + 1) * kv_per_layer > max_kv_buf);
            if (would_exceed_cap || would_exceed_kv) break;
            // Stop once adding next layer crosses cumulative proportional target (pick closer boundary)
            if (cum_assigned + lc > cum_target && cur_l > starts[g]) {
                uint64_t over  = (cum_assigned + lc) - cum_target;
                uint64_t under = (cum_target > cum_assigned) ? (cum_target - cum_assigned) : 0ULL;
                if (over > under) break;
            }
            gpu_used += lc;
            cum_assigned += lc;
            cur_l++;
        }
        ends[g] = cur_l;
    }

    // Backward rebalance pass: if the last GPU (which holds LM head) got too many layers, push left!
    for (int g = G - 1; g > 0; --g) {
        auto stage_cost = [&](int idx) {
            uint64_t c = 0;
            for (int l = starts[idx]; l < ends[idx]; ++l) c += layer_cost[l];
            return c;
        };
        while (ends[g] > starts[g] &&
               (stage_cost(g) > cap[g] || (uint64_t)(ends[g] - starts[g]) * kv_per_layer > max_kv_buf)) {
            int move_l = starts[g];
            if (stage_cost(g - 1) + layer_cost[move_l] <= cap[g - 1] &&
                (uint64_t)(ends[g - 1] - starts[g - 1] + 1) * kv_per_layer <= max_kv_buf) {
                starts[g]++;
                ends[g - 1]++;
            } else {
                break;
            }
        }
    }

    // Build final PipelinePlan
    plan.effective_ctx = ctx;
    plan.total_vram_bytes = total_vram;
    plan.total_weight_bytes = total_layer_w;
    plan.total_kv_bytes = total_kv;
    plan.total_lm_head_bytes = lm_head_bytes;
    plan.stages.resize(G);

    for (int g = 0; g < G; ++g) {
        auto& st = plan.stages[g];
        st.gpu = selected_gpus[g];
        st.stage_idx = g;
        st.layer_start = starts[g];
        st.layer_end = ends[g];
        st.lm_head_bytes = (g == G - 1) ? lm_head_bytes : 0ULL;
        st.scratch_bytes = per_gpu_scratch_bytes;
        uint64_t wb = 0;
        for (int l = st.layer_start; l < st.layer_end; ++l) wb += layer_w[l];
        st.weight_bytes = wb;
        st.kv_bytes = (uint64_t)st.num_layers() * kv_per_layer;
        st.est_used_bytes = st.weight_bytes + st.kv_bytes + st.lm_head_bytes + st.scratch_bytes;
        st.est_free_bytes = (st.gpu.avail_vram_bytes > st.est_used_bytes)
                            ? (st.gpu.avail_vram_bytes - st.est_used_bytes) : 0ULL;
    }
    return true;
}

static inline void print_pipeline_plan(const PipelinePlan& plan, const MgpuModelConfig& cfg) {
    constexpr double GIB = 1024.0 * 1024.0 * 1024.0;
    std::printf("\n[MGPU PLAN] Model: %s (%s | %dL | H=%d | FF=%d | %d/%d heads | D=%d | V=%d | ctx=%d)\n",
                cfg.model_name.c_str(), cfg.arch.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size, plan.effective_ctx);
    std::printf("+-----+------------------------------+-----------+----------+----------+----------+----------+\n");
    std::printf("| GPU | Device                       | Layers    | Weights  | KV FP16  | LM Head  | Free Est |\n");
    std::printf("+-----+------------------------------+-----------+----------+----------+----------+----------+\n");
    for (const auto& st : plan.stages) {
        std::string nm = st.gpu.name;
        if (nm.size() > 28) nm = nm.substr(0, 28);
        char lbuf[32];
        if (st.num_layers() > 0) std::snprintf(lbuf, sizeof(lbuf), "%3d..%-3d", st.layer_start, st.layer_end - 1);
        else                     std::snprintf(lbuf, sizeof(lbuf), "  (head)");
        std::printf("| %3d | %-28s | %-9s | %6.2f G | %6.2f G | %6.2f G | %6.2f G |\n",
                    st.gpu.ordinal, nm.c_str(), lbuf,
                    (double)st.weight_bytes / GIB,
                    (double)st.kv_bytes / GIB,
                    (double)st.lm_head_bytes / GIB,
                    (double)st.est_free_bytes / GIB);
    }
    std::printf("+-----+------------------------------+-----------+----------+----------+----------+----------+\n");
    std::printf("| TOT | %zu GPU(s) (%.2f GiB VRAM)     | %3d layer | %6.2f G | %6.2f G | %6.2f G |          |\n",
                plan.stages.size(), (double)plan.total_vram_bytes / GIB, cfg.n_layers,
                (double)plan.total_weight_bytes / GIB,
                (double)plan.total_kv_bytes / GIB,
                (double)plan.total_lm_head_bytes / GIB);
    std::printf("+-----+------------------------------+-----------+----------+----------+----------+----------+\n\n");
    std::fflush(stdout);
}

} // namespace orochi::mgpu
