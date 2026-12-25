#pragma once
// tiered_common.hpp — Shared pure utilities for OROCHI tiered MoE engines (Qwen3.5-397B & DeepSeek-V4.1)
// Zero CUDA · Zero Python · Zero repeat-penalty/N-gram sampler hacks.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <malloc.h>
#include <unistd.h>
#endif

namespace orochi::tiered {

struct ExpertKey {
    int layer = 0;
    int eid = 0;
    bool operator==(const ExpertKey& o) const { return layer == o.layer && eid == o.eid; }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey& k) const {
        return ((size_t)(uint32_t)k.layer << 16) ^ (size_t)(uint32_t)k.eid;
    }
};

// Keep glibc arenas returning freed large slabs promptly so VmRSS strictly honors OROCHI_RAM_CAP_MB.
static inline void apply_ram_cap_mallopt() {
#if defined(__linux__)
    mallopt(M_MMAP_THRESHOLD, 256 * 1024);
    mallopt(M_TRIM_THRESHOLD, 256 * 1024);
#endif
}

static inline double current_rss_gib() {
#if defined(__linux__)
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (!f) return 0.0;
    long sz = 0, rss = 0;
    int ok = std::fscanf(f, "%ld %ld", &sz, &rss);
    std::fclose(f);
    if (ok == 2) return (double)rss * (double)::sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0 * 1024.0);
#endif
    return 0.0;
}

// Strip <think>...</think> blocks from prior assistant messages (drop_thinking = true).
static inline std::string strip_think_blocks(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        size_t op = s.find("<think>", i);
        if (op == std::string::npos) {
            out.append(s, i, s.size() - i);
            break;
        }
        out.append(s, i, op - i);
        size_t cl = s.find("</think>", op + 7);
        if (cl == std::string::npos) break; // unclosed trailing think block
        i = cl + 8;
        while (i < s.size() && (s[i] == '\n' || s[i] == '\r')) ++i;
    }
    // Also handle bare "... </think>\n" (when assistant prompt opened <think> externally)
    size_t bare = out.rfind("</think>");
    if (bare != std::string::npos) {
        size_t st = bare + 8;
        while (st < out.size() && (out[st] == '\n' || out[st] == '\r')) ++st;
        out = out.substr(st);
    }
    size_t lead = 0;
    while (lead < out.size() && (out[lead] == '\n' || out[lead] == '\r')) ++lead;
    if (lead > 0) out.erase(0, lead);
    return out;
}

// Pure Top-K + Top-P Nucleus Sampler (ZERO N-gram bans, ZERO repeat-penalty distortion).
static inline int sample_token_clean(const std::vector<float>& logits,
                                     float temp, int top_k, float top_p,
                                     int fallback_eos, std::mt19937_64& rng) {
    const int V = (int)logits.size();
    if (V <= 0) return fallback_eos;
    if (temp <= 0.01f) {
        return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    const int Keff = std::max(1, std::min(top_k, std::min(64, V)));
    std::pair<float, int> topk[64];
    int filled = 0;
    float min_v = -1e30f;
    int min_i = 0;
    for (int i = 0; i < V; ++i) {
        float v = logits[i];
        if (filled < Keff) {
            topk[filled++] = {v, i};
            if (filled == Keff) {
                min_v = topk[0].first; min_i = 0;
                for (int j = 1; j < Keff; ++j) if (topk[j].first < min_v) { min_v = topk[j].first; min_i = j; }
            }
        } else if (v > min_v) {
            topk[min_i] = {v, i};
            min_v = topk[0].first; min_i = 0;
            for (int j = 1; j < Keff; ++j) if (topk[j].first < min_v) { min_v = topk[j].first; min_i = j; }
        }
    }
    std::sort(topk, topk + filled, [](const auto& a, const auto& b) { return a.first > b.first; });
    const float inv_t = 1.0f / temp;
    const float mx = topk[0].first;
    float probs[64];
    double psum = 0.0;
    for (int i = 0; i < filled; ++i) {
        probs[i] = std::exp((topk[i].first - mx) * inv_t);
        psum += (double)probs[i];
    }
    if (psum <= 0.0) return topk[0].second;
    const double inv_s = 1.0 / psum;
    double cum = 0.0;
    int cut = filled;
    for (int i = 0; i < filled; ++i) {
        probs[i] = (float)((double)probs[i] * inv_s);
        cum += (double)probs[i];
        if (cum >= (double)top_p) { cut = i + 1; break; }
    }
    double cut_sum = 0.0;
    for (int i = 0; i < cut; ++i) cut_sum += (double)probs[i];
    std::uniform_real_distribution<double> dist(0.0, cut_sum);
    double r = dist(rng), acc = 0.0;
    for (int i = 0; i < cut; ++i) {
        acc += (double)probs[i];
        if (r <= acc) return topk[i].second;
    }
    return topk[0].second;
}

} // namespace orochi::tiered
