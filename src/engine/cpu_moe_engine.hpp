#pragma once
// cpu_moe_engine.hpp — Pure-CPU Zero-Vulkan Sparse-MoE Inference Engine (OROCHI-CPU)
//
// Architectures supported directly from standard GGUF v3 (single or multi-shard):
//   1. Qwen3.5 / Qwen3.6-35B-A3B (`qwen35moe`, `qwen3moe`):
//      - Hybrid Gated DeltaNet (causal conv1d K=4 + SiLU + recurrent state + gated RMSNorm)
//        & Full GQA Attention (QK-norm, partial NeoX RoPE, sigmoid Q-gate)
//      - 256 MoE experts top-8 + sigmoid-gated shared expert, SwiGLU
//      - Supports BOTH standard GGUF (`ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`)
//        AND Coachwhip interleaved (`ffn_exps.packed` + `coachwhip.blk.*`)
//   2. Gemma 4 26B-A4B (`gemma4`):
//      - Interleaved Sliding-Window Attention (SWA) + Full Attention (proportional RoPE via `rope_freqs`,
//        QK-norm + weightless V-norm, optional `k_eq_v`, attention scale = 1.0, optional shared KV layers)
//      - Parallel Shared Dense GeGLU MLP (`ffn_norm`, `post_ffw_norm_1`) +
//        128 Routed GeGLU Experts top-8 (`pre_ffw_norm_2`, hybrid weightless-RMSNorm router with
//        `ffn_gate_inp.scale`, split OR fused `ffn_gate_up_exps`, optional `ffn_down_exps.scale`,
//        `post_ffw_norm_2`) + `post_ffw_norm` + `layer_output_scale`
//      - Embedding scale sqrt(H) + `final_logit_softcapping`
//
// Exact Speculative Rollback:
//   - `rollback_to(int pos)` rolls back BOTH KV cache AND DeltaNet recurrent state bit-for-bit!
//   - Uses lightweight base snapshot + per-step DeltaNet input replay (low RAM, <3ms rollback)
//     plus explicit `save_recurrent_state()` / `restore_recurrent_state()`.

#include "cpu_arch_profile.hpp"
#include "cpu_chat_template.hpp"
#include "cpu_moe_kernels.hpp"
#include "cpu_kv_tier.hpp"
#include "cpu_numa_weights.hpp"
#include "cpu_qwen4_layers.hpp"
#include "cpu_runtime_config.hpp"
#include "cpu_trunk_tap.hpp"
#include "cpu_weight_packer.hpp"
#include "os_io_compat.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace orochi::cpu_moe {

// ============================================================================
// Embedded GGUF Tokenizer (GPT-2 Byte-BPE for Qwen3.5/3.6 + SPM Metaspace for Gemma 4)
// ============================================================================
struct CpuTokenizer {
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::string, int> special_to_id;
    std::unordered_map<uint64_t, int> merge_rank;
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;
    bool use_metaspace = false; // true for Gemma/SentencePiece ("▁"), false for GPT-2 BPE ("Ġ")
    bool add_bos = false;
    int bos_id = -1;
    int eos_id = -1;
    std::vector<int> eos_ids;

    bool should_add_bos() const { return add_bos; }

    void init_byte_tables() {
        auto cp_to_utf8 = [](uint32_t cp) -> std::string {
            std::string s;
            if (cp < 0x80) s.push_back((char)cp);
            else if (cp < 0x800) {
                s.push_back((char)(0xC0 | (cp >> 6)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                s.push_back((char)(0xE0 | (cp >> 12)));
                s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            byte_to_utf8[b] = cp_to_utf8(cp);
            utf8_to_byte[byte_to_utf8[b]] = (uint8_t)b;
        }
    }

    void build(const std::vector<std::string>& toks,
               const std::vector<int32_t>& tok_types,
               const std::vector<std::string>& merges,
               const std::string& tok_model,
               int bos, int eos, int eot, bool add_bos_flag, int eom = -1) {
        init_byte_tables();
        vocab = toks;
        bos_id = bos;
        eos_id = eos;
        add_bos = add_bos_flag;
        use_metaspace = (tok_model == "llama" || tok_model == "spm" || tok_model == "gemma4");
        token_to_id.clear();
        special_to_id.clear();
        merge_rank.clear();
        eos_ids.clear();

        token_to_id.reserve(vocab.size() * 2 + 16);
        for (size_t i = 0; i < vocab.size(); ++i) {
            token_to_id[vocab[i]] = (int)i;
            if (i < tok_types.size() && (tok_types[i] == 3 || tok_types[i] == 4)) {
                special_to_id[vocab[i]] = (int)i;
            }
        }
        // Standard Qwen3.5/3.6/4, Gemma 4, GLM-4.5, Llama-3, and Mistral special tokens
        for (const char* sp : {"<|endoftext|>", "<|im_start|>", "<|im_end|>",
                               "<think>", "</think>", "<tool_call>", "</tool_call>",
                               "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>",
                               "<|turn>", "<turn|>", "<|channel>", "<channel|>",
                               "<|thought|>", "<thought|>",
                               "[gMASK]", "<sop>", "<eop>",
                               "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
                               "<|begin_of_box|>", "<|end_of_box|>",
                               "<|begin_of_text|>", "<|end_of_text|>",
                               "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
                               "[INST]", "[/INST]", "<s>", "</s>"}) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end()) special_to_id[sp] = it->second;
        }
        auto add_eos = [&](int id) {
            if (id >= 0 && std::find(eos_ids.begin(), eos_ids.end(), id) == eos_ids.end())
                eos_ids.push_back(id);
        };
        add_eos(eos);
        add_eos(eot);
        add_eos(eom);
        for (const char* sp : {"<|endoftext|>", "<|im_end|>", "<eos>", "<end_of_turn>", "<turn|>",
                               "<|user|>", "<|observation|>", "<eop>",
                               "<|eot_id|>", "<|end_of_text|>", "</s>"}) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end()) add_eos(it->second);
        }

        merge_rank.reserve(merges.size() * 2 + 16);
        for (size_t r = 0; r < merges.size(); ++r) {
            size_t sp = merges[r].find(' ');
            if (sp == std::string::npos) continue;
            auto ita = token_to_id.find(merges[r].substr(0, sp));
            auto itb = token_to_id.find(merges[r].substr(sp + 1));
            if (ita != token_to_id.end() && itb != token_to_id.end()) {
                uint64_t key = ((uint64_t)(uint32_t)ita->second << 32) | (uint32_t)itb->second;
                merge_rank[key] = (int)r;
            }
        }
    }

    bool is_eos(int id) const {
        return std::find(eos_ids.begin(), eos_ids.end(), id) != eos_ids.end();
    }

    void bpe_encode_bytes(const std::string& bytes, std::vector<int>& out) const {
        if (bytes.empty()) return;
        std::vector<int> ids;
        ids.reserve(bytes.size());
        if (use_metaspace) {
            // SentencePiece: replace ASCII space with "▁" (\xE2\x96\x81), fallback to <0xXX>
            std::string s;
            s.reserve(bytes.size() + 16);
            for (unsigned char c : bytes) {
                if (c == ' ') s += "\xE2\x96\x81";
                else s.push_back((char)c);
            }
            size_t i = 0;
            while (i < s.size()) {
                unsigned char c = (unsigned char)s[i];
                size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
                if (i + len > s.size()) len = 1;
                std::string ch = s.substr(i, len);
                auto it = token_to_id.find(ch);
                if (it != token_to_id.end()) {
                    ids.push_back(it->second);
                } else {
                    for (size_t k = 0; k < len; ++k) {
                        char hex[8];
                        std::snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned char)s[i + k]);
                        auto hit = token_to_id.find(hex);
                        if (hit != token_to_id.end()) ids.push_back(hit->second);
                    }
                }
                i += len;
            }
        } else {
            for (unsigned char c : bytes) {
                auto it = token_to_id.find(byte_to_utf8[c]);
                if (it != token_to_id.end()) ids.push_back(it->second);
            }
        }
        while (ids.size() >= 2) {
            int best_rank = 1 << 30;
            size_t best_pos = std::string::npos;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                uint64_t k = ((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1];
                auto it = merge_rank.find(k);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = i;
                }
            }
            if (best_pos == std::string::npos) break;
            std::string merged = vocab[ids[best_pos]] + vocab[ids[best_pos + 1]];
            auto it = token_to_id.find(merged);
            if (it == token_to_id.end()) break;
            ids[best_pos] = it->second;
            ids.erase(ids.begin() + (ptrdiff_t)(best_pos + 1));
        }
        out.insert(out.end(), ids.begin(), ids.end());
    }

    std::vector<int> encode(const std::string& text, bool prepend_bos = false) const {
        std::vector<int> out;
        if (prepend_bos && bos_id >= 0) out.push_back(bos_id);

        std::vector<std::pair<std::string, int>> specials(special_to_id.begin(), special_to_id.end());
        std::sort(specials.begin(), specials.end(), [](const auto& a, const auto& b) {
            return a.first.size() > b.first.size();
        });

        size_t pos = 0;
        while (pos < text.size()) {
            size_t next_sp = std::string::npos;
            int sp_id = -1;
            size_t sp_len = 0;
            for (const auto& kv : specials) {
                if (kv.first.empty()) continue;
                size_t p = text.find(kv.first, pos);
                if (p != std::string::npos && (p < next_sp || (p == next_sp && kv.first.size() > sp_len))) {
                    next_sp = p; sp_id = kv.second; sp_len = kv.first.size();
                }
            }
            size_t seg_end = (next_sp == std::string::npos) ? text.size() : next_sp;
            if (seg_end > pos) {
                if (use_metaspace) {
                    bpe_encode_bytes(text.substr(pos, seg_end - pos), out);
                } else {
                    // Exact Qwen2 / Qwen3.5 / Qwen3.6 GPT-2 BPE pre-tokenizer:
                    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
                    auto is_crlf = [](unsigned char c) { return c == '\n' || c == '\r'; };
                    auto is_sp   = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\v' || c == '\f'; };
                    auto is_ws   = [&](unsigned char c) { return is_sp(c) || is_crlf(c); };
                    auto is_al   = [](unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; };
                    auto is_dg   = [](unsigned char c) { return c >= '0' && c <= '9'; };
                    auto is_punc = [&](unsigned char c) { return !is_ws(c) && !is_al(c) && !is_dg(c); };
                    auto to_lo   = [](unsigned char c) -> unsigned char { return (c >= 'A' && c <= 'Z') ? (unsigned char)(c - 'A' + 'a') : c; };

                    size_t i = pos;
                    while (i < seg_end) {
                        size_t j = i;
                        unsigned char c0 = (unsigned char)text[i];

                        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
                        if (c0 == '\'' && i + 1 < seg_end) {
                            unsigned char c1 = to_lo((unsigned char)text[i + 1]);
                            unsigned char c2 = (i + 2 < seg_end) ? to_lo((unsigned char)text[i + 2]) : 0;
                            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                                j = i + 2;
                            } else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                                j = i + 3;
                            }
                        }

                        // 2. [^\r\n\p{L}\p{N}]?\p{L}+ (letters with optional non-newline/non-alnum prefix e.g. ' def', '_var', '(x', '.attr')
                        if (j == i) {
                            if (is_al(c0)) {
                                j = i + 1;
                                while (j < seg_end && is_al((unsigned char)text[j])) ++j;
                            } else if (!is_crlf(c0) && !is_dg(c0) && i + 1 < seg_end && is_al((unsigned char)text[i + 1])) {
                                j = i + 2;
                                while (j < seg_end && is_al((unsigned char)text[j])) ++j;
                            }
                        }

                        // 3. Single digit: \p{N} (Qwen3.5/3.6 splits digits 1-by-1!)
                        if (j == i && is_dg(c0)) {
                            j = i + 1;
                        }

                        // 4. Optional single space + punctuation run + trailing newlines:  ?[^\s\p{L}\p{N}]+[\r\n]*
                        // Preserves multi-char code tokens: ' ==', ' !=', ' ->', ' <=', ' >=', '():\n', '```\n', etc.!
                        if (j == i && (is_punc(c0) || (c0 == ' ' && i + 1 < seg_end && is_punc((unsigned char)text[i + 1])))) {
                            j = (c0 == ' ') ? (i + 1) : i;
                            while (j < seg_end && is_punc((unsigned char)text[j])) ++j;
                            while (j < seg_end && is_crlf((unsigned char)text[j])) ++j;
                        }

                        // 5. Whitespace ending in newline(s): \s*[\r\n]+
                        if (j == i && is_ws(c0)) {
                            size_t k = i;
                            size_t last_nl = std::string::npos;
                            while (k < seg_end && is_ws((unsigned char)text[k])) {
                                if (is_crlf((unsigned char)text[k])) last_nl = k;
                                ++k;
                            }
                            if (last_nl != std::string::npos) {
                                j = last_nl + 1;
                            } else {
                                // 6. \s+(?!\S) | \s+ (keep final space attached to next word/punct when len > 1)
                                j = k;
                                if (j < seg_end && j - i > 1) --j;
                            }
                        }

                        if (j == i) j = i + 1; // Safety fallback
                        bpe_encode_bytes(text.substr(i, j - i), out);
                        i = j;
                    }
                }
            }
            if (next_sp != std::string::npos) {
                out.push_back(sp_id);
                pos = next_sp + sp_len;
            } else {
                break;
            }
        }
        return out;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)vocab.size()) return "";
        const std::string& s = vocab[id];
        if (special_to_id.count(s)) return s;
        if (use_metaspace) {
            if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
                unsigned v = 0;
                if (std::sscanf(s.c_str(), "<0x%02X>", &v) == 1) return std::string(1, (char)v);
            }
            std::string out;
            out.reserve(s.size());
            for (size_t i = 0; i < s.size(); ) {
                if (i + 2 < s.size() && (unsigned char)s[i] == 0xE2 &&
                    (unsigned char)s[i + 1] == 0x96 && (unsigned char)s[i + 2] == 0x81) {
                    out.push_back(' ');
                    i += 3;
                } else {
                    out.push_back(s[i++]);
                }
            }
            return out;
        }
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = (unsigned char)s[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > s.size()) len = 1;
            std::string ch = s.substr(i, len);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) out.push_back((char)it->second);
            else out += ch;
            i += len;
        }
        return out;
    }
};

// ============================================================================
// Unified Sparse-MoE Architecture Config (Qwen3.5/3.6 + Gemma 4 + GLM-4.5)
// ============================================================================
enum class CpuArchKind {
    Unknown = 0,
    Qwen35MoE,   // qwen35moe / qwen3moe / qwen2 / qwen3
    Gemma4MoE,   // gemma4 (26B-A4B MoE or dense fallback)
    Glm4MoE,     // glm4moe (GLM-4.5-Air / GLM-4.5)
    Qwen4Exp,    // qwen4exp (Qwen4-35B-A3B: 4-stream HC + GDN + QSA + blk.1 Engram PLE + 256E MoE)
    Generic,     // Generic standard dense / MoE transformer (Llama, Mistral, Mixtral, Phi, etc.)
};

struct CpuMoeConfig {
    std::string arch;
    std::string model_name;
    CpuArchKind kind = CpuArchKind::Unknown;
    CpuArchProfile profile;

    int n_layer = 0;
    int trailing_block_count = 0;      // Extra trailing prediction blocks excluded from trunk n_layer
    int leading_dense_block_count = 0; // Leading dense FFN layers (e.g. 1 on GLM-4.5-Air, 3 on GLM-4.5)
    int n_embd = 0;
    int n_vocab = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;          // Full attention head_dim
    int head_dim_swa = 0;      // Gemma 4 SWA head_dim (defaults to head_dim)
    int n_rot = 0;             // Partial RoPE dim (0 or head_dim = full)
    float rms_eps = 1e-6f;
    float rope_freq_base = 1000000.0f;
    float rope_freq_base_swa = 10000.0f;
    bool use_neox_rope = true; // false for Llama/Mistral/Mixtral interleaved RoPE

    // MoE parameters
    int n_expert = 0;
    int n_expert_used = 8;
    int n_ff_exp = 0;
    int n_ff_shexp = 0;        // Qwen3.5/GLM-4.5/Qwen4 shared expert OR Gemma 4 shared dense MLP (`feed_forward_length`)
    bool use_gelu = false;     // false=SwiGLU (Qwen/GLM-4.5/Llama), true=GeGLU (Gemma 4)
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.0f;
    int expert_gating_func = 0;  // 0=arch default, 1=softmax, 2=sigmoid
    bool router_sigmoid = false; // true for sigmoid top-K routing (+ optional selection-only exp_probs_b bias)

    // Qwen3.5/3.6/4 Hybrid DeltaNet
    int full_attn_interval = 4;
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;
    int ssm_time_step_rank = 32;
    int ssm_inner_size = 4096;
    bool gdn_sigmoid_z = false;     // true for qwen4exp (`sigmoid(z)`), false for qwen35moe (`silu(z)`)
    bool gdn_beta_first_ab = false; // true for qwen4exp (`ssm_beta_alpha` is `[beta | alpha]`)

    // Qwen4-Exp 4-Stream Hyper-Connections, QSA Sparse Indexer & 3-Gram Engram PLE
    int hc_count = 1;
    int hc_lowrank = 0;
    int indexer_n_heads = 4;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;
    std::vector<int>      ple_layers;
    int                   ple_ngram_size = 3;
    int                   ple_heads_per_ngram = 8;
    int                   ple_conv_kernel = 4;
    int                   ple_eos_token_id = 248044;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;

    // Gemma 4 SWA / Scaling / Softcapping / Per-Layer KV & Embeddings (PLE)
    int sliding_window = 0;
    std::vector<int> layer_is_sliding;   // [n_layer] 1=SWA, 0=Full
    std::vector<int> layer_n_head_kv;    // [n_layer] per-layer KV heads (e.g. Gemma 4: [8,8,8,8,8,2,...])
    int n_kv_shared_layers = 0;
    std::vector<int> kv_source_layer;    // [n_layer] -1 if owns KV, else source layer index
    int n_embd_per_layer = 0;            // Gemma 4 E2B/E4B PLE dim (256) OR Qwen4 per-head Engram dim (128)
    float embed_scale = 1.0f;
    float attn_scale_override = 0.0f;    // Gemma 4 uses 1.0f; 0.0f means 1/sqrt(hd)
    float final_logit_softcapping = 0.0f;
    bool has_v_norm = false;             // Gemma 4 weightless V RMSNorm

    bool coachwhip_interleaved = false;
};

// ============================================================================
// Compact FP16 Turn-Boundary Recurrent Checkpoint (~30 MiB for Qwen4-35B)
// Enables O(1) multi-turn prefix rollback across DeltaNet/PLE/QSA without
// ever wiping 30K-1M cached context when `<think>` is stripped or toggled!
// ============================================================================
struct TurnBoundaryCheckpoint {
    int pos = -1;
    std::vector<uint16_t>           ssm_state_f16; // FP16-compressed [n_lin * nv * kd * vd] (~30 MiB for Qwen4-35B!)
    std::vector<float>              conv_state;    // Exact FP32 [n_lin * lin_c * conv_k] (~3.7 MiB)
    Qwen4PleState                   ple_state;     // Exact FP32 blk.1 Engram PLE state (~16 KiB)
    std::vector<Qwen4QsaCheckpoint> qsa_ckpts;     // O(1) QSA tail + group counts (~20 KiB)
    bool valid() const { return pos >= 0; }
    size_t memory_bytes() const {
        return ssm_state_f16.capacity() * sizeof(uint16_t) +
               conv_state.capacity() * sizeof(float);
    }
};

// ============================================================================
// DeltaNet / Engram / QSA Recurrent State Snapshot (100% Bit-Exact Rollback)
// ============================================================================
struct RecurrentSnapshot {
    static constexpr size_t MAX_TURN_CHECKPOINTS = 4;

    int pos = -1;
    std::vector<float>         ssm_state;       // [n_lin * nv * kd * vd]
    std::vector<float>         conv_state;      // [n_lin * lin_c * conv_k]
    Qwen4PleState              cur_ple_state;   // Active Qwen4 blk.1 Engram PLE state (empty if unused)
    Qwen4PleState              base_ple_state;  // Checkpointed Qwen4 PLE state at `pos`
    std::vector<Qwen4QsaState>      cur_qsa_states; // Active Qwen4 QSA indexer states [n_kv_own]
    std::vector<Qwen4QsaCheckpoint> base_qsa_ckpts; // O(1) ~2KB/layer checkpoints at `pos` (zero 640 MiB copy at 1M!)
    std::vector<TurnBoundaryCheckpoint> turn_ckpts; // Lazy FP16 multi-turn checkpoint ring (0 B until first turn!)
    bool valid() const { return pos >= 0; }
};

// ============================================================================
// Pure-CPU Sparse-MoE Engine
// ============================================================================
class CpuMoeEngine : public ITrunkHiddenTap {
public:
    struct GgufTensor {
        std::string name;
        int shard_idx = -1;
        uint32_t ggml_type = 0;
        std::vector<int64_t> dims;
        uint64_t file_offset = 0;
        uint64_t nbytes = 0;
    };

    struct LayerWeights {
        int layer_idx = 0;
        bool is_deltanet = false;
        bool is_sliding = false;
        bool owns_kv = true;
        int kv_src_layer = -1;
        int lin_idx = -1;
        int kv_idx = -1; // index into kv_layers
        int head_dim = 0;
        int n_head_kv = 0;
        bool has_q_gate = false;
        bool is_moe = false;
        bool has_fused_gate_up = false;
        bool has_split_exps = false;
        bool is_coachwhip_packed = false;
        bool has_shared_expert = false;
        bool has_hc = false;

        // Norms & 1D vectors (decoded to FP32 at load time)
        std::vector<float> attn_norm;
        std::vector<float> post_attn_norm;
        std::vector<float> q_norm;
        std::vector<float> k_norm;
        std::vector<float> q_bias;             // Optional FP32 Q projection bias [q_dim] (e.g. GLM-4.5)
        std::vector<float> k_bias;             // Optional FP32 K projection bias [kv_dim]
        std::vector<float> v_bias;             // Optional FP32 V projection bias [kv_dim]
        std::vector<float> o_bias;             // Optional FP32 O projection bias [H]
        std::vector<float> rope_freqs;         // Gemma 4 proportional RoPE divisors [hd/2]
        std::vector<float> rope_inv_freq;      // Precomputed inv_freq[hd/2] (eliminates per-step std::pow!)

        // Qwen3.5/3.6 DeltaNet params
        std::vector<float> conv_w;             // [lin_c * conv_k]
        std::vector<float> ssm_a;              // [nv]
        std::vector<float> ssm_dt_bias;        // [nv]
        std::vector<float> ssm_norm;           // [vd]

        // Gemma 4 extra norms & scales
        std::vector<float> ffn_norm;           // shared dense MLP pre-norm
        std::vector<float> ffn_post_norm_1;    // shared dense MLP post-norm
        std::vector<float> ffn_pre_norm_2;     // routed MoE pre-norm
        std::vector<float> ffn_post_norm_2;    // routed MoE post-norm
        std::vector<float> ffn_post_norm;      // combined FFN post-norm
        std::vector<float> router_input_scale; // Gemma 4 `ffn_gate_inp.scale` [H]
        std::vector<float> down_exps_scale;    // Gemma 4 `ffn_down_exps.scale` [n_expert]
        std::vector<float> ple_post_norm;      // Gemma 4 E2B/E4B `post_norm.weight` [H]
        float layer_output_scale = 1.0f;

        // Shared expert gate & sigmoid router selection bias
        std::vector<float> sh_gate_inp;        // [H]
        std::vector<float> exp_probs_b;        // Selection-only sigmoid router bias [n_expert] (e.g. GLM-4.5)

        // Dense 2D MatrixViews (mmap'd zero-copy or optionally repacked!)
        MatrixView w_qkv, w_z, w_alpha, w_beta, w_ssm_out; // DeltaNet
        MatrixView w_q, w_k, w_v, w_o, w_qkv_attn;         // Attention (GQA / SWA)
        MatrixView w_router;                               // [n_expert, H]
        MatrixView w_sh_gate, w_sh_up, w_sh_down;          // Shared expert / Gemma 4 dense MLP
        MatrixView w_ple_inp_gate, w_ple_proj;             // Gemma 4 E2B/E4B PLE gate & proj
        Qwen4HcWeights hc_attn, hc_ffn;                    // Qwen4 4-stream Hyper-Connections

        // Routed MoE raw pointers & geometry
        const uint8_t* exps_gate_base = nullptr;
        const uint8_t* exps_up_base   = nullptr;
        const uint8_t* exps_down_base = nullptr;
        const uint8_t* exps_packed_base = nullptr; // Coachwhip interleaved OR Gemma4 fused gate_up
        std::vector<const uint8_t*> split_exps_gate; // Optional split per-expert tensors (e.g. Mixtral ffn_gate.0)
        std::vector<const uint8_t*> split_exps_up;
        std::vector<const uint8_t*> split_exps_down;
        uint32_t gate_type = 0, up_type = 0, down_type = 0;
        size_t gate_rb = 0, up_rb = 0, down_rb = 0;
        size_t gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
        size_t packed_exp_stride = 0; // Coachwhip stride per expert
    };

    CpuMoeConfig cfg;
    CpuTokenizer tok;
    CpuPool pool;

    std::vector<LayerWeights> layers;
    std::vector<TieredKvLayerCache> kv_layers;
    std::deque<RepackedMatrix> repacked_store; // pointer-stable storage for repacked dense matrices

    const uint8_t* tok_embd_ptr = nullptr;
    uint32_t tok_embd_type = 0;
    size_t tok_embd_rb = 0;

    // Gemma 4 E2B/E4B Per-Layer Embeddings (PLE)
    bool has_ple = false;
    const uint8_t* ple_tok_embd_ptr = nullptr;
    uint32_t ple_tok_embd_type = 0;
    size_t ple_tok_embd_rb = 0;
    MatrixView w_ple_model_proj;
    std::vector<float> ple_proj_norm;

    std::vector<float> out_norm;
    Qwen4HcWeights     qwen4_final_hc_; // Qwen4 output_hc_{norm,down,up} (replaces out_norm when hc_count > 1)
    CpuQwen4PleLayer   qwen4_ple_;      // Qwen4 blk.1 Engram PLE (zero-RAM pread_exact on Shard 2)
    std::vector<CpuQsaIndexerLayer> qwen4_qsa_indexers_; // [n_kv_own] optional QSA sparse block indexers
    bool               has_qsa_indexers_ = false;
    Qwen4HcScratch     hc_scratch_;
    AlignedFloatVec    hc_inj_attn_;
    AlignedFloatVec    hc_inj_ffn_;
    std::vector<Qwen4PleState>        ple_step_snaps_;
    std::vector<Qwen4QsaCheckpoint>   qsa_step_ckpts_;
    std::vector<std::vector<int32_t>> qsa_indices_buf_; // Reusable per-token QSA top-K token indices (zero heap churn)
    MatrixView lm_head;
    std::vector<uint8_t> compressed_lm_head_; // Optional in-memory compressed draft lm_head (Q4_0 / Q2_K)
    CpuWeightPacker weight_packer;            // Universal load-time Q8_0/Q6_K -> Q4_K/Q4_0 CPU repacker
    NumaWeightArena numa_arena;               // Dual-socket NUMA-local first-touch weight arena (0B on 1-socket)

    // =========================================================================
    // ITrunkHiddenTap — Generic Auxiliary Layer / Final Hidden-State Capture
    // Zero overhead when aux_spec_.empty() (single branch on aux_tap_has_layers_)!
    // =========================================================================
    void set_aux_hidden_layers(const TrunkTapSpec& spec) override {
        aux_spec_ = spec;
        std::vector<int> clean_ids;
        clean_ids.reserve(spec.aux_layer_ids.size());
        for (int lid : spec.aux_layer_ids) {
            if (lid < 0) continue;
            if (cfg.n_layer > 0 && lid >= cfg.n_layer) continue;
            clean_ids.push_back(lid);
        }
        std::sort(clean_ids.begin(), clean_ids.end());
        clean_ids.erase(std::unique(clean_ids.begin(), clean_ids.end()), clean_ids.end());
        aux_spec_.aux_layer_ids = std::move(clean_ids);
        rebuild_aux_tap_tables();
    }

    TrunkTapView aux_hidden_states() const override {
        TrunkTapView v;
        if (aux_n_tokens_ <= 0 || aux_n_embd_ <= 0) return v;
        v.pos0     = aux_pos0_;
        v.n_tokens = aux_n_tokens_;
        v.n_embd   = aux_n_embd_;
        if (!aux_spec_.aux_layer_ids.empty() &&
            aux_layer_ptrs_.size() == aux_spec_.aux_layer_ids.size()) {
            v.layer_ids  = aux_spec_.aux_layer_ids.data();
            v.layer_ptrs = aux_layer_ptrs_.data();
            v.n_layers   = (int)aux_spec_.aux_layer_ids.size();
        }
        if (aux_spec_.capture_final_normed && !aux_final_normed_.empty()) {
            v.final_normed_ptr = aux_final_normed_.data();
        }
        if (aux_spec_.capture_final_raw && !aux_final_raw_.empty()) {
            v.final_raw_ptr = aux_final_raw_.data();
        }
        return v;
    }

    // Zero-copy slice of captured auxiliary hidden states for tokens [tok_offset .. tok_offset + n_toks - 1]
    // produced by the latest forward_multi_slot_decode() call.
    TrunkTapView aux_hidden_states_slice(int tok_offset, int n_toks, int slot_pos0,
                                         std::vector<const float*>& scratch_layer_ptrs) const {
        TrunkTapView v;
        if (n_toks <= 0 || tok_offset < 0 || aux_n_embd_ <= 0 ||
            tok_offset + n_toks > aux_n_tokens_) {
            return v;
        }
        v.pos0     = slot_pos0;
        v.n_tokens = n_toks;
        v.n_embd   = aux_n_embd_;
        const size_t elem_off = (size_t)tok_offset * (size_t)aux_n_embd_;
        if (!aux_spec_.aux_layer_ids.empty() &&
            aux_layer_bufs_.size() == aux_spec_.aux_layer_ids.size()) {
            scratch_layer_ptrs.resize(aux_layer_bufs_.size());
            for (size_t ti = 0; ti < aux_layer_bufs_.size(); ++ti) {
                scratch_layer_ptrs[ti] = aux_layer_bufs_[ti].data() + elem_off;
            }
            v.layer_ids  = aux_spec_.aux_layer_ids.data();
            v.layer_ptrs = scratch_layer_ptrs.data();
            v.n_layers   = (int)aux_spec_.aux_layer_ids.size();
        }
        if (aux_spec_.capture_final_normed && !aux_final_normed_.empty()) {
            v.final_normed_ptr = aux_final_normed_.data() + elem_off;
        }
        if (aux_spec_.capture_final_raw && !aux_final_raw_.empty()) {
            v.final_raw_ptr = aux_final_raw_.data() + elem_off;
        }
        return v;
    }

    // DeltaNet recurrent state (contiguous flat arrays for fast snapshot/restore)
    int n_lin_layers = 0;
    int lin_c = 0; // 2 * nk * kd + nv * vd
    std::vector<int>   lin_layer_indices; // [n_lin_layers] -> layer index il
    std::vector<float> dn_ssm_state;      // [n_lin * nv * kd * vd]
    std::vector<float> dn_conv_state;     // [n_lin * lin_c * conv_k]

    // Lightweight automatic rollback history for exact speculative verification!
    RecurrentSnapshot auto_base_snap;
    bool dn_save_pending = false;         // Lazy head-local snapshot inside run_deltanet_layer (zero cold DRAM read!)
    std::vector<float> dn_replay_conv_scratch; // [n_replay * n_lin * lin_c] reused across rollbacks
    struct DnReplayStep {
        // Per linear layer: qkv_raw[lin_c], alpha[nv], beta[nv]
        std::vector<float> qkv_all;   // [n_lin * lin_c]
        std::vector<float> alpha_all; // [n_lin * nv]
        std::vector<float> beta_all;  // [n_lin * nv]
        Qwen4PleState                   ple_after_step; // Qwen4 blk.1 Engram PLE state after this token
        std::vector<Qwen4QsaCheckpoint> qsa_after_step; // Qwen4 QSA indexer checkpoints [n_kv_own]
    };
    std::vector<DnReplayStep> dn_replay_log; // pre-allocated pool of replay entries
    size_t dn_replay_len = 0;                // active valid entries (avoids malloc/free per step!)

    bool has_recurrent_state() const {
        return n_lin_layers > 0 || qwen4_ple_.enabled || has_qsa_indexers_;
    }

    int max_ctx = 262144;
    int cur_pos = 0;
    bool loaded = false;

    // Reusable scratch (zero per-token / per-layer allocations in steady state, 64B-aligned!)
    struct LayerScratch {
        AlignedFloatVec h, xn, sub, rlog;
        std::vector<ActQ8> xq, aq, mq, lm_xq, rtr_xq;
        std::vector<const ActQ8*> xq_ptrs, aq_ptrs, mq_ptrs, lm_xptrs, rtr_xptrs;
        std::vector<float*> y_ptrs, sub_ptrs, lm_yptrs;
        std::vector<float*> pq, pk, pv, pf, pg, pu, pd;
        AlignedFloatVec qkv_raw, z_all, a_all, b_all, qkv_conv, aout;
        AlignedFloatVec q_all, k_all, v_all, fused_qkv;
        AlignedFloatVec sg, su, sd, cur_mlp, r_in;
        AlignedFloatVec rope_cos, rope_sin;
        int          rope_cache_pos0  = -1;
        int          rope_cache_K     = 0;
        int          rope_cache_half  = 0;
        float        rope_cache_theta = 0.0f;
        const float* rope_cache_rfreq = nullptr;
        std::vector<int>   eids;
        AlignedFloatVec    ewts;
        AlignedFloatVec    ple_inp, ple_proj, ple_gate, ple_tmp;
    } scratch;
    MoeScratch moe_scratch;
    std::mt19937 rng{42};

    // Optional zero-overhead per-component forensic profiler (enable via OROCHI_PROFILE=1 or set_profile(true))
    struct ProfileStats {
        uint64_t forward_calls = 0;
        uint64_t forward_tokens = 0;
        uint64_t moe_layer_calls = 0;
        uint64_t moe_unique_experts_sum = 0;
        uint64_t rollback_calls = 0;
        double embed_ms = 0.0;
        double dn_proj_ms = 0.0;
        double dn_rec_ms = 0.0;
        double dn_out_ms = 0.0;
        double attn_qkv_ms = 0.0;
        double attn_kv_ms = 0.0;
        double attn_out_ms = 0.0;
        double shared_mlp_ms = 0.0;
        double router_ms = 0.0;
        double moe_experts_ms = 0.0;
        double lm_head_ms = 0.0;
        double softcap_ms = 0.0;
        double norm_other_ms = 0.0;
        double rollback_ms = 0.0;
        double total_forward_ms = 0.0;

        void reset() { *this = ProfileStats{}; }
        double avg_unique_experts() const {
            return moe_layer_calls > 0 ? (double)moe_unique_experts_sum / (double)moe_layer_calls : 0.0;
        }
        void print(const char* tag) const {
            const double nf = forward_calls > 0 ? (double)forward_calls : 1.0;
            std::printf("\n[OROCHI-PROFILE %s] calls=%llu toks=%llu (avg_K=%.2f) | total=%.2f ms/call\n"
                        "  DeltaNet : proj=%.2f ms  rec=%.2f ms  out=%.2f ms  (sum=%.2f ms)\n"
                        "  Attention: qkv=%.2f ms   kv=%.2f ms   out=%.2f ms  (sum=%.2f ms)\n"
                        "  FFN/MoE  : shared=%.2f ms  router=%.2f ms  moe=%.2f ms  (avg_uniq_exp=%.2f)\n"
                        "  LM-Head  : gemm=%.2f ms  softcap=%.2f ms  norm/other=%.2f ms\n"
                        "  Rollback : %.2f ms/call (%llu calls, total=%.2f ms)\n",
                        tag ? tag : "",
                        (unsigned long long)forward_calls, (unsigned long long)forward_tokens,
                        (double)forward_tokens / nf, total_forward_ms / nf,
                        dn_proj_ms / nf, dn_rec_ms / nf, dn_out_ms / nf,
                        (dn_proj_ms + dn_rec_ms + dn_out_ms) / nf,
                        attn_qkv_ms / nf, attn_kv_ms / nf, attn_out_ms / nf,
                        (attn_qkv_ms + attn_kv_ms + attn_out_ms) / nf,
                        shared_mlp_ms / nf, router_ms / nf, moe_experts_ms / nf, avg_unique_experts(),
                        lm_head_ms / nf, softcap_ms / nf, (embed_ms + norm_other_ms) / nf,
                        rollback_calls > 0 ? (rollback_ms / (double)rollback_calls) : 0.0,
                        (unsigned long long)rollback_calls, rollback_ms);
            std::fflush(stdout);
        }
    };
    bool profile_enabled = false;
    ProfileStats profile;
    void set_profile(bool en) { profile_enabled = en; }
    void reset_profile() { profile.reset(); }
    const ProfileStats& profile_stats() const { return profile; }

    ~CpuMoeEngine() override { unload(); }

    const CpuMoeConfig& config() const { return cfg; }
    const CpuTokenizer& tokenizer() const { return tok; }
    CpuPool& thread_pool() { return pool; }
    const MatrixView& lm_head_view() const { return lm_head; }
    int vocab_size() const { return cfg.n_vocab; }
    int current_pos() const { return cur_pos; }
    int num_threads() const { return pool.n_threads; }
    bool is_loaded() const { return loaded; }
    bool is_eos(int id) const { return tok.is_eos(id); }

    // IoC embedding & LM-head projection helpers (allows drafters to share trunk weights with zero extra RAM!)
    void lookup_embed_vec(int32_t token_id, float* out_H) const {
        if (!tok_embd_ptr || !out_H || cfg.n_embd <= 0) return;
        const int tid = (token_id >= 0 && token_id < cfg.n_vocab) ? token_id : 0;
        dequant_row_any(tok_embd_ptr + static_cast<size_t>(tid) * tok_embd_rb, tok_embd_type, cfg.n_embd, out_H);
        if (cfg.embed_scale != 1.0f) {
            for (int i = 0; i < cfg.n_embd; ++i) out_H[i] *= cfg.embed_scale;
        }
    }

    void lookup_embed_batch(const int32_t* ids, int B, float* out_BxH) const {
        if (!ids || !out_BxH || B <= 0 || cfg.n_embd <= 0) return;
        const size_t H = static_cast<size_t>(cfg.n_embd);
        for (int t = 0; t < B; ++t) {
            lookup_embed_vec(ids[t], out_BxH + static_cast<size_t>(t) * H);
        }
    }

    void project_lm_head_batch(const float* x_BxH, int B, float* out_BxV) {
        if (!loaded || !lm_head.valid() || !x_BxH || !out_BxV || B <= 0) return;
        const int H = cfg.n_embd;
        const int V = cfg.n_vocab;
        auto& lm_xq    = scratch.lm_xq;    if (static_cast<int>(lm_xq.size()) < B) lm_xq.resize(static_cast<size_t>(B));
        auto& lm_xptrs = scratch.lm_xptrs; lm_xptrs.resize(static_cast<size_t>(B));
        auto& lm_yptrs = scratch.lm_yptrs; lm_yptrs.resize(static_cast<size_t>(B));
        if (should_parallel_tokens(B, H)) {
            pool.run([&](int tid, int nt) {
                for (int t = tid; t < B; t += nt) {
                    lm_xq[static_cast<size_t>(t)].prepare(x_BxH + static_cast<size_t>(t) * H, H);
                    lm_xptrs[static_cast<size_t>(t)] = &lm_xq[static_cast<size_t>(t)];
                    lm_yptrs[static_cast<size_t>(t)] = out_BxV + static_cast<size_t>(t) * static_cast<size_t>(V);
                }
            });
        } else {
            for (int t = 0; t < B; ++t) {
                lm_xq[static_cast<size_t>(t)].prepare(x_BxH + static_cast<size_t>(t) * H, H);
                lm_xptrs[static_cast<size_t>(t)] = &lm_xq[static_cast<size_t>(t)];
                lm_yptrs[static_cast<size_t>(t)] = out_BxV + static_cast<size_t>(t) * static_cast<size_t>(V);
            }
        }
        cpu_gemm_batch(pool, lm_head, lm_xptrs.data(), B, lm_yptrs.data(), false, 1.0f);
        if (cfg.final_logit_softcapping > 0.0f) {
            vec_softcap_batch_parallel(pool, lm_yptrs.data(), B, V, cfg.final_logit_softcapping);
        }
    }
    const std::string& arch_name() const { return cfg.arch; }
    const std::string& model_name() const { return cfg.model_name; }
    bool has_gemma4_turn_tokens() const { return tok.special_to_id.count("<|turn>") > 0; }
    const IChatTemplate& chat_template() const { return *chat_template_; }
    std::string format_messages(const std::vector<std::pair<std::string, std::string>>& msgs,
                                bool enable_thinking = false) const {
        return chat_template_->format_messages(msgs, enable_thinking);
    }
    uint64_t total_model_bytes() const {
        uint64_t s = 0;
        for (size_t i = 0; i < shard_sizes_.size(); ++i) {
            if (i < shard_mmaps_.size() && shard_mmaps_[i] == nullptr) continue; // Exclude disk-streamed Engram shard
            s += (uint64_t)shard_sizes_[i];
        }
        return s;
    }

    int max_context() const { return max_ctx; }
    int trailing_block_count() const { return cfg.trailing_block_count; }
    const std::vector<std::string>& shard_paths() const { return shard_paths_; }
    const std::vector<const uint8_t*>& shard_mmaps() const { return shard_mmaps_; }
    const std::vector<size_t>& shard_sizes() const { return shard_sizes_; }
    bool has_gguf_tensor(const std::string& name) const { return has_tensor(name); }
    const GgufTensor* find_gguf_tensor(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it != tensors_.end()) ? &it->second : nullptr;
    }
    const uint8_t* gguf_tensor_ptr(const GgufTensor& t) const { return tensor_ptr(t); }
    const uint8_t* gguf_tensor_ptr(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it != tensors_.end()) ? tensor_ptr(it->second) : nullptr;
    }
    MatrixView gguf_mat_view(const std::string& name) const { return make_mat_view(name); }
    bool read_gguf_tensor_f32(const std::string& name, std::vector<float>& out) const {
        return read_tensor_f32(name, out);
    }

    KvTierStats kv_stats() const {
        KvTierStats agg;
        bool picked_seq = false;
        for (const auto& kvc : kv_layers) {
            KvTierStats s = kvc.stats();
            agg.actual_bytes     += s.actual_bytes;
            agg.fp16_equiv_bytes += s.fp16_equiv_bytes;
            agg.promoted_hits    += s.promoted_hits;
            agg.promoted_misses  += s.promoted_misses;
            if (!picked_seq && !kvc.is_sliding()) {
                agg.total_tokens    = s.total_tokens;
                agg.hot_tokens      = s.hot_tokens;
                agg.cold_tokens     = s.cold_tokens;
                agg.promoted_tokens = s.promoted_tokens;
                picked_seq = true;
            }
        }
        if (!picked_seq && !kv_layers.empty()) {
            KvTierStats s = kv_layers[0].stats();
            agg.total_tokens    = s.total_tokens;
            agg.hot_tokens      = s.hot_tokens;
            agg.cold_tokens     = s.cold_tokens;
            agg.promoted_tokens = s.promoted_tokens;
        }
        agg.compression_ratio = (agg.actual_bytes > 0 && agg.fp16_equiv_bytes > 0)
                              ? ((double)agg.fp16_equiv_bytes / (double)agg.actual_bytes) : 1.0;
        return agg;
    }

    void unload() {
        close_shards();
        loaded = false;
        cfg = CpuMoeConfig{};
        layers.clear();
        kv_layers.clear();
        repacked_store.clear();
        compressed_lm_head_.clear();
        weight_packer.clear();
        numa_arena.clear();
        tensors_.clear();
        lin_layer_indices.clear();
        dn_ssm_state.clear();
        dn_conv_state.clear();
        dn_replay_conv_scratch.clear();
        dn_replay_log.clear();
        dn_replay_len = 0;
        dn_save_pending = false;
        auto_base_snap = RecurrentSnapshot{};
        has_ple = false;
        ple_tok_embd_ptr = nullptr;
        ple_proj_norm.clear();
        w_ple_model_proj = MatrixView{};
        out_norm.clear();
        qwen4_final_hc_ = Qwen4HcWeights{};
        qwen4_ple_.clear();
        qwen4_qsa_indexers_.clear();
        has_qsa_indexers_ = false;
        ple_step_snaps_.clear();
        qsa_step_ckpts_.clear();
        chat_template_ = std::make_unique<ChatMlTemplate>();
        kv_use_q8_ = true;
        cruise_enabled_ = true;
        cruise_threshold_tokens_ = 8192;
        cruise_recent_tokens_ = 4096;
        cruise_top_pages_ = 24;
        aux_spec_ = TrunkTapSpec{};
        rebuild_aux_tap_tables();
        scratch.rope_cache_pos0 = -1;
        cur_pos = 0;
    }

    static uint64_t detect_total_ram_bytes() {
#if defined(__APPLE__)
        uint64_t mem = 0;
        size_t len = sizeof(mem);
        if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) return mem;
        return 0;
#elif defined(__linux__)
        long pages = sysconf(_SC_PHYS_PAGES);
        long ps = sysconf(_SC_PAGESIZE);
        if (pages > 0 && ps > 0) return (uint64_t)pages * (uint64_t)ps;
        return 0;
#else
        return 0;
#endif
    }

    // =========================================================================
    // Load GGUF (single file, split shards, or directory) — ZERO Vulkan!
    // =========================================================================
    bool load(const std::string& gguf_path, int n_threads = 0, int max_ctx_req = 262144,
              bool repack_dense_req = false) {
        CpuRuntimeConfig rt{};
        rt.n_threads = n_threads;
        rt.max_ctx   = max_ctx_req;
        if (repack_dense_req) rt.repack_4row = true;
        return load(gguf_path, rt);
    }

    bool load(const std::string& gguf_path, const CpuRuntimeConfig& rt_cfg) {
        auto t0 = std::chrono::steady_clock::now();
        unload();
        kv_use_q8_ = rt_cfg.kv_use_q8;
        cruise_enabled_ = rt_cfg.cruise_enabled;
        cruise_threshold_tokens_ = rt_cfg.cruise_threshold_tokens;
        cruise_recent_tokens_ = rt_cfg.cruise_recent_tokens;
        cruise_top_pages_ = rt_cfg.cruise_top_pages;

        shard_paths_ = discover_shards(gguf_path);
        if (shard_paths_.empty()) {
            std::fprintf(stderr, "[OROCHI-CPU ERR] No GGUF files found at %s\n", gguf_path.c_str());
            return false;
        }

        std::vector<std::string> tok_strs, tok_merges;
        std::vector<int32_t> tok_types;
        std::string tok_model;
        int bos_id = -1, eos_id = -1, eot_id = -1, eom_id = -1;
        bool add_bos = false;
        bool add_bos_explicit = false;
        std::unordered_map<int, uint32_t> cw_gate_dt, cw_up_dt, cw_down_dt;
        std::unordered_map<int, size_t>   cw_exp_stride;

        std::vector<std::string> active_shard_paths;
        active_shard_paths.reserve(shard_paths_.size());
        for (size_t pi = 0; pi < shard_paths_.size(); ++pi) {
            int fd = orochi::os_io::open_ro(shard_paths_[pi].c_str());
            if (fd < 0) {
                std::fprintf(stderr, "[OROCHI-CPU ERR] Cannot open %s\n", shard_paths_[pi].c_str());
                close_shards();
                return false;
            }
            uint64_t fsz64 = 0;
            orochi::os_io::fstat_size(fd, fsz64);
            size_t fsz = (size_t)fsz64;

            const int si = (int)shard_fds_.size();
            bool shard_skipped = false;
            bool shard_engram_only = false;
            if (!parse_gguf_shard(fd, si, si == 0, tok_strs, tok_types, tok_merges,
                                  tok_model, bos_id, eos_id, eot_id, eom_id, add_bos, add_bos_explicit,
                                  cw_gate_dt, cw_up_dt, cw_down_dt, cw_exp_stride,
                                  shard_skipped, shard_engram_only)) {
                orochi::os_io::close_fd(fd);
                std::fprintf(stderr, "[OROCHI-CPU ERR] Failed parsing GGUF shard %s\n", shard_paths_[pi].c_str());
                close_shards();
                return false;
            }
            if (shard_skipped) {
                orochi::os_io::close_fd(fd);
                continue;
            }

            const uint8_t* mp = nullptr;
            if (!shard_engram_only) {
                mp = orochi::os_io::mmap_ro(fd, fsz);
                if (!mp) {
                    orochi::os_io::close_fd(fd);
                    std::fprintf(stderr, "[OROCHI-CPU ERR] mmap_ro failed for %s (size=%zu)\n", shard_paths_[pi].c_str(), fsz);
                    close_shards();
                    return false;
                }
#if defined(__linux__) && defined(MADV_NORMAL)
                // Keep file-backed GGUF mmaps on 4KB pages (MADV_NORMAL): MADV_HUGEPAGE triggers
                // THP file-collapse direct reclaim under 32 GB RAM (~22,500 majflt/req on Linux 6.8!).
                ::madvise(const_cast<uint8_t*>(mp), fsz, MADV_NORMAL);
#endif
            }
            active_shard_paths.push_back(shard_paths_[pi]);
            shard_fds_.push_back(fd);
            shard_mmaps_.push_back(mp);
            shard_sizes_.push_back(fsz);
        }
        shard_paths_.swap(active_shard_paths);

        // Prefetch mmap pages into RAM when the model fits comfortably (< 70% of physical RAM)
        // so DDR5 Linux machines stream at full speed without causing swap thrashing on 16 GB hosts!
        // On abundant-RAM servers (>= 24 GiB spare physical RAM), also hint MADV_HUGEPAGE to eliminate
        // 4KB TLB misses (+5-6% DDR5 STREAM throughput) without risking THP reclaim on tight-RAM hosts.
        {
            uint64_t total_ram = detect_total_ram_bytes();
            uint64_t mod_bytes = total_model_bytes();
            if (total_ram > 0 && mod_bytes > 0 && mod_bytes * 10ULL < total_ram * 7ULL) {
                const bool abundant_ram = (total_ram > mod_bytes + (24ULL << 30));
                for (size_t si = 0; si < shard_mmaps_.size(); ++si) {
                    if (!shard_mmaps_[si]) continue; // Never prefetch disk-streamed Shard 2 Engram!
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                    if (abundant_ram) {
                        ::madvise(const_cast<uint8_t*>(shard_mmaps_[si]), shard_sizes_[si], MADV_HUGEPAGE);
                    }
#else
                    (void)abundant_ram;
#endif
                    orochi::os_io::madvise_willneed(shard_mmaps_[si], shard_sizes_[si]);
                }
            }
        }

        // Universal capability-driven architecture profile detection (zero static whitelist!)
        auto has_t = [&](const std::string& tname) -> bool { return has_tensor(tname); };
        cfg.profile = detect_cpu_arch_profile(cfg.arch, has_t, cfg.n_embd, cfg.n_layer,
                                              cfg.expert_gating_func, /*raw_hf_zero_centered_norms=*/false);
        if (!cfg.profile.supported) {
            std::fprintf(stderr, "[OROCHI-CPU ERR] Unsupported GGUF architecture '%s' (missing standard transformer tensors)\n",
                         cfg.arch.c_str());
            close_shards();
            return false;
        }
        switch (cfg.profile.family) {
            case CpuArchFamily::Qwen4Exp:  cfg.kind = CpuArchKind::Qwen4Exp;  break;
            case CpuArchFamily::Qwen35MoE: cfg.kind = CpuArchKind::Qwen35MoE; break;
            case CpuArchFamily::Gemma4MoE: cfg.kind = CpuArchKind::Gemma4MoE; break;
            case CpuArchFamily::Glm4MoE:   cfg.kind = CpuArchKind::Glm4MoE;   break;
            default:                       cfg.kind = CpuArchKind::Generic;   break;
        }
        cfg.use_gelu            = cfg.profile.use_geglu;
        cfg.embed_scale         = cfg.profile.embed_scale;
        cfg.attn_scale_override = cfg.profile.attn_scale_override;
        cfg.has_v_norm          = cfg.profile.has_v_norm;
        cfg.router_sigmoid      = cfg.profile.use_sigmoid_router;
        cfg.use_neox_rope       = cfg.profile.use_neox_rope;
        cfg.gdn_sigmoid_z       = cfg.profile.gdn_sigmoid_z;
        cfg.gdn_beta_first_ab   = cfg.profile.gdn_beta_first_ab;
        if (cfg.profile.has_hc) {
            if (cfg.hc_count <= 1) cfg.hc_count = cfg.profile.hc_count;
            if (cfg.hc_lowrank <= 0) cfg.hc_lowrank = cfg.profile.hc_low_rank;
        } else {
            cfg.hc_count = 1;
            cfg.hc_lowrank = 0;
        }
        if (cfg.kind == CpuArchKind::Gemma4MoE && cfg.head_dim_swa <= 0) {
            cfg.head_dim_swa = cfg.head_dim;
        }
        if (cfg.trailing_block_count > 0 && cfg.n_layer > cfg.trailing_block_count) {
            const int candidate_trunk = cfg.n_layer - cfg.trailing_block_count;
            const std::string tp = "blk." + std::to_string(candidate_trunk) + ".";
            if (cfg.kind == CpuArchKind::Glm4MoE || cfg.kind == CpuArchKind::Qwen4Exp ||
                has_tensor(tp + "nextn.eh_proj.weight") || has_tensor(tp + "nextn.enorm.weight")) {
                cfg.n_layer = candidate_trunk;
            }
        }

        if (auto it = tensors_.find("token_embd.weight"); it != tensors_.end()) {
            const auto& loc = it->second;
            if (cfg.n_embd <= 0 && !loc.dims.empty()) cfg.n_embd = (int)loc.dims[0];
            if (loc.dims.size() >= 2) cfg.n_vocab = (int)loc.dims[1];
            tok_embd_ptr  = tensor_ptr(loc);
            tok_embd_type = loc.ggml_type;
            tok_embd_rb   = quant_row_bytes(loc.ggml_type, cfg.n_embd);
        } else {
            std::fprintf(stderr, "[OROCHI-CPU ERR] Missing token_embd.weight\n");
            close_shards();
            return false;
        }

        if (!tok_strs.empty()) {
            if (cfg.n_vocab <= 0) cfg.n_vocab = (int)tok_strs.size();
            if (cfg.kind == CpuArchKind::Gemma4MoE || (!add_bos_explicit && cfg.profile.add_bos_default)) {
                add_bos = true;
            }
            tok.build(tok_strs, tok_types, tok_merges, tok_model, bos_id, eos_id, eot_id, add_bos, eom_id);
        } else if (cfg.kind == CpuArchKind::Gemma4MoE || cfg.profile.add_bos_default) {
            tok.add_bos = true;
        }

        // Select IChatTemplate strategy once at load time via capability + vocab special-token probe
        chat_template_ = detect_chat_template(cfg.arch, [&](const std::string& sp) {
            return tok.special_to_id.count(sp) > 0 || tok.token_to_id.count(sp) > 0;
        });

        if (cfg.n_layer <= 0 || cfg.n_embd <= 0 || cfg.n_head <= 0) {
            std::fprintf(stderr, "[OROCHI-CPU ERR] Invalid GGUF hyperparameters (L=%d H=%d nH=%d)\n",
                         cfg.n_layer, cfg.n_embd, cfg.n_head);
            close_shards();
            return false;
        }
        if (cfg.n_head_kv <= 0) cfg.n_head_kv = cfg.n_head;
        if (cfg.head_dim <= 0) cfg.head_dim = cfg.n_embd / cfg.n_head;
        if (cfg.head_dim_swa <= 0) cfg.head_dim_swa = cfg.head_dim;
        if (cfg.n_rot <= 0) cfg.n_rot = cfg.head_dim;
        if (cfg.model_name.empty()) cfg.model_name = cfg.arch;

        // Gemma 4 KV sharing setup
        cfg.kv_source_layer.assign((size_t)cfg.n_layer, -1);
        if (cfg.kind == CpuArchKind::Gemma4MoE) {
            if ((int)cfg.layer_is_sliding.size() < cfg.n_layer) {
                cfg.layer_is_sliding.assign((size_t)cfg.n_layer, 0);
                if (cfg.sliding_window > 0) {
                    for (int il = 0; il < cfg.n_layer; ++il)
                        cfg.layer_is_sliding[il] = (((il + 1) % 6) != 0) ? 1 : 0;
                }
            }
            int kv_from_start = cfg.n_layer - cfg.n_kv_shared_layers;
            if (cfg.n_kv_shared_layers > 0 && kv_from_start >= 2) {
                for (int il = kv_from_start; il < cfg.n_layer; ++il) {
                    cfg.kv_source_layer[il] = kv_from_start - (cfg.layer_is_sliding[il] ? 2 : 1);
                }
            }
        }

        int nt = rt_cfg.n_threads > 0 ? rt_cfg.n_threads : std::max(1, (int)std::thread::hardware_concurrency());
        pool.init(nt);
        max_ctx = std::max(64, std::min(1048576, rt_cfg.max_ctx));

        // Final norm OR Qwen4 4-stream output_hc + LM head
        if (cfg.hc_count > 1 && has_tensor("output_hc_down.weight")) {
            if (!read_tensor_f32("output_hc_norm.weight", qwen4_final_hc_.norm_w)) {
                std::fprintf(stderr, "[OROCHI-CPU ERR] Missing output_hc_norm.weight\n");
                close_shards();
                return false;
            }
            qwen4_final_hc_.w_down_inject = make_mat_view("output_hc_down.weight");
            qwen4_final_hc_.w_up          = make_mat_view("output_hc_up.weight");
            if (!qwen4_final_hc_.valid()) {
                std::fprintf(stderr, "[OROCHI-CPU ERR] Invalid output_hc_{down,up}.weight\n");
                close_shards();
                return false;
            }
            if (cfg.hc_lowrank <= 0) cfg.hc_lowrank = qwen4_final_hc_.w_down_inject.N;
        } else if (!read_tensor_f32("output_norm.weight", out_norm)) {
            std::fprintf(stderr, "[OROCHI-CPU ERR] Missing output_norm.weight\n");
            close_shards();
            return false;
        }
        lm_head = make_mat_view("output.weight");
        if (!lm_head.valid()) lm_head = make_mat_view("token_embd.weight");

        // Optional dense-layer repacking via --repack or CpuRuntimeConfig::repack_4row
        const bool repack_dense = rt_cfg.repack_4row;
        auto maybe_repack = [&](MatrixView& mv) {
            if (!repack_dense || !mv.valid() || !RepackedMatrix::supports_type(mv.ggml_type)) return;
            RepackedMatrix rm;
            if (repack_matrix_4row(mv.raw, mv.ggml_type, mv.N, mv.K, rm)) {
                repacked_store.push_back(std::move(rm));
                mv.repacked = &repacked_store.back();
            }
        };
        if (qwen4_final_hc_.valid()) {
            maybe_repack(qwen4_final_hc_.w_down_inject);
            maybe_repack(qwen4_final_hc_.w_up);
        }

        // Qwen4-Exp `blk.1` Engram PLE (zero-RAM `pread_exact` from Shard 2 `per_layer_token_embd.weight`!)
        qwen4_ple_.clear();
        if (cfg.hc_count > 1 && cfg.profile.has_ple_engram) {
            const int ple_l = !cfg.ple_layers.empty() ? cfg.ple_layers[0] : 1;
            const std::string pp = "blk." + std::to_string(ple_l) + ".";
            const GgufTensor* engram_loc = find_gguf_tensor("per_layer_token_embd.weight");
            if (!engram_loc) engram_loc = find_gguf_tensor(pp + "ple_embed_tokens.weight");
            if (engram_loc && has_tensor(pp + "ple_key.weight") && has_tensor(pp + "ple_value.weight")) {
                const int hd_ng = (cfg.n_embd_per_layer > 0) ? cfg.n_embd_per_layer
                                : (!engram_loc->dims.empty() ? (int)engram_loc->dims[0] : 128);
                MatrixView wk = make_mat_view(pp + "ple_key.weight");
                MatrixView wv = make_mat_view(pp + "ple_value.weight");
                maybe_repack(wk);
                maybe_repack(wv);
                std::vector<float> nk, nq, nc, c1d;
                read_tensor_f32(pp + "ple_norm_key.weight", nk);
                read_tensor_f32(pp + "ple_norm_query.weight", nq);
                read_tensor_f32(pp + "ple_norm_conv.weight", nc);
                read_tensor_f32(pp + "ple_conv1d.weight", c1d);
                if (!qwen4_ple_.init_engram(
                        ple_l, cfg.n_embd, cfg.hc_count,
                        cfg.ple_ngram_size, cfg.ple_heads_per_ngram, hd_ng,
                        cfg.ple_conv_kernel, cfg.ple_eos_token_id, cfg.rms_eps,
                        cfg.ple_layer_multipliers, cfg.ple_head_offsets, cfg.ple_head_vocab_sizes,
                        shard_fds_[engram_loc->shard_idx], engram_loc->file_offset, engram_loc->ggml_type,
                        (engram_loc->dims.size() >= 2) ? engram_loc->dims[1] : 0,
                        wk, wv, std::move(nk), std::move(nq), std::move(nc), std::move(c1d))) {
                    std::fprintf(stderr, "[OROCHI-CPU WARN] Incomplete Qwen4 PLE tensors on blk.%d — PLE disabled\n", ple_l);
                }
            }
        }

        // Gemma 4 E2B/E4B Per-Layer Embeddings (PLE)
        if (cfg.kind == CpuArchKind::Gemma4MoE && cfg.n_embd_per_layer > 0 &&
            has_tensor("per_layer_token_embd.weight") && has_tensor("per_layer_model_proj.weight")) {
            const auto& loc = tensors_.at("per_layer_token_embd.weight");
            ple_tok_embd_ptr  = tensor_ptr(loc);
            ple_tok_embd_type = loc.ggml_type;
            ple_tok_embd_rb   = quant_row_bytes(loc.ggml_type, (int64_t)cfg.n_embd_per_layer * cfg.n_layer);
            w_ple_model_proj  = make_mat_view("per_layer_model_proj.weight");
            maybe_repack(w_ple_model_proj);
            read_tensor_f32("per_layer_proj_norm.weight", ple_proj_norm);
            has_ple = (ple_tok_embd_ptr != nullptr && w_ple_model_proj.valid() && !ple_proj_norm.empty());
        }

        // Build per-layer weight descriptors & KV caches
        layers.resize((size_t)cfg.n_layer);
        lin_layer_indices.clear();
        qwen4_qsa_indexers_.clear();
        has_qsa_indexers_ = false;
        n_lin_layers = 0;
        int n_kv_own = 0;

        for (int il = 0; il < cfg.n_layer; ++il) {
            auto& L = layers[il];
            L.layer_idx = il;
            std::string p = "blk." + std::to_string(il) + ".";

            if (cfg.hc_count > 1 && has_tensor(p + "hc_attn_down_inject.weight")) {
                L.has_hc = true;
                read_tensor_f32(p + "hc_attn_norm.weight", L.hc_attn.norm_w);
                L.hc_attn.w_down_inject = make_mat_view(p + "hc_attn_down_inject.weight");
                L.hc_attn.w_up          = make_mat_view(p + "hc_attn_up.weight");
                read_tensor_f32(p + "hc_ffn_norm.weight", L.hc_ffn.norm_w);
                L.hc_ffn.w_down_inject  = make_mat_view(p + "hc_ffn_down_inject.weight");
                L.hc_ffn.w_up           = make_mat_view(p + "hc_ffn_up.weight");
                maybe_repack(L.hc_attn.w_down_inject);
                maybe_repack(L.hc_attn.w_up);
                maybe_repack(L.hc_ffn.w_down_inject);
                maybe_repack(L.hc_ffn.w_up);
                if (!L.hc_attn.valid() || !L.hc_ffn.valid()) {
                    std::fprintf(stderr, "[OROCHI-CPU ERR] Missing/invalid Hyper-Connection tensors on blk.%d\n", il);
                    close_shards();
                    return false;
                }
            } else {
                read_tensor_f32(p + "attn_norm.weight", L.attn_norm);
                if (!read_tensor_f32(p + "post_attention_norm.weight", L.post_attn_norm)) {
                    read_tensor_f32(p + "ffn_norm.weight", L.post_attn_norm);
                }
            }

            L.is_deltanet = has_tensor(p + "ssm_a") || has_tensor(p + "ssm_out.weight");
            if (L.is_deltanet) {
                L.lin_idx = n_lin_layers++;
                lin_layer_indices.push_back(il);
                L.owns_kv = false;
                if (has_tensor(p + "attn_qkv_gate.weight")) {
                    // Qwen4 merged [qkv(lin_c) | z(z_dim)] -> zero-copy split into disjoint MatrixViews
                    const int kd = cfg.ssm_state_size;
                    const int nk = cfg.ssm_group_count;
                    const int nv = cfg.ssm_time_step_rank;
                    const int vd = (nv > 0) ? (cfg.ssm_inner_size / nv) : 128;
                    const int lc = 2 * nk * kd + nv * vd;
                    const int zd = nv * vd;
                    MatrixView qkvz = make_mat_view(p + "attn_qkv_gate.weight");
                    L.w_qkv = qkvz;
                    L.w_qkv.N = lc;
                    L.w_z = qkvz;
                    L.w_z.raw = qkvz.raw ? (qkvz.raw + (size_t)lc * qkvz.row_stride) : nullptr;
                    L.w_z.N = zd;
                } else {
                    L.w_qkv = make_mat_view(p + "attn_qkv.weight");
                    L.w_z   = make_mat_view(p + "attn_gate.weight");
                }
                if (has_tensor(p + "ssm_beta_alpha.weight")) {
                    // Qwen4 merged [beta(nv) | alpha(nv)] (beta-first!) -> zero-copy split
                    const int nv = cfg.ssm_time_step_rank;
                    MatrixView ab = make_mat_view(p + "ssm_beta_alpha.weight");
                    MatrixView first_half = ab;
                    first_half.N = nv;
                    MatrixView second_half = ab;
                    second_half.raw = ab.raw ? (ab.raw + (size_t)nv * ab.row_stride) : nullptr;
                    second_half.N = nv;
                    if (cfg.gdn_beta_first_ab) {
                        L.w_beta  = first_half;
                        L.w_alpha = second_half;
                    } else {
                        L.w_alpha = first_half;
                        L.w_beta  = second_half;
                    }
                } else {
                    L.w_alpha = make_mat_view(p + "ssm_alpha.weight");
                    L.w_beta  = make_mat_view(p + "ssm_beta.weight");
                }
                L.w_ssm_out = make_mat_view(p + "ssm_out.weight");
                maybe_repack(L.w_qkv);
                maybe_repack(L.w_z);
                maybe_repack(L.w_ssm_out);

                read_tensor_f32(p + "ssm_conv1d.weight", L.conv_w);
                read_tensor_f32(p + "ssm_a", L.ssm_a);
                read_tensor_f32(p + "ssm_dt.bias", L.ssm_dt_bias);
                read_tensor_f32(p + "ssm_norm.weight", L.ssm_norm);
            } else {
                L.is_sliding = (cfg.kind == CpuArchKind::Gemma4MoE && il < (int)cfg.layer_is_sliding.size())
                             ? (cfg.layer_is_sliding[il] != 0) : false;
                L.head_dim = L.is_sliding ? cfg.head_dim_swa : cfg.head_dim;
                L.n_head_kv = (il < (int)cfg.layer_n_head_kv.size() && cfg.layer_n_head_kv[il] > 0)
                            ? cfg.layer_n_head_kv[il] : cfg.n_head_kv;
                L.kv_src_layer = (il < (int)cfg.kv_source_layer.size()) ? cfg.kv_source_layer[il] : -1;
                L.owns_kv = (L.kv_src_layer < 0);

                if (has_tensor(p + "attn_qkv.weight")) {
                    L.w_qkv_attn = make_mat_view(p + "attn_qkv.weight");
                    maybe_repack(L.w_qkv_attn);
                } else {
                    L.w_q = make_mat_view(p + "attn_q.weight");
                    if (L.owns_kv) {
                        L.w_k = make_mat_view(p + "attn_k.weight");
                        L.w_v = make_mat_view(p + "attn_v.weight"); // may be invalid if Gemma 4 k_eq_v!
                        if (L.w_k.valid() && L.head_dim > 0 && (L.w_k.N % L.head_dim) == 0) {
                            L.n_head_kv = L.w_k.N / L.head_dim;
                        }
                    }
                    maybe_repack(L.w_q);
                    maybe_repack(L.w_k);
                    maybe_repack(L.w_v);
                }
                if (L.owns_kv) {
                    L.kv_idx = n_kv_own++;
                    const bool layer_has_qsa =
                        has_tensor(p + "indexer.q_proj.weight") && has_tensor(p + "indexer.k_proj.weight");

                    TieredKvLayerCache kvc;
                    KvTierConfig kv_cfg;
                    kv_cfg.max_ctx                 = max_ctx;
                    kv_cfg.n_kv                    = L.n_head_kv;
                    kv_cfg.head_dim                = L.head_dim;
                    kv_cfg.sliding_window          = (L.is_sliding && cfg.sliding_window > 0) ? cfg.sliding_window : 0;
                    kv_cfg.use_q8                  = kv_use_q8_;
                    // QSA layers use Qwen4's own trained sparse indexer (never generic un-trained 8K Cruise Control!).
                    kv_cfg.cruise_enabled          = layer_has_qsa ? false : cruise_enabled_;
                    kv_cfg.cruise_threshold_tokens = cruise_threshold_tokens_;
                    kv_cfg.cruise_recent_tokens    = cruise_recent_tokens_;
                    kv_cfg.cruise_top_pages        = cruise_top_pages_;
                    kvc.init(kv_cfg);
                    kv_layers.push_back(std::move(kvc));

                    CpuQsaIndexerLayer qsa_idx;
                    if (layer_has_qsa) {
                        qsa_idx.enabled           = true;
                        qsa_idx.n_heads           = std::max(1, cfg.indexer_n_heads);
                        qsa_idx.head_dim          = std::max(1, cfg.indexer_head_dim);
                        qsa_idx.compress_ratio    = std::max(1, cfg.indexer_compress_ratio);
                        qsa_idx.budget            = std::max(1, cfg.indexer_budget);
                        qsa_idx.local_tail_tokens = std::min(
                            CpuQsaIndexerLayer::DEFAULT_LOCAL_TAIL_TOKENS,
                            std::max(qsa_idx.compress_ratio, qsa_idx.budget / 2));
                        qsa_idx.rotary_dim        = (cfg.n_rot > 0) ? cfg.n_rot : 64;
                        qsa_idx.w_q               = make_mat_view(p + "indexer.q_proj.weight");
                        qsa_idx.w_k               = make_mat_view(p + "indexer.k_proj.weight");
                        read_tensor_f32(p + "indexer.q_norm.weight", qsa_idx.q_norm);
                        read_tensor_f32(p + "indexer.k_norm.weight", qsa_idx.k_norm);
                        if (qsa_idx.w_k.valid() && qsa_idx.w_k.N > 0) {
                            qsa_idx.head_dim = qsa_idx.w_k.N;
                        }
                        if (qsa_idx.w_q.valid() && qsa_idx.head_dim > 0 && (qsa_idx.w_q.N % qsa_idx.head_dim) == 0) {
                            qsa_idx.n_heads = qsa_idx.w_q.N / qsa_idx.head_dim;
                        }
                        has_qsa_indexers_ = true;
                    }
                    qwen4_qsa_indexers_.push_back(std::move(qsa_idx));
                } else {
                    L.kv_idx = layers[L.kv_src_layer].kv_idx;
                    L.n_head_kv = layers[L.kv_src_layer].n_head_kv;
                }
                L.w_o = make_mat_view(p + "attn_output.weight");
                maybe_repack(L.w_o);

                if (L.w_q.valid() && L.w_q.N == cfg.n_head * L.head_dim * 2) L.has_q_gate = true;
                read_tensor_f32(p + "attn_q.bias", L.q_bias);
                if (L.owns_kv) {
                    read_tensor_f32(p + "attn_k.bias", L.k_bias);
                    read_tensor_f32(p + "attn_v.bias", L.v_bias);
                }
                read_tensor_f32(p + "attn_output.bias", L.o_bias);
                read_tensor_f32(p + "attn_q_norm.weight", L.q_norm);
                read_tensor_f32(p + "attn_k_norm.weight", L.k_norm);
                if (has_tensor(p + "rope_freqs.weight")) {
                    read_tensor_f32(p + "rope_freqs.weight", L.rope_freqs);
                } else if (has_tensor("rope_freqs.weight") && !L.is_sliding && cfg.kind == CpuArchKind::Gemma4MoE) {
                    read_tensor_f32("rope_freqs.weight", L.rope_freqs);
                }
                // Precompute RoPE inverse frequencies once at load time (eliminates thousands of std::pow/tok!)
                {
                    const float rope_theta = (L.is_sliding && cfg.kind == CpuArchKind::Gemma4MoE)
                                           ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
                    const int rot_dim = (L.is_sliding && cfg.kind == CpuArchKind::Gemma4MoE) ? L.head_dim : cfg.n_rot;
                    const float* rfreqs = L.rope_freqs.empty() ? nullptr : L.rope_freqs.data();
                    const int rd = (rfreqs != nullptr) ? L.head_dim : std::min(L.head_dim, rot_dim > 0 ? rot_dim : L.head_dim);
                    const int half = rd >> 1;
                    L.rope_inv_freq.resize((size_t)half);
                    for (int d = 0; d < half; ++d) {
                        float inv_f = std::pow(rope_theta, -2.0f * (float)d / (float)rd);
                        if (rfreqs) {
                            float rf = rfreqs[d];
                            if (!std::isfinite(rf) || rf <= 0.0f || rf > 1e8f) {
                                L.rope_inv_freq[d] = 0.0f;
                                continue;
                            }
                            inv_f /= rf;
                        }
                        L.rope_inv_freq[d] = inv_f;
                    }
                }
            }

            // Gemma 4 layer output scale & Per-Layer Embeddings (PLE)
            if (has_tensor(p + "layer_output_scale.weight")) {
                std::vector<float> los;
                if (read_tensor_f32(p + "layer_output_scale.weight", los) && !los.empty())
                    L.layer_output_scale = los[0];
            }
            if (has_ple) {
                L.w_ple_inp_gate = make_mat_view(p + "inp_gate.weight");
                L.w_ple_proj     = make_mat_view(p + "proj.weight");
                read_tensor_f32(p + "post_norm.weight", L.ple_post_norm);
                maybe_repack(L.w_ple_inp_gate);
                maybe_repack(L.w_ple_proj);
            }

            // FFN / MoE weights
            L.w_router = make_mat_view(p + "ffn_gate_inp.weight");
            if (cfg.n_expert <= 0 && L.w_router.valid() && L.w_router.N > 1) {
                cfg.n_expert = L.w_router.N;
            }
            L.is_moe = (il >= cfg.leading_dense_block_count) && L.w_router.valid() && (cfg.n_expert > 1);
            if (L.is_moe) {
                if (!read_tensor_f32(p + "exp_probs_b.bias", L.exp_probs_b)) {
                    read_tensor_f32(p + "ffn_exp_probs_b.bias", L.exp_probs_b);
                }
            }

            if (cfg.kind == CpuArchKind::Gemma4MoE) {
                read_tensor_f32(p + "ffn_norm.weight", L.ffn_norm);
                read_tensor_f32(p + "post_ffw_norm.weight", L.ffn_post_norm);
                L.w_sh_gate = make_mat_view(p + "ffn_gate.weight");
                L.w_sh_up   = make_mat_view(p + "ffn_up.weight");
                L.w_sh_down = make_mat_view(p + "ffn_down.weight");
                L.has_shared_expert = L.w_sh_gate.valid() && L.w_sh_up.valid() && L.w_sh_down.valid();
                maybe_repack(L.w_sh_gate); maybe_repack(L.w_sh_up); maybe_repack(L.w_sh_down);

                if (L.is_moe) {
                    read_tensor_f32(p + "ffn_gate_inp.scale", L.router_input_scale);
                    read_tensor_f32(p + "pre_ffw_norm_2.weight", L.ffn_pre_norm_2);
                    read_tensor_f32(p + "post_ffw_norm_1.weight", L.ffn_post_norm_1);
                    read_tensor_f32(p + "post_ffw_norm_2.weight", L.ffn_post_norm_2);
                    if (has_tensor(p + "ffn_down_exps.scale"))
                        read_tensor_f32(p + "ffn_down_exps.scale", L.down_exps_scale);
                }
            } else {
                // Qwen3.5 / Qwen3 shared expert (MoE) OR dense FFN (`ffn_gate/up/down.weight` for dense draft models!)
                L.w_sh_gate = make_mat_view(p + "ffn_gate_shexp.weight");
                L.w_sh_up   = make_mat_view(p + "ffn_up_shexp.weight");
                L.w_sh_down = make_mat_view(p + "ffn_down_shexp.weight");
                if (!L.w_sh_gate.valid() && !L.is_moe) {
                    L.w_sh_gate = make_mat_view(p + "ffn_gate.weight");
                    L.w_sh_up   = make_mat_view(p + "ffn_up.weight");
                    L.w_sh_down = make_mat_view(p + "ffn_down.weight");
                }
                L.has_shared_expert = L.w_sh_gate.valid() && L.w_sh_up.valid() && L.w_sh_down.valid();
                maybe_repack(L.w_sh_gate); maybe_repack(L.w_sh_up); maybe_repack(L.w_sh_down);
                if (has_tensor(p + "ffn_gate_inp_shexp.weight"))
                    read_tensor_f32(p + "ffn_gate_inp_shexp.weight", L.sh_gate_inp);
            }

            if (L.is_moe) {
                if (has_tensor(p + "ffn_exps.packed")) {
                    // Coachwhip interleaved layout: [gate | up | down] contiguous per expert
                    const auto& loc = tensors_.at(p + "ffn_exps.packed");
                    L.is_coachwhip_packed = true;
                    L.exps_packed_base = tensor_ptr(loc);
                    L.gate_type = cw_gate_dt.count(il) ? cw_gate_dt[il] : GGML_Q4_K;
                    L.up_type   = cw_up_dt.count(il)   ? cw_up_dt[il]   : GGML_Q4_K;
                    L.down_type = cw_down_dt.count(il) ? cw_down_dt[il] : GGML_Q5_K;
                    L.gate_rb   = quant_row_bytes(L.gate_type, cfg.n_embd);
                    L.up_rb     = quant_row_bytes(L.up_type,   cfg.n_embd);
                    L.down_rb   = quant_row_bytes(L.down_type, cfg.n_ff_exp);
                    L.gate_exp_bytes = L.gate_rb * (size_t)cfg.n_ff_exp;
                    L.up_exp_bytes   = L.up_rb   * (size_t)cfg.n_ff_exp;
                    L.down_exp_bytes = L.down_rb * (size_t)cfg.n_embd;
                    L.packed_exp_stride = cw_exp_stride.count(il)
                        ? cw_exp_stride[il]
                        : (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes);
                } else if (has_tensor(p + "ffn_gate_up_exps.weight")) {
                    // Gemma 4 fused gate_up layout: [H, 2*n_ff_exp, n_expert]
                    const auto& gu = tensors_.at(p + "ffn_gate_up_exps.weight");
                    const auto& dn = tensors_.at(p + "ffn_down_exps.weight");
                    L.has_fused_gate_up = true;
                    L.exps_packed_base  = tensor_ptr(gu);
                    L.exps_down_base    = tensor_ptr(dn);
                    L.gate_type = L.up_type = gu.ggml_type;
                    L.down_type = dn.ggml_type;
                    L.gate_rb = L.up_rb = quant_row_bytes(gu.ggml_type, cfg.n_embd);
                    L.down_rb = quant_row_bytes(dn.ggml_type, cfg.n_ff_exp);
                    L.gate_exp_bytes = L.up_exp_bytes = L.gate_rb * (size_t)cfg.n_ff_exp;
                    L.down_exp_bytes = L.down_rb * (size_t)cfg.n_embd;
                    L.packed_exp_stride = L.gate_exp_bytes * 2ULL;
                } else if (has_tensor(p + "ffn_gate.0.weight") && has_tensor(p + "ffn_up.0.weight") && has_tensor(p + "ffn_down.0.weight")) {
                    // Split per-expert tensors (e.g. Mixtral `blk.L.ffn_gate.0.weight` ... `ffn_down.{E-1}.weight`)
                    const auto& g0 = tensors_.at(p + "ffn_gate.0.weight");
                    const auto& u0 = tensors_.at(p + "ffn_up.0.weight");
                    const auto& d0 = tensors_.at(p + "ffn_down.0.weight");
                    if (cfg.n_ff_exp <= 0 && g0.dims.size() >= 2) cfg.n_ff_exp = (int)g0.dims[1];
                    L.has_split_exps = true;
                    L.gate_type = g0.ggml_type;
                    L.up_type   = u0.ggml_type;
                    L.down_type = d0.ggml_type;
                    L.gate_rb   = quant_row_bytes(L.gate_type, cfg.n_embd);
                    L.up_rb     = quant_row_bytes(L.up_type,   cfg.n_embd);
                    L.down_rb   = quant_row_bytes(L.down_type, cfg.n_ff_exp);
                    L.gate_exp_bytes = L.gate_rb * (size_t)cfg.n_ff_exp;
                    L.up_exp_bytes   = L.up_rb   * (size_t)cfg.n_ff_exp;
                    L.down_exp_bytes = L.down_rb * (size_t)cfg.n_embd;
                    L.split_exps_gate.resize((size_t)cfg.n_expert, nullptr);
                    L.split_exps_up.resize((size_t)cfg.n_expert, nullptr);
                    L.split_exps_down.resize((size_t)cfg.n_expert, nullptr);
                    for (int e = 0; e < cfg.n_expert; ++e) {
                        const std::string es = std::to_string(e) + ".weight";
                        auto itge = tensors_.find(p + "ffn_gate." + es);
                        auto itue = tensors_.find(p + "ffn_up." + es);
                        auto itde = tensors_.find(p + "ffn_down." + es);
                        if (itge == tensors_.end() || itue == tensors_.end() || itde == tensors_.end()) {
                            std::fprintf(stderr, "[OROCHI-CPU ERR] Missing split expert %d on blk.%d\n", e, il);
                            close_shards();
                            return false;
                        }
                        L.split_exps_gate[(size_t)e] = tensor_ptr(itge->second);
                        L.split_exps_up[(size_t)e]   = tensor_ptr(itue->second);
                        L.split_exps_down[(size_t)e] = tensor_ptr(itde->second);
                    }
                } else {
                    // Standard GGML split expert tensors
                    auto itg = tensors_.find(p + "ffn_gate_exps.weight");
                    auto itu = tensors_.find(p + "ffn_up_exps.weight");
                    auto itd = tensors_.find(p + "ffn_down_exps.weight");
                    if (itg == tensors_.end() || itu == tensors_.end() || itd == tensors_.end()) {
                        std::fprintf(stderr, "[OROCHI-CPU ERR] Missing routed expert tensors on blk.%d\n", il);
                        close_shards();
                        return false;
                    }
                    if (cfg.n_ff_exp <= 0 && itg->second.dims.size() >= 2) cfg.n_ff_exp = (int)itg->second.dims[1];
                    L.exps_gate_base = tensor_ptr(itg->second);
                    L.exps_up_base   = tensor_ptr(itu->second);
                    L.exps_down_base = tensor_ptr(itd->second);
                    L.gate_type = itg->second.ggml_type;
                    L.up_type   = itu->second.ggml_type;
                    L.down_type = itd->second.ggml_type;
                    L.gate_rb   = quant_row_bytes(L.gate_type, cfg.n_embd);
                    L.up_rb     = quant_row_bytes(L.up_type,   cfg.n_embd);
                    L.down_rb   = quant_row_bytes(L.down_type, cfg.n_ff_exp);
                    L.gate_exp_bytes = L.gate_rb * (size_t)cfg.n_ff_exp;
                    L.up_exp_bytes   = L.up_rb   * (size_t)cfg.n_ff_exp;
                    L.down_exp_bytes = L.down_rb * (size_t)cfg.n_embd;
                }
            }
        }

        // Allocate DeltaNet recurrent states if any linear layers exist (plus pre-allocated snapshot!)
        if (n_lin_layers > 0) {
            const int kd = cfg.ssm_state_size;
            const int nv = cfg.ssm_time_step_rank;
            const int vd = (nv > 0) ? (cfg.ssm_inner_size / nv) : 128;
            lin_c = 2 * cfg.ssm_group_count * kd + nv * vd;
            dn_ssm_state.assign((size_t)n_lin_layers * nv * kd * vd, 0.0f);
            dn_conv_state.assign((size_t)n_lin_layers * lin_c * cfg.ssm_conv_kernel, 0.0f);
            auto_base_snap.ssm_state.assign(dn_ssm_state.size(), 0.0f);
            auto_base_snap.conv_state.assign(dn_conv_state.size(), 0.0f);
            auto_base_snap.pos = 0;
        }

        reset_state();
        loaded = true;
        if (rt_cfg.profile_enabled) {
            profile_enabled = true;
        }
        profile.reset();

        // Optional universal load-time CPU weight repacking (from CpuRuntimeConfig::pack_policy)
        CpuPackPolicy pack_pol = rt_cfg.pack_policy;
        if (pack_pol != CpuPackPolicy::NONE) {
            std::vector<MmapRange> mmaps;
            mmaps.reserve(shard_mmaps_.size());
            for (size_t i = 0; i < shard_mmaps_.size(); ++i) {
                if (shard_mmaps_[i]) mmaps.push_back({ shard_mmaps_[i], shard_sizes_[i] });
            }
            CpuPackConfig pcfg;
            pcfg.policy = pack_pol;
            pcfg.n_threads = nt;
            weight_packer.pack_engine(*this, pcfg, mmaps);
            weight_packer.print_summary("OROCHI-CPU PACK");
        }

        // Optional dual-socket NUMA-local first-touch weight materialization (eliminates cross-socket
        // xGMI reads + minor page-fault contention; 0 bytes overhead on single-socket / macOS / low RAM).
        numa_arena.clear();
        size_t total_shard_bytes = static_cast<size_t>(total_model_bytes());
        const size_t saved_pack_bytes = static_cast<size_t>(weight_packer.stats().saved_bytes);
        const size_t live_model_bytes = (total_shard_bytes > saved_pack_bytes)
                                      ? (total_shard_bytes - saved_pack_bytes) : total_shard_bytes;
        if (NumaWeightArena::should_enable(pool, live_model_bytes, rt_cfg.numa_local.c_str())) {
            const auto t_numa0 = std::chrono::steady_clock::now();
            std::vector<NumaRowSplitTask> row_tasks;
            std::vector<NumaExpertBankTask> exp_tasks;
            std::vector<std::pair<const uint8_t*, size_t>> copied_file_spans;
            std::vector<size_t> fused_to_split_layers;
            auto add_mv = [&](MatrixView& mv) {
                if (mv.valid() && !mv.repacked && mv.raw) {
                    const size_t rb = (mv.row_stride > 0) ? mv.row_stride : quant_row_bytes(mv.ggml_type, mv.K);
                    if (rb > 0) {
                        copied_file_spans.emplace_back(mv.raw, static_cast<size_t>(mv.N) * rb);
                        row_tasks.push_back(NumaRowSplitTask{mv.raw, mv.N, rb, &mv.raw});
                    }
                }
            };
            for (size_t li = 0; li < layers.size(); ++li) {
                auto& L = layers[li];
                if (L.has_hc) {
                    add_mv(L.hc_attn.w_down_inject); add_mv(L.hc_attn.w_up);
                    add_mv(L.hc_ffn.w_down_inject);  add_mv(L.hc_ffn.w_up);
                }
                add_mv(L.w_q); add_mv(L.w_k); add_mv(L.w_v); add_mv(L.w_o); add_mv(L.w_qkv_attn);
                add_mv(L.w_qkv); add_mv(L.w_z); add_mv(L.w_alpha); add_mv(L.w_beta); add_mv(L.w_ssm_out);
                add_mv(L.w_router);
                add_mv(L.w_sh_gate); add_mv(L.w_sh_up); add_mv(L.w_sh_down);
                add_mv(L.w_ple_inp_gate); add_mv(L.w_ple_proj);
                if (L.is_moe && !L.is_coachwhip_packed && !L.has_split_exps && cfg.n_expert > 0) {
                    if (L.has_fused_gate_up) {
                        if (L.exps_packed_base && L.gate_rb > 0 && L.up_rb > 0) {
                            copied_file_spans.emplace_back(L.exps_packed_base,
                                                           static_cast<size_t>(cfg.n_expert) * L.packed_exp_stride);
                            exp_tasks.push_back(NumaExpertBankTask{
                                L.exps_packed_base, cfg.n_expert, cfg.n_ff_exp, L.gate_rb, L.packed_exp_stride,
                                &L.exps_gate_base, &L.gate_exp_bytes, true});
                            exp_tasks.push_back(NumaExpertBankTask{
                                L.exps_packed_base + L.gate_exp_bytes, cfg.n_expert, cfg.n_ff_exp, L.up_rb, L.packed_exp_stride,
                                &L.exps_up_base, &L.up_exp_bytes, true});
                            fused_to_split_layers.push_back(li);
                        }
                    } else {
                        if (L.exps_gate_base && L.gate_rb > 0) {
                            copied_file_spans.emplace_back(L.exps_gate_base,
                                                           static_cast<size_t>(cfg.n_expert) * L.gate_exp_bytes);
                            exp_tasks.push_back(NumaExpertBankTask{
                                L.exps_gate_base, cfg.n_expert, cfg.n_ff_exp, L.gate_rb, L.gate_exp_bytes,
                                &L.exps_gate_base, &L.gate_exp_bytes, false});
                        }
                        if (L.exps_up_base && L.up_rb > 0) {
                            copied_file_spans.emplace_back(L.exps_up_base,
                                                           static_cast<size_t>(cfg.n_expert) * L.up_exp_bytes);
                            exp_tasks.push_back(NumaExpertBankTask{
                                L.exps_up_base, cfg.n_expert, cfg.n_ff_exp, L.up_rb, L.up_exp_bytes,
                                &L.exps_up_base, &L.up_exp_bytes, false});
                        }
                    }
                    if (L.exps_down_base && L.down_rb > 0) {
                        copied_file_spans.emplace_back(L.exps_down_base,
                                                       static_cast<size_t>(cfg.n_expert) * L.down_exp_bytes);
                        exp_tasks.push_back(NumaExpertBankTask{
                            L.exps_down_base, cfg.n_expert, cfg.n_embd, L.down_rb, L.down_exp_bytes,
                            &L.exps_down_base, &L.down_exp_bytes, false});
                    }
                }
            }
            if (has_ple) add_mv(w_ple_model_proj);
            if (qwen4_final_hc_.valid()) {
                add_mv(qwen4_final_hc_.w_down_inject);
                add_mv(qwen4_final_hc_.w_up);
            }
            if (qwen4_ple_.enabled) {
                add_mv(qwen4_ple_.w_key);
                add_mv(qwen4_ple_.w_val);
            }
            add_mv(lm_head);
            if (numa_arena.materialize_all(pool, row_tasks, exp_tasks)) {
                for (size_t li : fused_to_split_layers) {
                    layers[li].has_fused_gate_up = false;
                    layers[li].exps_packed_base  = nullptr;
                    layers[li].packed_exp_stride = 0;
                }
                // All packed dense views were copied into NUMA-local pages — release heap arena immediately!
                weight_packer.clear();
                // Evict replaced file-backed GGUF mmap pages so duplicate OS page cache never pressures RAM!
                std::vector<MmapRange> mmaps;
                mmaps.reserve(shard_mmaps_.size());
                for (size_t i = 0; i < shard_mmaps_.size(); ++i) {
                    if (shard_mmaps_[i]) mmaps.push_back({ shard_mmaps_[i], shard_sizes_[i] });
                }
                size_t evicted_file_bytes = 0;
                for (const auto& sp : copied_file_spans) {
                    evicted_file_bytes += madvise_evict_if_registered(sp.first, sp.second, mmaps);
                }
                const double numa_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_numa0).count();
                std::printf("[OROCHI-CPU NUMA] Materialized %.2f GiB NUMA-local (%zu VMA, evicted %.2f GiB file cache) in %.2fs\n",
                            static_cast<double>(numa_arena.total_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0),
                            numa_arena.region_count(),
                            static_cast<double>(evicted_file_bytes) / (1024.0 * 1024.0 * 1024.0),
                            numa_s);
            }
        }

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[OROCHI-CPU] Loaded %s (%s) in %.2fs | ISA=%s | %dL (%d DeltaNet, %d Attn) H=%d%s E=%d top-%d%s | max_ctx=%d threads=%d\n",
                    cfg.model_name.c_str(), cfg.arch.c_str(), load_s, cpu_isa_name(),
                    cfg.n_layer, n_lin_layers, cfg.n_layer - n_lin_layers,
                    cfg.n_embd,
                    (cfg.hc_count > 1 ? " HC=4" : ""),
                    cfg.n_expert, cfg.n_expert_used,
                    (qwen4_ple_.enabled ? " PLE=0B-RAM" : ""),
                    max_ctx, nt);
        std::fflush(stdout);
        return true;
    }

    // Optional in-memory LM-head compression for DRAFT models ONLY (target ALWAYS stays full Q6_K/original!).
    // Cuts Qwen3.5-0.8B lm_head from 208.6 MB (Q6_K) -> 143.0 MB (Q4_0) or 83.4 MB (Q2_K) in ~0.12s!
    bool compress_lm_head(uint32_t target_type) {
        if (!loaded || !lm_head.valid()) return false;
        if (target_type != GGML_Q4_0 && target_type != GGML_Q2_K) return false;
        const int K = lm_head.K;
        const int N = lm_head.N;
        if (target_type == GGML_Q4_0 && (K % 32) != 0) return false;
        if (target_type == GGML_Q2_K && (K % 256) != 0) return false;

        const size_t old_rb = lm_head.row_stride;
        const size_t new_rb = quant_row_bytes(target_type, K);
        if (new_rb == 0 || new_rb >= old_rb) return false;

        auto t0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> buf((size_t)N * new_rb);
        const uint8_t* src_base = lm_head.raw;
        const uint32_t src_type = lm_head.ggml_type;

        pool.run([&](int tid, int nt) {
            int r0 = (tid * N) / nt;
            int r1 = ((tid + 1) * N) / nt;
            std::vector<float> row_f32((size_t)K);
            for (int r = r0; r < r1; ++r) {
                dequant_row_any(src_base + (size_t)r * old_rb, src_type, K, row_f32.data());
                uint8_t* dst = buf.data() + (size_t)r * new_rb;
                if (target_type == GGML_Q4_0) quantize_row_q4_0(row_f32.data(), K, dst);
                else                          quantize_row_q2_k(row_f32.data(), K, dst);
            }
        });

        compressed_lm_head_ = std::move(buf);
        lm_head.raw = compressed_lm_head_.data();
        lm_head.ggml_type = target_type;
        lm_head.row_stride = new_rb;
        lm_head.repacked = nullptr;
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[OROCHI-CPU SPEC] Compressed draft lm_head (%dx%d) %.1f MB -> %.1f MB (%s) in %.2fs\n",
                    N, K, (double)((size_t)N * old_rb) / 1e6, (double)((size_t)N * new_rb) / 1e6,
                    (target_type == GGML_Q4_0 ? "Q4_0" : "Q2_K"), dt);
        std::fflush(stdout);
        return true;
    }

    // =========================================================================
    // State Management & Exact Speculative Checkpointing / Rollback
    // =========================================================================
    static inline void copy_f32_parallel(CpuPool& pool, float* dst, const float* src, size_t n) {
        if (n == 0) return;
        if (n < 65536 || pool.n_threads <= 1) {
            std::memcpy(dst, src, n * sizeof(float));
            return;
        }
        pool.run([&](int tid, int nt) {
            size_t i0 = (size_t)tid * n / (size_t)nt;
            size_t i1 = (size_t)(tid + 1) * n / (size_t)nt;
            if (i1 > i0) std::memcpy(dst + i0, src + i0, (i1 - i0) * sizeof(float));
        });
    }

    void init_qsa_state_vec(std::vector<Qwen4QsaState>& dst) const {
        dst.resize(qwen4_qsa_indexers_.size());
        for (size_t i = 0; i < qwen4_qsa_indexers_.size(); ++i) {
            if (qwen4_qsa_indexers_[i].enabled) {
                dst[i].init(qwen4_qsa_indexers_[i].compress_ratio, qwen4_qsa_indexers_[i].head_dim);
            } else {
                dst[i] = Qwen4QsaState{};
            }
        }
    }

    static void checkpoint_qsa_vec(const std::vector<Qwen4QsaState>& src,
                                   std::vector<Qwen4QsaCheckpoint>& dst) {
        dst.resize(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = src[i].checkpoint();
        }
    }

    void reset_state() {
        cur_pos = 0;
        if (!dn_ssm_state.empty())  std::fill(dn_ssm_state.begin(), dn_ssm_state.end(), 0.0f);
        if (!dn_conv_state.empty()) std::fill(dn_conv_state.begin(), dn_conv_state.end(), 0.0f);
        for (auto& kvc : kv_layers) {
            kvc.reset();
        }
        if (n_lin_layers > 0) {
            if (auto_base_snap.ssm_state.size() != dn_ssm_state.size())   auto_base_snap.ssm_state.resize(dn_ssm_state.size());
            if (auto_base_snap.conv_state.size() != dn_conv_state.size()) auto_base_snap.conv_state.resize(dn_conv_state.size());
            std::fill(auto_base_snap.ssm_state.begin(), auto_base_snap.ssm_state.end(), 0.0f);
            std::fill(auto_base_snap.conv_state.begin(), auto_base_snap.conv_state.end(), 0.0f);
            auto_base_snap.pos = 0;
        } else {
            auto_base_snap.pos = 0;
        }
        if (qwen4_ple_.enabled) {
            auto_base_snap.cur_ple_state  = qwen4_ple_.make_fresh_state();
            auto_base_snap.base_ple_state = auto_base_snap.cur_ple_state;
        } else {
            auto_base_snap.cur_ple_state  = Qwen4PleState{};
            auto_base_snap.base_ple_state = Qwen4PleState{};
        }
        if (has_qsa_indexers_) {
            init_qsa_state_vec(auto_base_snap.cur_qsa_states);
            checkpoint_qsa_vec(auto_base_snap.cur_qsa_states, auto_base_snap.base_qsa_ckpts);
        } else {
            auto_base_snap.cur_qsa_states.clear();
            auto_base_snap.base_qsa_ckpts.clear();
        }
        auto_base_snap.turn_ckpts.clear();
        dn_replay_len = 0;
        dn_save_pending = false;
        aux_pos0_ = 0;
        aux_n_tokens_ = 0;
        aux_n_embd_ = 0;
        scratch.rope_cache_pos0 = -1;
    }

    RecurrentSnapshot save_recurrent_state() const {
        RecurrentSnapshot s;
        s.pos = cur_pos;
        s.ssm_state       = dn_ssm_state;
        s.conv_state      = dn_conv_state;
        s.cur_ple_state   = auto_base_snap.cur_ple_state;
        s.base_ple_state  = auto_base_snap.cur_ple_state;
        s.cur_qsa_states  = auto_base_snap.cur_qsa_states;
        checkpoint_qsa_vec(s.cur_qsa_states, s.base_qsa_ckpts);
        return s;
    }

    void restore_recurrent_state(const RecurrentSnapshot& snap) {
        if (!snap.valid()) return;
        cur_pos = snap.pos;
        for (auto& kvc : kv_layers) kvc.rollback_to(snap.pos);
        if (snap.ssm_state.size() == dn_ssm_state.size()) {
            copy_f32_parallel(pool, dn_ssm_state.data(), snap.ssm_state.data(), dn_ssm_state.size());
            if (auto_base_snap.ssm_state.size() != dn_ssm_state.size()) auto_base_snap.ssm_state.resize(dn_ssm_state.size());
            copy_f32_parallel(pool, auto_base_snap.ssm_state.data(), snap.ssm_state.data(), dn_ssm_state.size());
        }
        if (snap.conv_state.size() == dn_conv_state.size()) {
            std::memcpy(dn_conv_state.data(), snap.conv_state.data(), dn_conv_state.size() * sizeof(float));
            if (auto_base_snap.conv_state.size() != dn_conv_state.size()) auto_base_snap.conv_state.resize(dn_conv_state.size());
            std::memcpy(auto_base_snap.conv_state.data(), snap.conv_state.data(), dn_conv_state.size() * sizeof(float));
        }
        if (qwen4_ple_.enabled) {
            auto_base_snap.cur_ple_state  = snap.cur_ple_state;
            auto_base_snap.base_ple_state = snap.cur_ple_state;
        }
        if (has_qsa_indexers_) {
            auto_base_snap.cur_qsa_states = snap.cur_qsa_states;
            checkpoint_qsa_vec(auto_base_snap.cur_qsa_states, auto_base_snap.base_qsa_ckpts);
        }
        auto_base_snap.turn_ckpts.clear();
        auto_base_snap.pos = snap.pos;
        dn_replay_len = 0;
        dn_save_pending = false;
        aux_pos0_ = 0;
        aux_n_tokens_ = 0;
        aux_n_embd_ = 0;
        scratch.rope_cache_pos0 = -1;
    }

    // Checkpoint current state right before a speculative draft verification batch.
    // ZERO cold 60 MiB DRAM copy: if already checkpointed (e.g. via double-write rollback), returns in 0.00 ms!
    // Otherwise arms `dn_save_pending` so each head saves its 64 KiB S right before mutation while L2-hot!
    void checkpoint_state() {
        for (auto& kvc : kv_layers) kvc.checkpoint(cur_pos);
        if (has_recurrent_state()) {
            if (auto_base_snap.valid() && auto_base_snap.pos == cur_pos && dn_replay_len == 0) {
                return; // Already checkpointed at exact current state!
            }
            if (n_lin_layers > 0) {
                if (auto_base_snap.ssm_state.size() != dn_ssm_state.size())   auto_base_snap.ssm_state.resize(dn_ssm_state.size());
                if (auto_base_snap.conv_state.size() != dn_conv_state.size()) auto_base_snap.conv_state.resize(dn_conv_state.size());
                std::memcpy(auto_base_snap.conv_state.data(), dn_conv_state.data(), dn_conv_state.size() * sizeof(float));
                dn_save_pending = true;
            }
            if (qwen4_ple_.enabled) {
                auto_base_snap.base_ple_state = auto_base_snap.cur_ple_state;
            }
            if (has_qsa_indexers_) {
                checkpoint_qsa_vec(auto_base_snap.cur_qsa_states, auto_base_snap.base_qsa_ckpts);
            }
            auto_base_snap.pos = cur_pos;
            dn_replay_len = 0;
        }
    }

    // Alias matching SpeculativeDecoder TargetHooks
    void save_state() { checkpoint_state(); }

    // Parallel FP32 <-> FP16 state compression for compact Turn-Boundary Checkpoints (~1-2 ms for 30 MiB!)
    static void f32_to_fp16_parallel(CpuPool& pool, uint16_t* dst, const float* src, size_t n) {
        if (n == 0) return;
        if (pool.n_threads > 1 && n >= 65536) {
            pool.run([&](int tid, int nt) {
                const size_t i0 = (size_t)tid * n / (size_t)nt;
                const size_t i1 = (size_t)(tid + 1) * n / (size_t)nt;
                if (i1 > i0) kv_f32_to_fp16_vec(src + i0, (int)(i1 - i0), dst + i0);
            });
        } else {
            kv_f32_to_fp16_vec(src, (int)n, dst);
        }
    }

    static void fp16_to_f32_parallel(CpuPool& pool, float* dst, const uint16_t* src, size_t n) {
        if (n == 0) return;
        auto convert_range = [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) dst[i] = fp16_to_f32_simd(src[i]);
        };
        if (pool.n_threads > 1 && n >= 65536) {
            pool.run([&](int tid, int nt) {
                const size_t i0 = (size_t)tid * n / (size_t)nt;
                const size_t i1 = (size_t)(tid + 1) * n / (size_t)nt;
                convert_range(i0, i1);
            });
        } else {
            convert_range(0, n);
        }
    }

    // Save a compact FP16 turn-boundary checkpoint at `cur_pos` into the per-slot ring (max 4 entries).
    // Lazy-allocated ONLY on recurrent/hybrid models; reuses oldest buffer in steady state (0 malloc churn!).
    void save_turn_checkpoint() {
        if (!has_recurrent_state() || cur_pos <= 0) return;
        auto& ring = auto_base_snap.turn_ckpts;
        // Drop any checkpoints strictly ahead of or equal to cur_pos (keep strict ascending pos order)
        while (!ring.empty() && ring.back().pos >= cur_pos) {
            ring.pop_back();
        }
        // Avoid duplicating back-to-back checkpoints within 12 tokens unless ring is empty
        if (!ring.empty() && (cur_pos - ring.back().pos) < 12) {
            return;
        }
        TurnBoundaryCheckpoint* slot = nullptr;
        if (ring.size() < RecurrentSnapshot::MAX_TURN_CHECKPOINTS) {
            ring.emplace_back();
            slot = &ring.back();
        } else {
            // Rotate oldest entry to back and reuse its heap buffers (zero malloc/free churn!)
            std::rotate(ring.begin(), ring.begin() + 1, ring.end());
            slot = &ring.back();
        }
        slot->pos = cur_pos;
        if (n_lin_layers > 0) {
            slot->ssm_state_f16.resize(dn_ssm_state.size());
            f32_to_fp16_parallel(pool, slot->ssm_state_f16.data(), dn_ssm_state.data(), dn_ssm_state.size());
            slot->conv_state = dn_conv_state;
        } else {
            slot->ssm_state_f16.clear();
            slot->conv_state.clear();
        }
        if (qwen4_ple_.enabled) {
            slot->ple_state = auto_base_snap.cur_ple_state;
        } else {
            slot->ple_state = Qwen4PleState{};
        }
        if (has_qsa_indexers_) {
            checkpoint_qsa_vec(auto_base_snap.cur_qsa_states, slot->qsa_ckpts);
        } else {
            slot->qsa_ckpts.clear();
        }
    }

    size_t turn_checkpoint_count() const {
        return auto_base_snap.turn_ckpts.size();
    }

    // Returns the highest position <= `target_pos` that `rollback_to()` can restore cleanly
    // (0 if no checkpoint <= target_pos exists).
    //   - Fast path (non-recurrent or inside active FP32 replay window): returns `target_pos` exact!
    //   - Fallback path (hybrid recurrent models across earlier turns): returns highest FP16 turn checkpoint <= target_pos!
    int find_best_rollback_pos(int target_pos) const {
        if (target_pos <= 0) return 0;
        if (target_pos >= cur_pos) return cur_pos;
        if (!has_recurrent_state()) return target_pos;
        if (auto_base_snap.valid() &&
            target_pos >= auto_base_snap.pos &&
            (target_pos - auto_base_snap.pos) <= (int)dn_replay_len) {
            return target_pos;
        }
        const auto& ring = auto_base_snap.turn_ckpts;
        for (size_t i = ring.size(); i > 0; --i) {
            const auto& cp = ring[i - 1];
            if (cp.valid() && cp.pos > 0 && cp.pos <= target_pos) {
                return cp.pos;
            }
        }
        return 0;
    }

    // Returns true if rollback_to(pos) can restore KV + DeltaNet/PLE/QSA state to exact `pos` without full reset.
    bool can_rollback_to(int pos) const {
        if (pos < 0 || pos > cur_pos) return false;
        if (pos == 0 || pos == cur_pos) return true;
        return find_best_rollback_pos(pos) == pos;
    }

    // Exact lossless rollback to position `pos` (meaning KV/recurrent state reflects tokens [0..pos-1],
    // and the next token to be fed will be at index `pos`!).
    // Uses FUSED HEAD-LOCAL L2 REPLAY + DOUBLE-WRITE CHECKPOINT:
    //   1. Single parallel pass computes conv1d for all n_replay steps across all linear layers.
    //   2. Single parallel pass over all (n_lin * nv) heads loads 64 KiB S_base -> S ONCE,
    //      replays all n_replay steps while S stays 100% L2-hot, and double-writes final S -> S_base!
    //   3. Next step's `save_state()` is then a 0.00 ms no-op! (0-ULP bit-exact!)
    void rollback_to(int pos) {
        const auto tr0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (pos < 0) pos = 0;
        if (pos == 0) { reset_state(); return; }
        if (pos >= cur_pos) { cur_pos = pos; return; }

        for (auto& kvc : kv_layers) kvc.rollback_to(pos);
        scratch.rope_cache_pos0 = -1;

        if (has_recurrent_state()) {
            if (auto_base_snap.valid() && pos >= auto_base_snap.pos &&
                (pos - auto_base_snap.pos) <= (int)dn_replay_len) {
                const int n_replay = pos - auto_base_snap.pos;
                if (n_lin_layers > 0) {
                    std::memcpy(dn_conv_state.data(), auto_base_snap.conv_state.data(), dn_conv_state.size() * sizeof(float));
                }

                // O(1) bit-exact PLE & QSA rollback
                if (n_replay == 0) {
                    if (qwen4_ple_.enabled) {
                        auto_base_snap.cur_ple_state = auto_base_snap.base_ple_state;
                    }
                    if (has_qsa_indexers_) {
                        for (size_t qi = 0; qi < qwen4_qsa_indexers_.size(); ++qi) {
                            if (qwen4_qsa_indexers_[qi].enabled && qi < auto_base_snap.base_qsa_ckpts.size() &&
                                qi < auto_base_snap.cur_qsa_states.size()) {
                                auto_base_snap.cur_qsa_states[qi].rollback_to(
                                    auto_base_snap.base_qsa_ckpts[qi], qwen4_qsa_indexers_[qi].head_dim);
                            }
                        }
                    }
                } else {
                    const auto& step_end = dn_replay_log[(size_t)(n_replay - 1)];
                    if (qwen4_ple_.enabled) {
                        auto_base_snap.cur_ple_state  = step_end.ple_after_step;
                        auto_base_snap.base_ple_state = auto_base_snap.cur_ple_state;
                    }
                    if (has_qsa_indexers_) {
                        for (size_t qi = 0; qi < qwen4_qsa_indexers_.size(); ++qi) {
                            if (qwen4_qsa_indexers_[qi].enabled && qi < step_end.qsa_after_step.size() &&
                                qi < auto_base_snap.cur_qsa_states.size()) {
                                auto_base_snap.cur_qsa_states[qi].rollback_to(
                                    step_end.qsa_after_step[qi], qwen4_qsa_indexers_[qi].head_dim);
                            }
                        }
                        checkpoint_qsa_vec(auto_base_snap.cur_qsa_states, auto_base_snap.base_qsa_ckpts);
                    }
                }

                if (n_lin_layers == 0) {
                    auto_base_snap.pos = pos;
                    dn_replay_len = 0;
                    dn_save_pending = false;
                } else if (n_replay == 0) {
                    if (!dn_save_pending) {
                        copy_f32_parallel(pool, dn_ssm_state.data(), auto_base_snap.ssm_state.data(), dn_ssm_state.size());
                    }
                    dn_replay_len = 0;
                    dn_save_pending = false;
                } else {
                    const int kd = cfg.ssm_state_size;
                    const int nk = cfg.ssm_group_count;
                    const int nv = cfg.ssm_time_step_rank;
                    const int vd = (nv > 0) ? (cfg.ssm_inner_size / nv) : 128;
                    const int ck = cfg.ssm_conv_kernel;
                    const int k_base = nk * kd;
                    const int v_base = k_base * 2;
                    const size_t step_conv_stride = (size_t)n_lin_layers * (size_t)lin_c;
                    if (dn_replay_conv_scratch.size() < (size_t)n_replay * step_conv_stride) {
                        dn_replay_conv_scratch.resize((size_t)n_replay * step_conv_stride);
                    }

                    // Pass 1: Parallel conv1d + SiLU across all linear layers for all n_replay steps (1 barrier!)
                    pool.run([&](int tid, int nt) {
                        const int total_lc = n_lin_layers * lin_c;
                        const int i0 = (tid * total_lc) / nt;
                        const int i1 = ((tid + 1) * total_lc) / nt;
                        for (int idx = i0; idx < i1; ++idx) {
                            const int li = idx / lin_c;
                            const int c  = idx - li * lin_c;
                            const auto& L = layers[lin_layer_indices[li]];
                            float* sc = dn_conv_state.data() + ((size_t)li * lin_c + (size_t)c) * ck;
                            const float* w = L.conv_w.data() + (size_t)c * ck;
                            float s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
                            for (int s = 0; s < n_replay; ++s) {
                                s0 = s1; s1 = s2; s2 = s3;
                                s3 = dn_replay_log[s].qkv_all[(size_t)li * lin_c + c];
                                float acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + s3 * w[3];
                                dn_replay_conv_scratch[(size_t)s * step_conv_stride + (size_t)li * lin_c + c] = act_silu(acc);
                            }
                            sc[0] = s0; sc[1] = s1; sc[2] = s2; sc[3] = s3;
                        }
                    });

                    // Pass 2: ZERO-COPY in-place head-local L2 replay on S_base + O(1) vector swap!
                    // Eliminates 2x 60 MiB memcpy RFO overhead (cuts rollback from 6.5 ms -> ~2.5 ms!)
                    const int total_heads = n_lin_layers * nv;
                    const size_t head_elems = (size_t)kd * (size_t)vd;
                    pool.run([&](int tid, int nt) {
                        const int h0 = (tid * total_heads) / nt;
                        const int h1 = ((tid + 1) * total_heads) / nt;
                        float kn_stk[256], v_pred_stk[256], delta_stk[256];
                        std::vector<float> kn_d, vp_d, dl_d;
                        float* kn = kn_stk, *v_pred = v_pred_stk, *delta = delta_stk;
                        if (kd > 256 || vd > 256) {
                            kn_d.resize(kd); vp_d.resize(vd); dl_d.resize(vd);
                            kn = kn_d.data(); v_pred = vp_d.data(); delta = dl_d.data();
                        }
                        for (int hi = h0; hi < h1; ++hi) {
                            const int li = hi / nv;
                            const int hv = hi - li * nv;
                            const int hk = hv % nk;
                            const auto& L = layers[lin_layer_indices[li]];
                            float* S = auto_base_snap.ssm_state.data() + (size_t)hi * head_elems;
                            const float sa  = L.ssm_a[hv];
                            const float dtb = L.ssm_dt_bias[hv];
                            for (int s = 0; s < n_replay; ++s) {
                                const auto& rep = dn_replay_log[s];
                                const float a_val = rep.alpha_all[(size_t)li * nv + hv];
                                const float b_val = rep.beta_all[(size_t)li * nv + hv];
                                float x_sp = a_val + dtb;
                                float sp   = (x_sp > 20.0f) ? x_sp : std::log(1.0f + std::exp(x_sp));
                                float decay = std::exp(sp * sa);
                                float beta  = 1.0f / (1.0f + std::exp(-b_val));
                                const float* qc = dn_replay_conv_scratch.data() + (size_t)s * step_conv_stride + (size_t)li * lin_c;
                                const float* kv = qc + k_base + (size_t)hk * kd;
                                const float* vv = qc + v_base + (size_t)hv * vd;
                                float k2 = 0.0f;
                                for (int r = 0; r < kd; ++r) k2 += kv[r] * kv[r];
                                const float l2_eps = cfg.gdn_sigmoid_z ? 1e-6f : 1e-12f;
                                float ik = 1.0f / std::sqrt(k2 + l2_eps);
                                for (int r = 0; r < kd; ++r) kn[r] = kv[r] * ik;
                                deltanet_update_state_head(S, kd, vd, decay, beta, kn, vv, v_pred, delta);
                            }
                        }
                    });

                    // O(1) pointer swap: dn_ssm_state now holds exact replayed state at `pos`!
                    // Arm `dn_save_pending` so next forward lazily streams S -> S_base while L2-hot!
                    dn_ssm_state.swap(auto_base_snap.ssm_state);
                    std::memcpy(auto_base_snap.conv_state.data(), dn_conv_state.data(), dn_conv_state.size() * sizeof(float));
                    auto_base_snap.pos = pos;
                    dn_replay_len = 0;
                    dn_save_pending = true;
                }
                while (!auto_base_snap.turn_ckpts.empty() && auto_base_snap.turn_ckpts.back().pos > pos) {
                    auto_base_snap.turn_ckpts.pop_back();
                }
            } else {
                // Multi-Turn Fallback: restore from compact FP16 Turn-Boundary Checkpoint Ring!
                const TurnBoundaryCheckpoint* found_cp = nullptr;
                for (size_t i = auto_base_snap.turn_ckpts.size(); i > 0; --i) {
                    if (auto_base_snap.turn_ckpts[i - 1].pos == pos) {
                        found_cp = &auto_base_snap.turn_ckpts[i - 1];
                        break;
                    }
                }
                if (found_cp) {
                    if (n_lin_layers > 0 &&
                        found_cp->ssm_state_f16.size() == dn_ssm_state.size() &&
                        found_cp->conv_state.size() == dn_conv_state.size()) {
                        fp16_to_f32_parallel(pool, dn_ssm_state.data(), found_cp->ssm_state_f16.data(), dn_ssm_state.size());
                        std::memcpy(dn_conv_state.data(), found_cp->conv_state.data(), dn_conv_state.size() * sizeof(float));
                        if (auto_base_snap.ssm_state.size() != dn_ssm_state.size()) auto_base_snap.ssm_state.resize(dn_ssm_state.size());
                        if (auto_base_snap.conv_state.size() != dn_conv_state.size()) auto_base_snap.conv_state.resize(dn_conv_state.size());
                        std::memcpy(auto_base_snap.conv_state.data(), dn_conv_state.data(), dn_conv_state.size() * sizeof(float));
                    }
                    if (qwen4_ple_.enabled) {
                        auto_base_snap.cur_ple_state  = found_cp->ple_state;
                        auto_base_snap.base_ple_state = found_cp->ple_state;
                    }
                    if (has_qsa_indexers_) {
                        for (size_t qi = 0; qi < qwen4_qsa_indexers_.size(); ++qi) {
                            if (qwen4_qsa_indexers_[qi].enabled && qi < found_cp->qsa_ckpts.size() &&
                                qi < auto_base_snap.cur_qsa_states.size()) {
                                auto_base_snap.cur_qsa_states[qi].rollback_to(
                                    found_cp->qsa_ckpts[qi], qwen4_qsa_indexers_[qi].head_dim);
                            }
                        }
                        checkpoint_qsa_vec(auto_base_snap.cur_qsa_states, auto_base_snap.base_qsa_ckpts);
                    }
                    auto_base_snap.pos = pos;
                    dn_replay_len = 0;
                    dn_save_pending = (n_lin_layers > 0);
                    while (!auto_base_snap.turn_ckpts.empty() && auto_base_snap.turn_ckpts.back().pos > pos) {
                        auto_base_snap.turn_ckpts.pop_back();
                    }
                } else {
                    std::fprintf(stderr, "[OROCHI-CPU WARN] rollback_to(%d) precedes DeltaNet checkpoint (%d) — call checkpoint_state() or save_recurrent_state() before long speculative windows\n",
                                 pos, auto_base_snap.pos);
                }
            }
        }
        cur_pos = pos;
        if (profile_enabled) {
            profile.rollback_calls++;
            profile.rollback_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        }
    }

    // =========================================================================
    // Single-Token Forward (returns logits [n_vocab])
    // =========================================================================
    std::vector<float> forward_token(int token_id, int pos) {
        std::vector<std::vector<float>> batch_out;
        forward_batch_logits(&token_id, pos, 1, batch_out);
        return std::move(batch_out[0]);
    }

    // =========================================================================
    // Batched K-Token Forward (Prefill & Speculative K=4..8 Verification!)
    // Uses `cpu_moe_experts_batched` so each active expert is read ONCE across K tokens!
    // Pass `flat_logits_out == nullptr` on non-final prefill chunks to skip LM head!
    // =========================================================================
    bool forward_batch_logits(const int32_t* token_ids, int pos0, int K, float* flat_logits_out,
                              bool last_token_only = false) {
        if (!loaded || K <= 0 || !token_ids) return false;
        const auto tf_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int H = cfg.n_embd;
        const int hc_cnt = std::max(1, cfg.hc_count);
        const int HC = H * hc_cnt;

        const bool skip_replay_log = last_token_only && (K > 16);

        if (has_recurrent_state()) {
            if (skip_replay_log) {
                // Non-speculative cold prefill chunk: never rolled back mid-chunk, so skip the
                // 60 MiB S->S_base copy (dn_save_pending) and ~377 MB dn_replay_log recording!
                // Leave auto_base_snap invalidated so the next K<=16 / decode step checkpoints cleanly.
                auto_base_snap.pos = -1;
                dn_replay_len = 0;
                dn_save_pending = false;
            } else {
                bool already_at_pos0 = (auto_base_snap.valid() && auto_base_snap.pos == pos0 && dn_replay_len == 0);
                if (!already_at_pos0 &&
                    (K > 1 || !auto_base_snap.valid() || pos0 != auto_base_snap.pos + (int)dn_replay_len ||
                     dn_replay_len >= 16)) {
                    cur_pos = pos0;
                    checkpoint_state();
                }
            }
        }

        // 1. Token embeddings [K, HC] (replicated across hc_cnt streams when HC > 1)
        auto& h = scratch.h;
        h.resize((size_t)K * HC);
        for (int t = 0; t < K; ++t) {
            int tid = (token_ids[t] >= 0 && token_ids[t] < cfg.n_vocab) ? token_ids[t] : 0;
            float* dst = h.data() + (size_t)t * HC;
            dequant_row_any(tok_embd_ptr + (size_t)tid * tok_embd_rb, tok_embd_type, H, dst);
            if (cfg.embed_scale != 1.0f) {
                for (int i = 0; i < H; ++i) dst[i] *= cfg.embed_scale;
            }
            for (int c = 1; c < hc_cnt; ++c) {
                std::memcpy(dst + (size_t)c * H, dst, (size_t)H * sizeof(float));
            }
        }

        // 1b. Gemma 4 E2B/E4B Per-Layer Embeddings (PLE): precompute inp_per_layer[t, il, n_embd_per_layer]
        const int D_ple = cfg.n_embd_per_layer;
        if (has_ple && D_ple > 0) {
            const int ple_total = D_ple * cfg.n_layer;
            const float tok_sc = std::sqrt((float)D_ple) / std::sqrt(2.0f);
            const float proj_sc = 1.0f / std::sqrt(2.0f);
            const float proj_eps = cfg.rms_eps * (float)H; // folding 1/sqrt(H) into eps matches llama.cpp!

            auto& ple_inp  = scratch.ple_inp;  ple_inp.resize((size_t)K * ple_total);
            auto& ple_proj = scratch.ple_proj; ple_proj.resize((size_t)K * ple_total);
            auto& xq       = scratch.xq;       if ((int)xq.size() < K) xq.resize((size_t)K);
            auto& xq_ptrs  = scratch.xq_ptrs;  xq_ptrs.resize((size_t)K);
            auto& y_ptrs   = scratch.y_ptrs;   y_ptrs.resize((size_t)K);

            for (int t = 0; t < K; ++t) {
                int tid = (token_ids[t] >= 0 && token_ids[t] < cfg.n_vocab) ? token_ids[t] : 0;
                float* dst = ple_inp.data() + (size_t)t * ple_total;
                dequant_row_any(ple_tok_embd_ptr + (size_t)tid * ple_tok_embd_rb, ple_tok_embd_type, ple_total, dst);
                for (int i = 0; i < ple_total; ++i) dst[i] *= tok_sc;

                xq[t].prepare(h.data() + (size_t)t * H, H);
                xq_ptrs[t] = &xq[t];
                y_ptrs[t]  = ple_proj.data() + (size_t)t * ple_total;
            }
            cpu_gemm_batch(pool, w_ple_model_proj, xq_ptrs.data(), K, y_ptrs.data());
            for (int t = 0; t < K; ++t) {
                for (int il = 0; il < cfg.n_layer; ++il) {
                    float* pr = ple_proj.data() + ((size_t)t * cfg.n_layer + il) * D_ple;
                    float* pi = ple_inp.data()  + ((size_t)t * cfg.n_layer + il) * D_ple;
                    rmsnorm_f32(pr, ple_proj_norm.data(), D_ple, proj_eps, pr);
                    for (int d = 0; d < D_ple; ++d) pi[d] += pr[d] * proj_sc;
                }
            }
        }

        // Prepare replay entries for this K-token batch (reusing pre-allocated buffers — ZERO malloc!)
        const size_t replay_base = dn_replay_len;
        if (has_recurrent_state() && !skip_replay_log) {
            dn_replay_len = replay_base + (size_t)K;
            if (dn_replay_log.size() < dn_replay_len) dn_replay_log.resize(dn_replay_len);
            const int nv = cfg.ssm_time_step_rank;
            for (int t = 0; t < K; ++t) {
                auto& rep = dn_replay_log[replay_base + (size_t)t];
                if (n_lin_layers > 0) {
                    if (rep.qkv_all.size()   != (size_t)n_lin_layers * lin_c) rep.qkv_all.resize((size_t)n_lin_layers * lin_c);
                    if (rep.alpha_all.size() != (size_t)n_lin_layers * nv)    rep.alpha_all.resize((size_t)n_lin_layers * nv);
                    if (rep.beta_all.size()  != (size_t)n_lin_layers * nv)    rep.beta_all.resize((size_t)n_lin_layers * nv);
                }
            }
        }

        // Shared layer scratch buffers (zero heap churn after warmup!)
        auto& xn      = scratch.xn;      xn.resize((size_t)K * H);
        auto& sub     = scratch.sub;     sub.resize((size_t)K * H);
        auto& rlog    = scratch.rlog;    rlog.resize((size_t)K * std::max(1, cfg.n_expert));
        auto& xq      = scratch.xq;      if ((int)xq.size() < K) xq.resize((size_t)K);
        auto& xq_ptrs = scratch.xq_ptrs; xq_ptrs.resize((size_t)K);
        auto& y_ptrs  = scratch.y_ptrs;  y_ptrs.resize((size_t)K);
        if (hc_cnt > 1) {
            hc_inj_attn_.resize((size_t)K * (size_t)hc_cnt);
            hc_inj_ffn_.resize((size_t)K * (size_t)hc_cnt);
        }

        // 2. Transformer layers
        if (__builtin_expect(aux_tap_has_layers_, 0)) {
            const size_t need = (size_t)K * (size_t)H;
            for (auto& buf : aux_layer_bufs_) buf.resize(need);
        }
        for (int il = 0; il < cfg.n_layer; ++il) {
            const auto& L = layers[il];

            // Qwen4 blk.1 Engram PLE (zero-RAM pread_exact on Shard 2, batched SIMD ple_key/ple_value)
            if (qwen4_ple_.enabled && il == qwen4_ple_.layer_idx) {
                const auto t_ple0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (skip_replay_log) {
                    qwen4_ple_.forward_batch(pool, token_ids, K, h.data(),
                                             auto_base_snap.cur_ple_state, nullptr);
                } else {
                    ple_step_snaps_.resize((size_t)K);
                    qwen4_ple_.forward_batch(pool, token_ids, K, h.data(),
                                             auto_base_snap.cur_ple_state, ple_step_snaps_.data());
                    for (int t = 0; t < K; ++t) {
                        dn_replay_log[replay_base + (size_t)t].ple_after_step = std::move(ple_step_snaps_[(size_t)t]);
                    }
                }
                if (profile_enabled) {
                    profile.norm_other_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ple0).count();
                }
            }

            // Pre-Attention: 4-stream HC pre-mixer (with fused L1-hot ActQ8!) OR standard RMSNorm + ActQ8
            if (L.has_hc) {
                const auto t_hc0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                qwen4_hc_pre_batch(pool, L.hc_attn, h.data(), K, H, hc_cnt, cfg.hc_lowrank,
                                   cfg.rms_eps, xn.data(), hc_inj_attn_.data(), hc_scratch_,
                                   xq.data(), xq_ptrs.data());
                if (profile_enabled) {
                    profile.norm_other_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hc0).count();
                }
            } else if (should_parallel_tokens(K, H)) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < K; t += nt) {
                        rmsnorm_f32(h.data() + (size_t)t * H, L.attn_norm.data(), H, cfg.rms_eps, xn.data() + (size_t)t * H);
                        xq[t].prepare(xn.data() + (size_t)t * H, H);
                        xq_ptrs[t] = &xq[t];
                    }
                });
            } else {
                for (int t = 0; t < K; ++t) {
                    rmsnorm_f32(h.data() + (size_t)t * H, L.attn_norm.data(), H, cfg.rms_eps, xn.data() + (size_t)t * H);
                    xq[t].prepare(xn.data() + (size_t)t * H, H);
                    xq_ptrs[t] = &xq[t];
                }
            }

            // Capture pre-attention input [K, H] (after hc_pre / attn_norm) when requested by TrunkTapSpec
            if (__builtin_expect(aux_tap_has_layers_ && aux_spec_.capture_attn_input, 0)) {
                const int tap_i = (il < (int)aux_layer_slot_.size()) ? (int)aux_layer_slot_[(size_t)il] : -1;
                if (tap_i >= 0) {
                    std::memcpy(aux_layer_bufs_[(size_t)tap_i].data(), xn.data(), (size_t)K * (size_t)H * sizeof(float));
                }
            }

            // Attention or Gated DeltaNet
            if (L.is_deltanet) {
                run_deltanet_layer(L, K, xq_ptrs.data(), sub.data(), replay_base, !skip_replay_log);
            } else {
                run_attention_layer(L, pos0, K, xq_ptrs.data(), sub.data(), replay_base, !skip_replay_log);
            }

            // Residual after Attention + Feed-Forward / Sparse-MoE Block
            if (L.has_hc) {
                const auto t_hc1 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                qwen4_hc_post_batch(pool, sub.data(), hc_inj_attn_.data(), h.data(), K, H, hc_cnt);
                qwen4_hc_pre_batch(pool, L.hc_ffn, h.data(), K, H, hc_cnt, cfg.hc_lowrank,
                                   cfg.rms_eps, xn.data(), hc_inj_ffn_.data(), hc_scratch_,
                                   xq.data(), xq_ptrs.data());
                if (profile_enabled) {
                    profile.norm_other_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hc1).count();
                }
                run_qwen_moe_layer(L, K, h.data(), sub.data(), xn.data(), rlog.data(), xq, xq_ptrs, y_ptrs,
                                   /*max_experts_override=*/-1, /*fuse_attn_residual=*/false,
                                   /*skip_post_norm=*/true, /*skip_residual_add=*/true);
                const auto t_hc2 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                qwen4_hc_post_batch(pool, sub.data(), hc_inj_ffn_.data(), h.data(), K, H, hc_cnt);
                if (profile_enabled) {
                    profile.norm_other_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hc2).count();
                }
            } else if (cfg.kind == CpuArchKind::Gemma4MoE) {
                if (!L.post_attn_norm.empty()) {
                    if (should_parallel_tokens(K, H)) {
                        pool.run([&](int tid, int nt) {
                            for (int t = tid; t < K; t += nt) {
                                float* st = sub.data() + (size_t)t * H;
                                rmsnorm_f32(st, L.post_attn_norm.data(), H, cfg.rms_eps, st);
                                vec_add_inplace(h.data() + (size_t)t * H, st, H);
                            }
                        });
                    } else {
                        for (int t = 0; t < K; ++t) {
                            float* st = sub.data() + (size_t)t * H;
                            rmsnorm_f32(st, L.post_attn_norm.data(), H, cfg.rms_eps, st);
                            vec_add_inplace(h.data() + (size_t)t * H, st, H);
                        }
                    }
                } else {
                    vec_add_inplace(h.data(), sub.data(), K * H);
                }
                run_gemma4_ffn_layer(L, K, h.data(), sub.data(), xn.data(), rlog.data(), xq, xq_ptrs, y_ptrs);
            } else {
                // Fuse h += sub directly with post_attn_norm + ActQ8::prepare + sub zeroing (1 L1-hot pass!)
                run_qwen_moe_layer(L, K, h.data(), sub.data(), xn.data(), rlog.data(), xq, xq_ptrs, y_ptrs,
                                   /*max_experts_override=*/-1, /*fuse_attn_residual=*/true);
            }

            // Gemma 4 E2B/E4B Per-Layer Embedding (PLE) residual block
            if (has_ple && D_ple > 0 && L.w_ple_inp_gate.valid() && L.w_ple_proj.valid()) {
                auto& ple_gate = scratch.ple_gate; ple_gate.resize((size_t)K * D_ple);
                auto& ple_tmp  = scratch.ple_tmp;  ple_tmp.resize((size_t)K * H);
                auto& mq       = scratch.mq;       if ((int)mq.size() < K) mq.resize((size_t)K);
                auto& mq_ptrs  = scratch.mq_ptrs;  mq_ptrs.resize((size_t)K);
                for (int t = 0; t < K; ++t) {
                    xq[t].prepare(h.data() + (size_t)t * H, H);
                    xq_ptrs[t] = &xq[t];
                    y_ptrs[t]  = ple_gate.data() + (size_t)t * D_ple;
                }
                cpu_gemm_batch(pool, L.w_ple_inp_gate, xq_ptrs.data(), K, y_ptrs.data());
                for (int t = 0; t < K; ++t) {
                    float* g = ple_gate.data() + (size_t)t * D_ple;
                    const float* pi = scratch.ple_inp.data() + ((size_t)t * cfg.n_layer + il) * D_ple;
                    for (int d = 0; d < D_ple; ++d) g[d] = act_gelu_tanh(g[d]) * pi[d];
                    mq[t].prepare(g, D_ple);
                    mq_ptrs[t] = &mq[t];
                    y_ptrs[t]  = ple_tmp.data() + (size_t)t * H;
                }
                cpu_gemm_batch(pool, L.w_ple_proj, mq_ptrs.data(), K, y_ptrs.data());
                for (int t = 0; t < K; ++t) {
                    float* pt = ple_tmp.data() + (size_t)t * H;
                    if (!L.ple_post_norm.empty()) {
                        rmsnorm_f32(pt, L.ple_post_norm.data(), H, cfg.rms_eps, pt);
                    }
                    vec_add_inplace(h.data() + (size_t)t * H, pt, H);
                }
            }

            if (L.layer_output_scale != 1.0f) {
                const float sc = L.layer_output_scale;
                for (int i = 0; i < K * HC; ++i) h[i] *= sc;
            }
            if (__builtin_expect(aux_tap_has_layers_ && !aux_spec_.capture_attn_input, 0)) {
                const int tap_i = (il < (int)aux_layer_slot_.size()) ? (int)aux_layer_slot_[(size_t)il] : -1;
                if (tap_i >= 0) {
                    const float* tap_src = (hc_cnt > 1) ? xn.data() : h.data();
                    std::memcpy(aux_layer_bufs_[(size_t)tap_i].data(), tap_src, (size_t)K * (size_t)H * sizeof(float));
                }
            }
        }

        dn_save_pending = false;
        cur_pos = pos0 + K;
        const bool use_final_hc = (hc_cnt > 1 && qwen4_final_hc_.valid());
        if (__builtin_expect(!aux_spec_.empty(), 0)) {
            aux_pos0_     = pos0;
            aux_n_tokens_ = K;
            aux_n_embd_   = H;
            for (size_t ti = 0; ti < aux_layer_bufs_.size(); ++ti) {
                aux_layer_ptrs_[ti] = aux_layer_bufs_[ti].data();
            }
            if (aux_spec_.capture_final_normed || (use_final_hc && aux_spec_.capture_final_raw)) {
                aux_final_normed_.resize((size_t)K * (size_t)H);
                if (use_final_hc) {
                    qwen4_hc_pre_batch(pool, qwen4_final_hc_, h.data(), K, H, hc_cnt, cfg.hc_lowrank,
                                       cfg.rms_eps, aux_final_normed_.data(), nullptr, hc_scratch_);
                } else if (should_parallel_tokens(K, H)) {
                    pool.run([&](int tid, int nt) {
                        for (int t = tid; t < K; t += nt) {
                            rmsnorm_f32(h.data() + (size_t)t * H, out_norm.data(), H, cfg.rms_eps,
                                        aux_final_normed_.data() + (size_t)t * H);
                        }
                    });
                } else {
                    for (int t = 0; t < K; ++t) {
                        rmsnorm_f32(h.data() + (size_t)t * H, out_norm.data(), H, cfg.rms_eps,
                                    aux_final_normed_.data() + (size_t)t * H);
                    }
                }
            }
            if (aux_spec_.capture_final_raw) {
                aux_final_raw_.resize((size_t)K * (size_t)H);
                const float* raw_src = use_final_hc ? aux_final_normed_.data() : h.data();
                std::memcpy(aux_final_raw_.data(), raw_src, (size_t)K * (size_t)H * sizeof(float));
            }
        } else {
            aux_n_tokens_ = 0;
        }
        if (!flat_logits_out) {
            if (profile_enabled) {
                profile.forward_calls++;
                profile.forward_tokens += (uint64_t)K;
                profile.total_forward_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf_start).count();
            }
            return true; // Non-final prefill chunk: skip LM head!
        }

        // 3. Final Norm / Final HC Collapse + LM Head (+ optional parallel softcap for Gemma 4)
        const int t_start = last_token_only ? (K - 1) : 0;
        const int n_out   = K - t_start;
        auto& lm_xq    = scratch.lm_xq;    if ((int)lm_xq.size() < n_out) lm_xq.resize((size_t)n_out);
        auto& lm_xptrs = scratch.lm_xptrs; lm_xptrs.resize((size_t)n_out);
        auto& lm_yptrs = scratch.lm_yptrs; lm_yptrs.resize((size_t)n_out);

        if (use_final_hc && !aux_spec_.capture_final_normed) {
            const auto t_hc3 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            qwen4_hc_pre_batch(pool, qwen4_final_hc_, h.data() + (size_t)t_start * HC, n_out, H,
                               hc_cnt, cfg.hc_lowrank, cfg.rms_eps, xn.data() + (size_t)t_start * H,
                               nullptr, hc_scratch_, lm_xq.data(), lm_xptrs.data());
            for (int i = 0; i < n_out; ++i) {
                lm_yptrs[i] = flat_logits_out + (size_t)i * (size_t)cfg.n_vocab;
            }
            if (profile_enabled) {
                profile.norm_other_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hc3).count();
            }
        } else {
            auto prep_lm_tok = [&](int i) {
                const int t = t_start + i;
                const float* norm_h = nullptr;
                if (aux_spec_.capture_final_normed) {
                    norm_h = aux_final_normed_.data() + (size_t)t * H;
                } else {
                    rmsnorm_f32(h.data() + (size_t)t * H, out_norm.data(), H, cfg.rms_eps, xn.data() + (size_t)t * H);
                    norm_h = xn.data() + (size_t)t * H;
                }
                lm_xq[i].prepare(norm_h, H);
                lm_xptrs[i] = &lm_xq[i];
                lm_yptrs[i] = flat_logits_out + (size_t)i * (size_t)cfg.n_vocab;
            };
            if (should_parallel_tokens(n_out, H)) {
                pool.run([&](int tid, int nt) {
                    for (int i = tid; i < n_out; i += nt) prep_lm_tok(i);
                });
            } else {
                for (int i = 0; i < n_out; ++i) prep_lm_tok(i);
            }
        }

        const auto t_lm0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        cpu_gemm_batch(pool, lm_head, lm_xptrs.data(), n_out, lm_yptrs.data(), false, 1.0f);
        const auto t_lm1 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        if (cfg.final_logit_softcapping > 0.0f) {
            const float cap = cfg.final_logit_softcapping;
            const int V = cfg.n_vocab;
            vec_softcap_batch_parallel(pool, lm_yptrs.data(), n_out, V, cap);
        }
        if (profile_enabled) {
            const auto t_end = std::chrono::steady_clock::now();
            profile.lm_head_ms += std::chrono::duration<double, std::milli>(t_lm1 - t_lm0).count();
            profile.softcap_ms += std::chrono::duration<double, std::milli>(t_end - t_lm1).count();
            profile.forward_calls++;
            profile.forward_tokens += (uint64_t)K;
            profile.total_forward_ms += std::chrono::duration<double, std::milli>(t_end - tf_start).count();
        }
        return true;
    }

    void forward_batch_logits(const int* token_ids, int pos0, int K,
                              std::vector<std::vector<float>>& out_logits,
                              bool last_token_only = false) {
        if (!loaded || K <= 0) { out_logits.clear(); return; }
        const int n_out = last_token_only ? 1 : K;
        std::vector<float> flat((size_t)n_out * (size_t)cfg.n_vocab);
        if (!forward_batch_logits(token_ids, pos0, K, flat.data(), last_token_only)) {
            out_logits.clear();
            return;
        }
        out_logits.resize((size_t)n_out);
        for (int i = 0; i < n_out; ++i) {
            out_logits[i].assign(flat.data() + (size_t)i * (size_t)cfg.n_vocab,
                                 flat.data() + (size_t)(i + 1) * (size_t)cfg.n_vocab);
        }
    }

    // =========================================================================
    // Multi-Slot Storage & True Batched Multi-User Decode (`forward_multi_slot_decode`)
    // =========================================================================
    struct SlotStepView {
        std::vector<TieredKvLayerCache>* kv_layers       = nullptr;
        std::vector<float>*              dn_ssm_state    = nullptr;
        std::vector<float>*              dn_conv_state   = nullptr;
        RecurrentSnapshot*               auto_base_snap  = nullptr;
        std::vector<DnReplayStep>*       dn_replay_log   = nullptr;
        size_t*                          dn_replay_len   = nullptr;
        bool*                            dn_save_pending = nullptr;
        int*                             cur_pos         = nullptr;
        int32_t                          token_id        = 0;       // Used when token_ids == nullptr (n_tokens == 1)
        int                              pos             = 0;       // Starting KV position for this slot's tokens
        const int32_t*                   token_ids       = nullptr; // Optional pointer to n_tokens consecutive tokens
        int                              n_tokens        = 1;       // M_b >= 1 consecutive tokens for this slot
    };

    // Lazily initialize KV/DeltaNet backing buffers for a newly activated slot.
    void init_slot_storage(std::vector<TieredKvLayerCache>& out_kv,
                           std::vector<float>& out_ssm,
                           std::vector<float>& out_conv,
                           RecurrentSnapshot& out_snap,
                           size_t& out_replay_len,
                           bool& out_save_pending,
                           int& out_cur_pos) const {
        out_kv.clear();
        out_kv.reserve(kv_layers.size());
        for (const auto& L : layers) {
            if (!L.is_deltanet && L.owns_kv) {
                const bool layer_has_qsa =
                    (L.kv_idx >= 0 && L.kv_idx < (int)qwen4_qsa_indexers_.size() &&
                     qwen4_qsa_indexers_[L.kv_idx].enabled);
                TieredKvLayerCache kvc;
                KvTierConfig kv_cfg;
                kv_cfg.max_ctx                 = max_ctx;
                kv_cfg.n_kv                    = L.n_head_kv;
                kv_cfg.head_dim                = L.head_dim;
                kv_cfg.sliding_window          = (L.is_sliding && cfg.sliding_window > 0) ? cfg.sliding_window : 0;
                kv_cfg.use_q8                  = kv_use_q8_;
                kv_cfg.cruise_enabled          = layer_has_qsa ? false : cruise_enabled_;
                kv_cfg.cruise_threshold_tokens = cruise_threshold_tokens_;
                kv_cfg.cruise_recent_tokens    = cruise_recent_tokens_;
                kv_cfg.cruise_top_pages        = cruise_top_pages_;
                kvc.init(kv_cfg);
                out_kv.push_back(std::move(kvc));
            }
        }
        if (n_lin_layers > 0) {
            const int kd = cfg.ssm_state_size;
            const int nv = cfg.ssm_time_step_rank;
            const int vd = (nv > 0) ? (cfg.ssm_inner_size / nv) : 128;
            const size_t ssm_n  = (size_t)n_lin_layers * (size_t)nv * (size_t)kd * (size_t)vd;
            const size_t conv_n = (size_t)n_lin_layers * (size_t)lin_c * (size_t)cfg.ssm_conv_kernel;
            out_ssm.assign(ssm_n, 0.0f);
            out_conv.assign(conv_n, 0.0f);
            out_snap.ssm_state.assign(ssm_n, 0.0f);
            out_snap.conv_state.assign(conv_n, 0.0f);
            out_snap.pos = 0;
        } else {
            out_ssm.clear();
            out_conv.clear();
            out_snap = RecurrentSnapshot{};
            out_snap.pos = 0;
        }
        if (qwen4_ple_.enabled) {
            out_snap.cur_ple_state  = qwen4_ple_.make_fresh_state();
            out_snap.base_ple_state = out_snap.cur_ple_state;
        }
        if (has_qsa_indexers_) {
            init_qsa_state_vec(out_snap.cur_qsa_states);
            checkpoint_qsa_vec(out_snap.cur_qsa_states, out_snap.base_qsa_ckpts);
        }
        out_replay_len   = 0;
        out_save_pending = false;
        out_cur_pos      = 0;
    }

    // O(1) pointer/vector swap between engine active state and a slot's isolated state.
    void swap_slot_storage(std::vector<TieredKvLayerCache>& slot_kv,
                           std::vector<float>& slot_ssm,
                           std::vector<float>& slot_conv,
                           RecurrentSnapshot& slot_snap,
                           std::vector<DnReplayStep>& slot_replay_log,
                           size_t& slot_replay_len,
                           bool& slot_save_pending,
                           int& slot_cur_pos) {
        kv_layers.swap(slot_kv);
        dn_ssm_state.swap(slot_ssm);
        dn_conv_state.swap(slot_conv);
        std::swap(auto_base_snap, slot_snap);
        dn_replay_log.swap(slot_replay_log);
        std::swap(dn_replay_len, slot_replay_len);
        std::swap(dn_save_pending, slot_save_pending);
        std::swap(cur_pos, slot_cur_pos);
    }

    // True Batched Multi-User Decode & Multi-Token Verification:
    // Packs M_b >= 1 consecutive tokens from each of B active slots into ONE shared weight pass
    // (total N = sum(M_b) tokens read weights from DDR5 ONCE via cpu_gemm_batch +
    // cpu_moe_experts_batched), while each slot updates its own isolated KV cache (with causal
    // self-attention over [0 .. pos_b + j]) and DeltaNet recurrent state!
    // Optional `flat_hidden_out` ([N, H]) writes final post-norm hidden states before `lm_head`.
    // Also populates generic `ITrunkHiddenTap` buffers (`aux_hidden_states_slice`) when configured.
    // 100% bit-exact (0.000e+00) against running each slot solo!
    bool forward_multi_slot_decode(const SlotStepView* views, int B, float* flat_logits_out,
                                   float* flat_hidden_out = nullptr) {
        if (!loaded || B <= 0 || !views) return false;
        const int H = cfg.n_embd;
        const int hc_cnt = std::max(1, cfg.hc_count);
        const int HC = H * hc_cnt;
        int slot_off_stk[32];
        int slot_len_stk[32];
        std::vector<int> slot_off_dyn, slot_len_dyn;
        int* slot_off = slot_off_stk;
        int* slot_len = slot_len_stk;
        if (B > 32) {
            slot_off_dyn.resize((size_t)B); slot_off = slot_off_dyn.data();
            slot_len_dyn.resize((size_t)B); slot_len = slot_len_dyn.data();
        }
        const bool has_attn_layers = (cfg.n_layer > n_lin_layers);
        int N = 0;
        for (int b = 0; b < B; ++b) {
            const int m = views[b].n_tokens;
            if (m <= 0) return false;
            if (m > 1 && !views[b].token_ids) return false;
            if (has_attn_layers && !views[b].kv_layers) return false;
            slot_off[b] = N;
            slot_len[b] = m;
            N += m;
        }
        if (N <= 0) return false;

        // 0a. Checkpoint KV caches for any multi-token lookahead slot (required for lossless SWA & paged rollback)
        for (int b = 0; b < B; ++b) {
            if (slot_len[b] > 1 && views[b].kv_layers) {
                for (auto& kvc : *views[b].kv_layers) kvc.checkpoint(views[b].pos);
            }
        }

        // 0b. Per-slot DeltaNet checkpoint upkeep + replay slot allocation
        size_t replay_base_stk[32];
        std::vector<size_t> replay_base_dyn;
        size_t* replay_bases = replay_base_stk;
        if (B > 32) { replay_base_dyn.resize((size_t)B); replay_bases = replay_base_dyn.data(); }

        if (has_recurrent_state()) {
            const int nv = cfg.ssm_time_step_rank;
            for (int b = 0; b < B; ++b) {
                const auto& v = views[b];
                const int m = slot_len[b];
                if (!v.auto_base_snap || !v.dn_replay_log || !v.dn_replay_len || !v.dn_save_pending) {
                    return false;
                }
                if (n_lin_layers > 0 && (!v.dn_ssm_state || !v.dn_conv_state)) {
                    return false;
                }
                bool already_at_pos = (v.auto_base_snap->valid() &&
                                       v.auto_base_snap->pos == v.pos &&
                                       *v.dn_replay_len == 0);
                if (!already_at_pos &&
                    (m > 1 || !v.auto_base_snap->valid() ||
                     v.pos != v.auto_base_snap->pos + (int)(*v.dn_replay_len) ||
                     *v.dn_replay_len >= 16)) {
                    if (m == 1 && v.kv_layers) {
                        for (auto& kvc : *v.kv_layers) kvc.checkpoint(v.pos);
                    }
                    if (n_lin_layers > 0) {
                        if (v.auto_base_snap->ssm_state.size() != v.dn_ssm_state->size())
                            v.auto_base_snap->ssm_state.resize(v.dn_ssm_state->size());
                        if (v.auto_base_snap->conv_state.size() != v.dn_conv_state->size())
                            v.auto_base_snap->conv_state.resize(v.dn_conv_state->size());
                        std::memcpy(v.auto_base_snap->conv_state.data(), v.dn_conv_state->data(),
                                    v.dn_conv_state->size() * sizeof(float));
                        *v.dn_save_pending = true;
                    }
                    if (qwen4_ple_.enabled) {
                        v.auto_base_snap->base_ple_state = v.auto_base_snap->cur_ple_state;
                    }
                    if (has_qsa_indexers_) {
                        checkpoint_qsa_vec(v.auto_base_snap->cur_qsa_states, v.auto_base_snap->base_qsa_ckpts);
                    }
                    v.auto_base_snap->pos = v.pos;
                    *v.dn_replay_len = 0;
                }
                const size_t rbase = *v.dn_replay_len;
                replay_bases[b] = rbase;
                *v.dn_replay_len = rbase + (size_t)m;
                if (v.dn_replay_log->size() < *v.dn_replay_len) v.dn_replay_log->resize(*v.dn_replay_len);
                if (n_lin_layers > 0) {
                    for (int j = 0; j < m; ++j) {
                        auto& rep = (*v.dn_replay_log)[rbase + (size_t)j];
                        if (rep.qkv_all.size()   != (size_t)n_lin_layers * lin_c) rep.qkv_all.resize((size_t)n_lin_layers * lin_c);
                        if (rep.alpha_all.size() != (size_t)n_lin_layers * nv)    rep.alpha_all.resize((size_t)n_lin_layers * nv);
                        if (rep.beta_all.size()  != (size_t)n_lin_layers * nv)    rep.beta_all.resize((size_t)n_lin_layers * nv);
                    }
                }
            }
        }

        // 1. Token embeddings [N, HC] (replicated across hc_cnt streams when HC > 1)
        std::vector<int32_t> flat_tids;
        if (qwen4_ple_.enabled) flat_tids.resize((size_t)N);
        auto& h = scratch.h;
        h.resize((size_t)N * HC);
        for (int b = 0; b < B; ++b) {
            const auto& v = views[b];
            const int off = slot_off[b];
            const int m   = slot_len[b];
            for (int j = 0; j < m; ++j) {
                const int t = off + j;
                const int32_t raw_tid = v.token_ids ? v.token_ids[j] : v.token_id;
                const int tid = (raw_tid >= 0 && raw_tid < cfg.n_vocab) ? raw_tid : 0;
                if (qwen4_ple_.enabled) flat_tids[(size_t)t] = raw_tid;
                float* dst = h.data() + (size_t)t * HC;
                dequant_row_any(tok_embd_ptr + (size_t)tid * tok_embd_rb, tok_embd_type, H, dst);
                if (cfg.embed_scale != 1.0f) {
                    for (int i = 0; i < H; ++i) dst[i] *= cfg.embed_scale;
                }
                for (int c = 1; c < hc_cnt; ++c) {
                    std::memcpy(dst + (size_t)c * H, dst, (size_t)H * sizeof(float));
                }
            }
        }

        // 1b. Gemma 4 E2B/E4B Per-Layer Embeddings (PLE)
        const int D_ple = cfg.n_embd_per_layer;
        if (has_ple && D_ple > 0) {
            const int ple_total = D_ple * cfg.n_layer;
            const float tok_sc = std::sqrt((float)D_ple) / std::sqrt(2.0f);
            const float proj_sc = 1.0f / std::sqrt(2.0f);
            const float proj_eps = cfg.rms_eps * (float)H;

            auto& ple_inp  = scratch.ple_inp;  ple_inp.resize((size_t)N * ple_total);
            auto& ple_proj = scratch.ple_proj; ple_proj.resize((size_t)N * ple_total);
            auto& xq       = scratch.xq;       if ((int)xq.size() < N) xq.resize((size_t)N);
            auto& xq_ptrs  = scratch.xq_ptrs;  xq_ptrs.resize((size_t)N);
            auto& y_ptrs   = scratch.y_ptrs;   y_ptrs.resize((size_t)N);

            for (int b = 0; b < B; ++b) {
                const auto& v = views[b];
                const int off = slot_off[b];
                const int m   = slot_len[b];
                for (int j = 0; j < m; ++j) {
                    const int t = off + j;
                    const int32_t raw_tid = v.token_ids ? v.token_ids[j] : v.token_id;
                    const int tid = (raw_tid >= 0 && raw_tid < cfg.n_vocab) ? raw_tid : 0;
                    float* dst = ple_inp.data() + (size_t)t * ple_total;
                    dequant_row_any(ple_tok_embd_ptr + (size_t)tid * ple_tok_embd_rb, ple_tok_embd_type, ple_total, dst);
                    for (int i = 0; i < ple_total; ++i) dst[i] *= tok_sc;

                    xq[t].prepare(h.data() + (size_t)t * H, H);
                    xq_ptrs[t] = &xq[t];
                    y_ptrs[t]  = ple_proj.data() + (size_t)t * ple_total;
                }
            }
            cpu_gemm_batch(pool, w_ple_model_proj, xq_ptrs.data(), N, y_ptrs.data());
            for (int t = 0; t < N; ++t) {
                for (int il = 0; il < cfg.n_layer; ++il) {
                    float* pr = ple_proj.data() + ((size_t)t * cfg.n_layer + il) * D_ple;
                    float* pi = ple_inp.data()  + ((size_t)t * cfg.n_layer + il) * D_ple;
                    rmsnorm_f32(pr, ple_proj_norm.data(), D_ple, proj_eps, pr);
                    for (int d = 0; d < D_ple; ++d) pi[d] += pr[d] * proj_sc;
                }
            }
        }

        // Shared layer scratch buffers
        auto& xn      = scratch.xn;      xn.resize((size_t)N * H);
        auto& sub     = scratch.sub;     sub.resize((size_t)N * H);
        auto& rlog    = scratch.rlog;    rlog.resize((size_t)N * std::max(1, cfg.n_expert));
        auto& xq      = scratch.xq;      if ((int)xq.size() < N) xq.resize((size_t)N);
        auto& xq_ptrs = scratch.xq_ptrs; xq_ptrs.resize((size_t)N);
        auto& y_ptrs  = scratch.y_ptrs;  y_ptrs.resize((size_t)N);
        if (hc_cnt > 1) {
            hc_inj_attn_.resize((size_t)N * (size_t)hc_cnt);
            hc_inj_ffn_.resize((size_t)N * (size_t)hc_cnt);
        }

        // 2. Transformer layers (shared weights read ONCE across all N packed tokens!)
        if (__builtin_expect(aux_tap_has_layers_, 0)) {
            const size_t need = (size_t)N * (size_t)H;
            for (auto& buf : aux_layer_bufs_) buf.resize(need);
        }
        for (int il = 0; il < cfg.n_layer; ++il) {
            const auto& L = layers[il];

            // Qwen4 blk.1 Engram PLE (per-slot Engram lookup & Conv1D + ONE shared SIMD ple_key/ple_value GEMM!)
            if (qwen4_ple_.enabled && il == qwen4_ple_.layer_idx) {
                std::vector<Qwen4PleState*> slot_ple_ptrs((size_t)B, nullptr);
                for (int b = 0; b < B; ++b) {
                    slot_ple_ptrs[(size_t)b] = &views[b].auto_base_snap->cur_ple_state;
                }
                ple_step_snaps_.resize((size_t)N);
                qwen4_ple_.forward_multi_slot_batch(
                    pool, flat_tids.data(), B, slot_off, slot_len, N, h.data(),
                    slot_ple_ptrs.data(), ple_step_snaps_.data());
                for (int b = 0; b < B; ++b) {
                    if (!views[b].dn_replay_log) continue;
                    const int off = slot_off[b];
                    const int m   = slot_len[b];
                    const size_t rb = replay_bases[b];
                    for (int j = 0; j < m; ++j) {
                        (*views[b].dn_replay_log)[rb + (size_t)j].ple_after_step = std::move(ple_step_snaps_[(size_t)(off + j)]);
                    }
                }
            }

            if (L.has_hc) {
                qwen4_hc_pre_batch(pool, L.hc_attn, h.data(), N, H, hc_cnt, cfg.hc_lowrank,
                                   cfg.rms_eps, xn.data(), hc_inj_attn_.data(), hc_scratch_,
                                   xq.data(), xq_ptrs.data());
            } else if (should_parallel_tokens(N, H)) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < N; t += nt) {
                        rmsnorm_f32(h.data() + (size_t)t * H, L.attn_norm.data(), H, cfg.rms_eps, xn.data() + (size_t)t * H);
                        xq[t].prepare(xn.data() + (size_t)t * H, H);
                        xq_ptrs[t] = &xq[t];
                    }
                });
            } else {
                for (int t = 0; t < N; ++t) {
                    rmsnorm_f32(h.data() + (size_t)t * H, L.attn_norm.data(), H, cfg.rms_eps, xn.data() + (size_t)t * H);
                    xq[t].prepare(xn.data() + (size_t)t * H, H);
                    xq_ptrs[t] = &xq[t];
                }
            }

            // Capture pre-attention input [N, H] (after hc_pre / attn_norm) when requested by TrunkTapSpec
            if (__builtin_expect(aux_tap_has_layers_ && aux_spec_.capture_attn_input, 0)) {
                const int tap_i = (il < (int)aux_layer_slot_.size()) ? (int)aux_layer_slot_[(size_t)il] : -1;
                if (tap_i >= 0) {
                    std::memcpy(aux_layer_bufs_[(size_t)tap_i].data(), xn.data(), (size_t)N * (size_t)H * sizeof(float));
                }
            }

            if (L.is_deltanet) {
                run_deltanet_layer_multi_slot(L, views, B, slot_off, slot_len, N, xq_ptrs.data(), sub.data(), replay_bases);
            } else {
                run_attention_layer_multi_slot(L, views, B, slot_off, slot_len, N, xq_ptrs.data(), sub.data(),
                                               has_recurrent_state() ? replay_bases : nullptr);
            }

            if (L.has_hc) {
                qwen4_hc_post_batch(pool, sub.data(), hc_inj_attn_.data(), h.data(), N, H, hc_cnt);
                qwen4_hc_pre_batch(pool, L.hc_ffn, h.data(), N, H, hc_cnt, cfg.hc_lowrank,
                                   cfg.rms_eps, xn.data(), hc_inj_ffn_.data(), hc_scratch_,
                                   xq.data(), xq_ptrs.data());
                run_qwen_moe_layer(L, N, h.data(), sub.data(), xn.data(), rlog.data(), xq, xq_ptrs, y_ptrs,
                                   /*max_experts_override=*/-1, /*fuse_attn_residual=*/false,
                                   /*skip_post_norm=*/true, /*skip_residual_add=*/true);
                qwen4_hc_post_batch(pool, sub.data(), hc_inj_ffn_.data(), h.data(), N, H, hc_cnt);
            } else if (cfg.kind == CpuArchKind::Gemma4MoE) {
                if (!L.post_attn_norm.empty()) {
                    if (should_parallel_tokens(N, H)) {
                        pool.run([&](int tid, int nt) {
                            for (int t = tid; t < N; t += nt) {
                                float* st = sub.data() + (size_t)t * H;
                                rmsnorm_f32(st, L.post_attn_norm.data(), H, cfg.rms_eps, st);
                                vec_add_inplace(h.data() + (size_t)t * H, st, H);
                            }
                        });
                    } else {
                        for (int t = 0; t < N; ++t) {
                            float* st = sub.data() + (size_t)t * H;
                            rmsnorm_f32(st, L.post_attn_norm.data(), H, cfg.rms_eps, st);
                            vec_add_inplace(h.data() + (size_t)t * H, st, H);
                        }
                    }
                } else {
                    vec_add_inplace(h.data(), sub.data(), N * H);
                }
                run_gemma4_ffn_layer(L, N, h.data(), sub.data(), xn.data(), rlog.data(), xq, xq_ptrs, y_ptrs);
            } else {
                run_qwen_moe_layer(L, N, h.data(), sub.data(), xn.data(), rlog.data(), xq, xq_ptrs, y_ptrs,
                                   /*max_experts_override=*/-1, /*fuse_attn_residual=*/true);
            }

            if (has_ple && D_ple > 0 && L.w_ple_inp_gate.valid() && L.w_ple_proj.valid()) {
                auto& ple_gate = scratch.ple_gate; ple_gate.resize((size_t)N * D_ple);
                auto& ple_tmp  = scratch.ple_tmp;  ple_tmp.resize((size_t)N * H);
                auto& mq       = scratch.mq;       if ((int)mq.size() < N) mq.resize((size_t)N);
                auto& mq_ptrs  = scratch.mq_ptrs;  mq_ptrs.resize((size_t)N);
                for (int t = 0; t < N; ++t) {
                    xq[t].prepare(h.data() + (size_t)t * H, H);
                    xq_ptrs[t] = &xq[t];
                    y_ptrs[t]  = ple_gate.data() + (size_t)t * D_ple;
                }
                cpu_gemm_batch(pool, L.w_ple_inp_gate, xq_ptrs.data(), N, y_ptrs.data());
                for (int t = 0; t < N; ++t) {
                    float* g = ple_gate.data() + (size_t)t * D_ple;
                    const float* pi = scratch.ple_inp.data() + ((size_t)t * cfg.n_layer + il) * D_ple;
                    for (int d = 0; d < D_ple; ++d) g[d] = act_gelu_tanh(g[d]) * pi[d];
                    mq[t].prepare(g, D_ple);
                    mq_ptrs[t] = &mq[t];
                    y_ptrs[t]  = ple_tmp.data() + (size_t)t * H;
                }
                cpu_gemm_batch(pool, L.w_ple_proj, mq_ptrs.data(), N, y_ptrs.data());
                for (int t = 0; t < N; ++t) {
                    float* pt = ple_tmp.data() + (size_t)t * H;
                    if (!L.ple_post_norm.empty()) {
                        rmsnorm_f32(pt, L.ple_post_norm.data(), H, cfg.rms_eps, pt);
                    }
                    vec_add_inplace(h.data() + (size_t)t * H, pt, H);
                }
            }

            if (L.layer_output_scale != 1.0f) {
                const float sc = L.layer_output_scale;
                for (int i = 0; i < N * HC; ++i) h[i] *= sc;
            }
            if (__builtin_expect(aux_tap_has_layers_ && !aux_spec_.capture_attn_input, 0)) {
                const int tap_i = (il < (int)aux_layer_slot_.size()) ? (int)aux_layer_slot_[(size_t)il] : -1;
                if (tap_i >= 0) {
                    const float* tap_src = (hc_cnt > 1) ? xn.data() : h.data();
                    std::memcpy(aux_layer_bufs_[(size_t)tap_i].data(), tap_src, (size_t)N * (size_t)H * sizeof(float));
                }
            }
        }

        // Update per-slot positions & clear pending lazy DeltaNet snapshot flags
        for (int b = 0; b < B; ++b) {
            if (views[b].dn_save_pending) *views[b].dn_save_pending = false;
            if (views[b].cur_pos)         *views[b].cur_pos = views[b].pos + slot_len[b];
        }

        const bool use_final_hc = (hc_cnt > 1 && qwen4_final_hc_.valid());

        // Capture generic auxiliary hidden-state taps across all N packed tokens when configured
        if (__builtin_expect(!aux_spec_.empty(), 0)) {
            aux_pos0_     = views[0].pos;
            aux_n_tokens_ = N;
            aux_n_embd_   = H;
            for (size_t ti = 0; ti < aux_layer_bufs_.size(); ++ti) {
                aux_layer_ptrs_[ti] = aux_layer_bufs_[ti].data();
            }
            if (aux_spec_.capture_final_normed || (use_final_hc && aux_spec_.capture_final_raw)) {
                aux_final_normed_.resize((size_t)N * (size_t)H);
                if (use_final_hc) {
                    qwen4_hc_pre_batch(pool, qwen4_final_hc_, h.data(), N, H, hc_cnt, cfg.hc_lowrank,
                                       cfg.rms_eps, aux_final_normed_.data(), nullptr, hc_scratch_);
                } else if (should_parallel_tokens(N, H)) {
                    pool.run([&](int tid, int nt) {
                        for (int t = tid; t < N; t += nt) {
                            rmsnorm_f32(h.data() + (size_t)t * H, out_norm.data(), H, cfg.rms_eps,
                                        aux_final_normed_.data() + (size_t)t * H);
                        }
                    });
                } else {
                    for (int t = 0; t < N; ++t) {
                        rmsnorm_f32(h.data() + (size_t)t * H, out_norm.data(), H, cfg.rms_eps,
                                    aux_final_normed_.data() + (size_t)t * H);
                    }
                }
            }
            if (aux_spec_.capture_final_raw) {
                aux_final_raw_.resize((size_t)N * (size_t)H);
                const float* raw_src = use_final_hc ? aux_final_normed_.data() : h.data();
                std::memcpy(aux_final_raw_.data(), raw_src, (size_t)N * (size_t)H * sizeof(float));
            }
        } else {
            aux_n_tokens_ = 0;
        }

        if (flat_hidden_out != nullptr) {
            if (aux_spec_.capture_final_normed && aux_final_normed_.size() >= (size_t)N * (size_t)H) {
                std::memcpy(flat_hidden_out, aux_final_normed_.data(), (size_t)N * (size_t)H * sizeof(float));
            } else if (use_final_hc) {
                qwen4_hc_pre_batch(pool, qwen4_final_hc_, h.data(), N, H, hc_cnt, cfg.hc_lowrank,
                                   cfg.rms_eps, flat_hidden_out, nullptr, hc_scratch_);
            } else if (should_parallel_tokens(N, H)) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < N; t += nt) {
                        rmsnorm_f32(h.data() + (size_t)t * H, out_norm.data(), H, cfg.rms_eps,
                                    flat_hidden_out + (size_t)t * H);
                    }
                });
            } else {
                for (int t = 0; t < N; ++t) {
                    rmsnorm_f32(h.data() + (size_t)t * H, out_norm.data(), H, cfg.rms_eps,
                                flat_hidden_out + (size_t)t * H);
                }
            }
        }

        if (!flat_logits_out) return true;

        // 3. Final Norm / Final HC Collapse + Shared LM Head across all N packed tokens
        auto& lm_xq    = scratch.lm_xq;    if ((int)lm_xq.size() < N) lm_xq.resize((size_t)N);
        auto& lm_xptrs = scratch.lm_xptrs; lm_xptrs.resize((size_t)N);
        auto& lm_yptrs = scratch.lm_yptrs; lm_yptrs.resize((size_t)N);

        if (use_final_hc && !aux_spec_.capture_final_normed && flat_hidden_out == nullptr) {
            qwen4_hc_pre_batch(pool, qwen4_final_hc_, h.data(), N, H, hc_cnt, cfg.hc_lowrank,
                               cfg.rms_eps, xn.data(), nullptr, hc_scratch_, lm_xq.data(), lm_xptrs.data());
            for (int t = 0; t < N; ++t) {
                lm_yptrs[t] = flat_logits_out + (size_t)t * (size_t)cfg.n_vocab;
            }
        } else {
            auto prep_lm_tok = [&](int t) {
                const float* norm_h = nullptr;
                if (aux_spec_.capture_final_normed && aux_final_normed_.size() >= (size_t)N * (size_t)H) {
                    norm_h = aux_final_normed_.data() + (size_t)t * H;
                } else if (flat_hidden_out != nullptr) {
                    norm_h = flat_hidden_out + (size_t)t * H;
                } else {
                    rmsnorm_f32(h.data() + (size_t)t * H, out_norm.data(), H, cfg.rms_eps, xn.data() + (size_t)t * H);
                    norm_h = xn.data() + (size_t)t * H;
                }
                lm_xq[t].prepare(norm_h, H);
                lm_xptrs[t] = &lm_xq[t];
                lm_yptrs[t] = flat_logits_out + (size_t)t * (size_t)cfg.n_vocab;
            };

            if (should_parallel_tokens(N, H)) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < N; t += nt) prep_lm_tok(t);
                });
            } else {
                for (int t = 0; t < N; ++t) prep_lm_tok(t);
            }
        }

        cpu_gemm_batch(pool, lm_head, lm_xptrs.data(), N, lm_yptrs.data(), false, 1.0f);

        if (cfg.final_logit_softcapping > 0.0f) {
            const float cap = cfg.final_logit_softcapping;
            const int V = cfg.n_vocab;
            vec_softcap_batch_parallel(pool, lm_yptrs.data(), N, V, cap);
        }
        return true;
    }

    // =========================================================================
    // Clean Sampling + Streaming Generation API
    // =========================================================================
    int sample_token(const float* logits, float temp = 0.0f, float top_p = 0.95f, int top_k = 20) {
        return sample_token_with_rng(logits, cfg.n_vocab, temp, top_p, top_k, rng);
    }

    static int sample_token_with_rng(const float* logits, int V, float temp, float top_p, int top_k, std::mt19937& gen) {
        if (V <= 0) return 0;
        if (temp <= 1e-5f || top_k == 1) {
            int best = 0;
            float bv = logits[0];
            for (int v = 1; v < V; ++v) {
                if (logits[v] > bv) { bv = logits[v]; best = v; }
            }
            return best;
        }
        const float inv_t = 1.0f / temp;
        float max_s = -std::numeric_limits<float>::infinity();
        int best_id = 0;
        for (int v = 0; v < V; ++v) {
            const float s = logits[v] * inv_t;
            if (s > max_s) { max_s = s; best_id = v; }
        }

        // Prune negligible tail (< exp(-18) ≈ 1.5e-8) using reusable thread_local buffer (zero 2 MiB per-token alloc!)
        const float thresh = max_s - 18.0f;
        thread_local std::vector<std::pair<float, int>> cand;
        cand.clear();
        for (int v = 0; v < V; ++v) {
            const float s = logits[v] * inv_t;
            if (s > thresh) {
                cand.emplace_back(s, v);
            }
        }
        if (cand.empty()) return best_id;

        const int k = std::min<int>(static_cast<int>(cand.size()),
                                    std::max(1, top_k > 0 ? top_k : 40));
        auto desc_cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        if (k < static_cast<int>(cand.size())) {
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), desc_cmp);
            cand.resize(static_cast<size_t>(k));
        } else if (cand.size() > 1) {
            std::sort(cand.begin(), cand.end(), desc_cmp);
        }

        double sum = 0.0;
        for (auto& c : cand) {
            c.first = std::exp(c.first - max_s);
            sum += static_cast<double>(c.first);
        }
        if (sum <= 0.0) return best_id;
        const double inv_sum = 1.0 / sum;
        for (auto& c : cand) c.first = static_cast<float>(static_cast<double>(c.first) * inv_sum);

        if (top_p > 0.0f && top_p < 1.0f && cand.size() > 1) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += static_cast<double>(cand[i].first);
                if (cum >= static_cast<double>(top_p)) { cut = i + 1; break; }
            }
            cand.resize(cut);
            double s2 = 0.0;
            for (const auto& c : cand) s2 += static_cast<double>(c.first);
            if (s2 > 0.0) {
                const double inv_s2 = 1.0 / s2;
                for (auto& c : cand) c.first = static_cast<float>(static_cast<double>(c.first) * inv_s2);
            }
        }

        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        const float r = dist(gen);
        float acc = 0.0f;
        for (const auto& c : cand) {
            acc += c.first;
            if (r <= acc) return c.second;
        }
        return cand.back().second;
    }

private:
    std::unique_ptr<IChatTemplate> chat_template_ = std::make_unique<ChatMlTemplate>();
    bool kv_use_q8_ = true;
    bool cruise_enabled_ = true;
    int  cruise_threshold_tokens_ = 8192;
    int  cruise_recent_tokens_ = 4096;
    int  cruise_top_pages_ = 24;

    // Generic auxiliary hidden-state tap storage (zero allocation unless enabled via ITrunkHiddenTap)
    TrunkTapSpec                    aux_spec_;
    bool                            aux_tap_has_layers_ = false;
    std::vector<int8_t>             aux_layer_slot_;
    std::vector<std::vector<float>> aux_layer_bufs_;
    std::vector<const float*>       aux_layer_ptrs_;
    std::vector<float>              aux_final_normed_;
    std::vector<float>              aux_final_raw_;
    int                             aux_pos0_     = 0;
    int                             aux_n_tokens_ = 0;
    int                             aux_n_embd_   = 0;

    void rebuild_aux_tap_tables() {
        const size_t n_taps = aux_spec_.aux_layer_ids.size();
        aux_tap_has_layers_ = (n_taps > 0);
        aux_layer_slot_.assign((size_t)std::max(0, cfg.n_layer), (int8_t)-1);
        for (size_t i = 0; i < n_taps; ++i) {
            const int lid = aux_spec_.aux_layer_ids[i];
            if (lid >= 0 && lid < (int)aux_layer_slot_.size()) {
                aux_layer_slot_[(size_t)lid] = (int8_t)i;
            }
        }
        aux_layer_bufs_.resize(n_taps);
        aux_layer_ptrs_.assign(n_taps, nullptr);
        if (!aux_spec_.capture_final_normed) aux_final_normed_.clear();
        if (!aux_spec_.capture_final_raw)    aux_final_raw_.clear();
        aux_pos0_     = 0;
        aux_n_tokens_ = 0;
        aux_n_embd_   = 0;
    }

    static inline void gemm_slice_row_range(const MatrixView& W, int tid, int nt, int& r0, int& r1) {
        if (W.repacked && W.repacked->valid()) {
            const int N = W.repacked->N;
            const int n_tiles = (N + 3) >> 2;
            r0 = std::min(N, ((tid * n_tiles) / nt) << 2);
            r1 = std::min(N, (((tid + 1) * n_tiles) / nt) << 2);
        } else {
            r0 = (tid * W.N) / nt;
            r1 = ((tid + 1) * W.N) / nt;
        }
    }

    inline bool should_parallel_tokens(int K, int dim) const {
        return pool.n_threads > 1 && (K >= 16 || (K >= 8 && dim >= 2048 && pool.n_threads >= 4));
    }

    std::vector<std::string> shard_paths_;
    std::vector<int> shard_fds_;
    std::vector<const uint8_t*> shard_mmaps_;
    std::vector<size_t> shard_sizes_;
    std::unordered_map<std::string, GgufTensor> tensors_;

    void close_shards() {
        for (size_t i = 0; i < shard_mmaps_.size(); ++i) {
            if (shard_mmaps_[i]) orochi::os_io::munmap_ro(shard_mmaps_[i], shard_sizes_[i]);
        }
        for (int fd : shard_fds_) orochi::os_io::close_fd(fd);
        shard_mmaps_.clear();
        shard_sizes_.clear();
        shard_fds_.clear();
        shard_paths_.clear();
    }

    bool has_tensor(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

    const uint8_t* tensor_ptr(const GgufTensor& t) const {
        if (t.shard_idx < 0 || t.shard_idx >= (int)shard_mmaps_.size()) return nullptr;
        if (!shard_mmaps_[t.shard_idx]) return nullptr;
        return shard_mmaps_[t.shard_idx] + t.file_offset;
    }

    MatrixView make_mat_view(const std::string& name) const {
        MatrixView mv;
        auto it = tensors_.find(name);
        if (it == tensors_.end()) return mv;
        const auto& loc = it->second;
        if (loc.dims.size() < 2) return mv;
        mv.raw = tensor_ptr(loc);
        mv.ggml_type = loc.ggml_type;
        mv.K = (int)loc.dims[0];
        mv.N = (int)loc.dims[1];
        mv.row_stride = quant_row_bytes(mv.ggml_type, mv.K);
        return mv;
    }

    bool read_tensor_f32(const std::string& name, std::vector<float>& out) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) return false;
        const auto& loc = it->second;
        const uint8_t* ptr = tensor_ptr(loc);
        if (!ptr || loc.dims.empty()) return false;
        int64_t total = 1;
        for (int64_t d : loc.dims) total *= d;
        out.resize((size_t)total);
        if (loc.ggml_type == GGML_F32) {
            std::memcpy(out.data(), ptr, (size_t)total * 4ULL);
            return true;
        }
        int64_t K = loc.dims[0];
        int64_t rows = total / K;
        size_t rb = quant_row_bytes(loc.ggml_type, K);
        for (int64_t r = 0; r < rows; ++r) {
            dequant_row_any(ptr + (size_t)r * rb, loc.ggml_type, (int)K, out.data() + (size_t)r * K);
        }
        return true;
    }

    // 0.5-ULP IEEE-754 exact SIMD exp(t) for DeltaNet sigmoid(z) (degree-7 Horner on [-ln2/2, ln2/2],
    // max error < 1e-8 — matches std::exp to <= 1 ULP across [-80, 80] while running 16-wide AVX-512F!)
    static inline float dn_exp_exact_f32(float t) {
        constexpr float kMinX   = -80.0f;
        constexpr float kMaxX   =  80.0f;
        constexpr float kInvLn2 =  1.4426950408889634f;
        constexpr float kLn2Hi  =  0.693145751953125f;
        constexpr float kLn2Lo  =  1.428606765330187e-6f;
        t = (t < kMinX) ? kMinX : ((t > kMaxX) ? kMaxX : t);
        float n = std::rint(t * kInvLn2);
#if defined(__FMA__) || defined(OROCHI_ARCH_ARM64)
        float r = std::fmaf(-n, kLn2Hi, t);
        r = std::fmaf(-n, kLn2Lo, r);
        float p = 0.00019841270f;
        p = std::fmaf(p, r, 0.00138888892f);
        p = std::fmaf(p, r, 0.00833333377f);
        p = std::fmaf(p, r, 0.0416666679f);
        p = std::fmaf(p, r, 0.166666672f);
        p = std::fmaf(p, r, 0.5f);
        p = std::fmaf(p, r, 1.0f);
        p = std::fmaf(p, r, 1.0f);
#else
        float r = t - n * kLn2Hi;
        r = r - n * kLn2Lo;
        float p = 0.00019841270f;
        p = p * r + 0.00138888892f;
        p = p * r + 0.00833333377f;
        p = p * r + 0.0416666679f;
        p = p * r + 0.166666672f;
        p = p * r + 0.5f;
        p = p * r + 1.0f;
        p = p * r + 1.0f;
#endif
        uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(n) + 127) << 23;
        float sc;
        std::memcpy(&sc, &bits, 4);
        return p * sc;
    }

    // Runtime-dispatched AVX-512F helpers (compiled cleanly under -mavx2 -mfma -mf16c!)
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx512f"), always_inline))
    static inline __m512 dn_exp_exact_avx512(__m512 t) {
        const __m512 vmin    = _mm512_set1_ps(-80.0f);
        const __m512 vmax    = _mm512_set1_ps( 80.0f);
        const __m512 inv_ln2 = _mm512_set1_ps(1.4426950408889634f);
        const __m512 ln2_hi  = _mm512_set1_ps(0.693145751953125f);
        const __m512 ln2_lo  = _mm512_set1_ps(1.428606765330187e-6f);
        t = _mm512_min_ps(_mm512_max_ps(t, vmin), vmax);
        __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(t, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_fnmadd_ps(n, ln2_hi, t);
        r = _mm512_fnmadd_ps(n, ln2_lo, r);
        __m512 p = _mm512_set1_ps(0.00019841270f);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.00138888892f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.00833333377f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666679f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.166666672f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
        __m512i ni = _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127));
        __m512 sc  = _mm512_castsi512_ps(_mm512_slli_epi32(ni, 23));
        return _mm512_mul_ps(p, sc);
    }

    __attribute__((target("avx512f"), noinline))
    static void vec_silu_inplace_avx512(float* __restrict__ x, int n) {
        const __m512  v1       = _mm512_set1_ps(1.0f);
        const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m512 vx = _mm512_loadu_ps(x + i);
            __m512 nx = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(vx), sign_bit));
            __m512 e  = fast_exp_clamped_avx512(nx);
            _mm512_storeu_ps(x + i, _mm512_div_ps(vx, _mm512_add_ps(v1, e)));
        }
        for (; i < n; ++i) x[i] = act_silu(x[i]);
    }

    __attribute__((target("avx512f"), noinline))
    static void deltanet_gated_rmsnorm_avx512(const float* __restrict__ out_h,
                                              const float* __restrict__ w_norm,
                                              const float* __restrict__ zv,
                                              float* __restrict__ dst,
                                              int vd, float inv_rms, bool use_sigmoid_z) {
        const __m512  v1       = _mm512_set1_ps(1.0f);
        const __m512  vir      = _mm512_set1_ps(inv_rms);
        const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
        int d = 0;
        if (use_sigmoid_z) {
            for (; d + 16 <= vd; d += 16) {
                __m512 oh = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(out_h + d), vir), _mm512_loadu_ps(w_norm + d));
                __m512 vz = _mm512_loadu_ps(zv + d);
                __m512 nz = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(vz), sign_bit));
                __m512 e  = dn_exp_exact_avx512(nz);
                _mm512_storeu_ps(dst + d, _mm512_div_ps(oh, _mm512_add_ps(v1, e)));
            }
            for (; d < vd; ++d) {
                dst[d] = (out_h[d] * inv_rms * w_norm[d]) / (1.0f + dn_exp_exact_f32(-zv[d]));
            }
        } else {
            for (; d + 16 <= vd; d += 16) {
                __m512 oh = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(out_h + d), vir), _mm512_loadu_ps(w_norm + d));
                __m512 vz = _mm512_loadu_ps(zv + d);
                __m512 nz = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(vz), sign_bit));
                __m512 e  = fast_exp_clamped_avx512(nz);
                __m512 g  = _mm512_div_ps(vz, _mm512_add_ps(v1, e));
                _mm512_storeu_ps(dst + d, _mm512_mul_ps(oh, g));
            }
            for (; d < vd; ++d) {
                dst[d] = (out_h[d] * inv_rms * w_norm[d]) * act_silu(zv[d]);
            }
        }
    }

    __attribute__((target("avx512f"), noinline))
    static void deltanet_update_state_head_avx512(float* __restrict__ S, int kd, int vd,
                                                  float decay, float beta,
                                                  const float* __restrict__ kn,
                                                  const float* __restrict__ vv,
                                                  float* __restrict__ v_pred,
                                                  float* __restrict__ delta,
                                                  const float* __restrict__ qn,
                                                  float* __restrict__ out_h) {
        std::fill(v_pred, v_pred + vd, 0.0f);
        const __m512 vdec = _mm512_set1_ps(decay);
        for (int r = 0; r < kd; ++r) {
            float* sr = S + (size_t)r * vd;
            const float kr = kn[r];
            const __m512 vkr = _mm512_set1_ps(kr);
            int d = 0;
            for (; d + 16 <= vd; d += 16) {
                __m512 sv = _mm512_mul_ps(_mm512_loadu_ps(sr + d), vdec);
                _mm512_storeu_ps(sr + d, sv);
                _mm512_storeu_ps(v_pred + d, _mm512_fmadd_ps(sv, vkr, _mm512_loadu_ps(v_pred + d)));
            }
            for (; d < vd; ++d) { sr[d] *= decay; v_pred[d] += sr[d] * kr; }
        }
        {
            const __m512 vbet = _mm512_set1_ps(beta);
            int d = 0;
            for (; d + 16 <= vd; d += 16) {
                _mm512_storeu_ps(delta + d, _mm512_mul_ps(vbet, _mm512_sub_ps(_mm512_loadu_ps(vv + d), _mm512_loadu_ps(v_pred + d))));
            }
            for (; d < vd; ++d) delta[d] = beta * (vv[d] - v_pred[d]);
        }
        if (qn && out_h && vd > 0) {
            std::memset(out_h, 0, static_cast<size_t>(vd) * sizeof(float));
            for (int r = 0; r < kd; ++r) {
                float* sr = S + (size_t)r * vd;
                const float kr = kn[r], qr = qn[r];
                const __m512 vkr = _mm512_set1_ps(kr), vqr = _mm512_set1_ps(qr);
                int d = 0;
                for (; d + 16 <= vd; d += 16) {
                    __m512 sv = _mm512_fmadd_ps(_mm512_loadu_ps(delta + d), vkr, _mm512_loadu_ps(sr + d));
                    _mm512_storeu_ps(sr + d, sv);
                    _mm512_storeu_ps(out_h + d, _mm512_fmadd_ps(sv, vqr, _mm512_loadu_ps(out_h + d)));
                }
                for (; d < vd; ++d) { sr[d] += kr * delta[d]; out_h[d] += sr[d] * qr; }
            }
        } else {
            for (int r = 0; r < kd; ++r) {
                float* sr = S + (size_t)r * vd;
                const float kr = kn[r];
                const __m512 vkr = _mm512_set1_ps(kr);
                int d = 0;
                for (; d + 16 <= vd; d += 16) {
                    _mm512_storeu_ps(sr + d, _mm512_fmadd_ps(_mm512_loadu_ps(delta + d), vkr, _mm512_loadu_ps(sr + d)));
                }
                for (; d < vd; ++d) sr[d] += kr * delta[d];
            }
        }
    }

    // L1d-tiled 32-float DeltaNet strip recurrence (0-ULP bit-exact with deltanet_update_state_head_avx512!).
    // Keeps s_tile[kd * 32] (16 KiB for kd=128) strictly inside 32 KiB L1d across all tb tokens!
    __attribute__((target("avx512f"), noinline))
    static void deltanet_head_batch_l1_tiled_avx512(float* __restrict__ S, int kd, int vd, int tb,
                                                    const float* __restrict__ dec_blk,
                                                    const float* __restrict__ bet_blk,
                                                    const float* __restrict__ kn_blk,
                                                    const float* __restrict__ qn_blk,
                                                    const float* __restrict__ vv_blk,
                                                    float* __restrict__ out_blk) {
        alignas(64) float s_tile[128 * 32];
        for (int d0 = 0; d0 < vd; d0 += 32) {
            for (int r = 0; r < kd; ++r) {
                const float* src = S + (size_t)r * vd + d0;
                float* dst = s_tile + (size_t)r * 32u;
                _mm512_store_ps(dst,      _mm512_loadu_ps(src));
                _mm512_store_ps(dst + 16, _mm512_loadu_ps(src + 16));
            }
            for (int t = 0; t < tb; ++t) {
                const __m512 vdec = _mm512_set1_ps(dec_blk[t]);
                const __m512 vbet = _mm512_set1_ps(bet_blk[t]);
                const float* kn = kn_blk + (size_t)t * kd;
                const float* qn = qn_blk + (size_t)t * kd;
                const float* vv = vv_blk + (size_t)t * vd + d0;
                __m512 vp0 = _mm512_setzero_ps();
                __m512 vp1 = _mm512_setzero_ps();
                for (int r = 0; r < kd; ++r) {
                    float* sr = s_tile + (size_t)r * 32u;
                    const __m512 vkr = _mm512_set1_ps(kn[r]);
                    __m512 sv0 = _mm512_mul_ps(_mm512_load_ps(sr),      vdec);
                    __m512 sv1 = _mm512_mul_ps(_mm512_load_ps(sr + 16), vdec);
                    _mm512_store_ps(sr,      sv0);
                    _mm512_store_ps(sr + 16, sv1);
                    vp0 = _mm512_fmadd_ps(sv0, vkr, vp0);
                    vp1 = _mm512_fmadd_ps(sv1, vkr, vp1);
                }
                const __m512 dl0 = _mm512_mul_ps(vbet, _mm512_sub_ps(_mm512_loadu_ps(vv),      vp0));
                const __m512 dl1 = _mm512_mul_ps(vbet, _mm512_sub_ps(_mm512_loadu_ps(vv + 16), vp1));
                __m512 oh0 = _mm512_setzero_ps();
                __m512 oh1 = _mm512_setzero_ps();
                for (int r = 0; r < kd; ++r) {
                    float* sr = s_tile + (size_t)r * 32u;
                    const __m512 vkr = _mm512_set1_ps(kn[r]);
                    const __m512 vqr = _mm512_set1_ps(qn[r]);
                    __m512 sv0 = _mm512_fmadd_ps(dl0, vkr, _mm512_load_ps(sr));
                    __m512 sv1 = _mm512_fmadd_ps(dl1, vkr, _mm512_load_ps(sr + 16));
                    _mm512_store_ps(sr,      sv0);
                    _mm512_store_ps(sr + 16, sv1);
                    oh0 = _mm512_fmadd_ps(sv0, vqr, oh0);
                    oh1 = _mm512_fmadd_ps(sv1, vqr, oh1);
                }
                float* oh_dst = out_blk + (size_t)t * vd + d0;
                _mm512_storeu_ps(oh_dst,      oh0);
                _mm512_storeu_ps(oh_dst + 16, oh1);
            }
            for (int r = 0; r < kd; ++r) {
                const float* src = s_tile + (size_t)r * 32u;
                float* dst = S + (size_t)r * vd + d0;
                _mm512_storeu_ps(dst,      _mm512_load_ps(src));
                _mm512_storeu_ps(dst + 16, _mm512_load_ps(src + 16));
            }
        }
    }
#endif

    static inline void vec_silu_inplace_vec(float* __restrict__ x, int n) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
        if (n >= 16 && cpu_has_avx512f()) {
            vec_silu_inplace_avx512(x, n);
            return;
        }
#endif
        int i = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__FMA__)
        const __m256 v1   = _mm256_set1_ps(1.0f);
        const __m256 neg0 = _mm256_set1_ps(-0.0f);
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 e  = fast_exp_clamped_avx2(_mm256_xor_ps(vx, neg0));
            _mm256_storeu_ps(x + i, _mm256_div_ps(vx, _mm256_add_ps(v1, e)));
        }
#elif defined(OROCHI_ARCH_ARM64)
        const float32x4_t v1 = vdupq_n_f32(1.0f);
        for (; i + 4 <= n; i += 4) {
            float32x4_t vx = vld1q_f32(x + i);
            float32x4_t e  = fast_exp_clamped_neon(vnegq_f32(vx));
            vst1q_f32(x + i, vdivq_f32(vx, vaddq_f32(v1, e)));
        }
#endif
        for (; i < n; ++i) x[i] = act_silu(x[i]);
    }

#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__FMA__)
    static inline __m256 dn_exp_exact_avx2(__m256 t) {
        const __m256 vmin    = _mm256_set1_ps(-80.0f);
        const __m256 vmax    = _mm256_set1_ps( 80.0f);
        const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
        const __m256 ln2_hi  = _mm256_set1_ps(0.693145751953125f);
        const __m256 ln2_lo  = _mm256_set1_ps(1.428606765330187e-6f);
        t = _mm256_min_ps(_mm256_max_ps(t, vmin), vmax);
        __m256 n = _mm256_round_ps(_mm256_mul_ps(t, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(n, ln2_hi, t);
        r = _mm256_fnmadd_ps(n, ln2_lo, r);
        __m256 p = _mm256_set1_ps(0.00019841270f);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.00138888892f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.00833333377f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0416666679f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.166666672f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        __m256i ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
        __m256 sc  = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
        return _mm256_mul_ps(p, sc);
    }
#elif defined(OROCHI_ARCH_ARM64)
    static inline float32x4_t dn_exp_exact_neon(float32x4_t t) {
        const float32x4_t vmin    = vdupq_n_f32(-80.0f);
        const float32x4_t vmax    = vdupq_n_f32( 80.0f);
        const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi  = vdupq_n_f32(0.693145751953125f);
        const float32x4_t ln2_lo  = vdupq_n_f32(1.428606765330187e-6f);
        t = vminq_f32(vmaxq_f32(t, vmin), vmax);
        float32x4_t n = vrndnq_f32(vmulq_f32(t, inv_ln2));
        float32x4_t r = vfmsq_f32(t, n, ln2_hi);
        r = vfmsq_f32(r, n, ln2_lo);
        float32x4_t p = vdupq_n_f32(0.00019841270f);
        p = vfmaq_f32(vdupq_n_f32(0.00138888892f), p, r);
        p = vfmaq_f32(vdupq_n_f32(0.00833333377f), p, r);
        p = vfmaq_f32(vdupq_n_f32(0.0416666679f),  p, r);
        p = vfmaq_f32(vdupq_n_f32(0.166666672f),   p, r);
        p = vfmaq_f32(vdupq_n_f32(0.5f),           p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f),           p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f),           p, r);
        int32x4_t ni  = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
        float32x4_t sc = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
        return vmulq_f32(p, sc);
    }
#endif

    static inline void deltanet_gated_rmsnorm_vec(const float* __restrict__ out_h,
                                                  const float* __restrict__ w_norm,
                                                  const float* __restrict__ zv,
                                                  float* __restrict__ dst,
                                                  int vd, float rms_eps, bool use_sigmoid_z) {
        float oss = 0.0f;
        for (int d = 0; d < vd; ++d) oss += out_h[d] * out_h[d];
        const float inv_rms = 1.0f / std::sqrt(oss / (float)vd + rms_eps);
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
        if (vd >= 16 && cpu_has_avx512f()) {
            deltanet_gated_rmsnorm_avx512(out_h, w_norm, zv, dst, vd, inv_rms, use_sigmoid_z);
            return;
        }
#endif
        int d = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__FMA__)
        const __m256 v1   = _mm256_set1_ps(1.0f);
        const __m256 vir  = _mm256_set1_ps(inv_rms);
        const __m256 neg0 = _mm256_set1_ps(-0.0f);
        if (use_sigmoid_z) {
            for (; d + 8 <= vd; d += 8) {
                __m256 oh = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(out_h + d), vir), _mm256_loadu_ps(w_norm + d));
                __m256 vz = _mm256_loadu_ps(zv + d);
                __m256 e  = dn_exp_exact_avx2(_mm256_xor_ps(vz, neg0));
                _mm256_storeu_ps(dst + d, _mm256_div_ps(oh, _mm256_add_ps(v1, e)));
            }
        } else {
            for (; d + 8 <= vd; d += 8) {
                __m256 oh = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(out_h + d), vir), _mm256_loadu_ps(w_norm + d));
                __m256 vz = _mm256_loadu_ps(zv + d);
                __m256 e  = fast_exp_clamped_avx2(_mm256_xor_ps(vz, neg0));
                __m256 g  = _mm256_div_ps(vz, _mm256_add_ps(v1, e));
                _mm256_storeu_ps(dst + d, _mm256_mul_ps(oh, g));
            }
        }
#elif defined(OROCHI_ARCH_ARM64)
        const float32x4_t v1  = vdupq_n_f32(1.0f);
        const float32x4_t vir = vdupq_n_f32(inv_rms);
        if (use_sigmoid_z) {
            for (; d + 4 <= vd; d += 4) {
                float32x4_t oh = vmulq_f32(vmulq_f32(vld1q_f32(out_h + d), vir), vld1q_f32(w_norm + d));
                float32x4_t vz = vld1q_f32(zv + d);
                float32x4_t e  = dn_exp_exact_neon(vnegq_f32(vz));
                vst1q_f32(dst + d, vdivq_f32(oh, vaddq_f32(v1, e)));
            }
        } else {
            for (; d + 4 <= vd; d += 4) {
                float32x4_t oh = vmulq_f32(vmulq_f32(vld1q_f32(out_h + d), vir), vld1q_f32(w_norm + d));
                float32x4_t vz = vld1q_f32(zv + d);
                float32x4_t e  = fast_exp_clamped_neon(vnegq_f32(vz));
                float32x4_t g  = vdivq_f32(vz, vaddq_f32(v1, e));
                vst1q_f32(dst + d, vmulq_f32(oh, g));
            }
        }
#endif
        if (use_sigmoid_z) {
            for (; d < vd; ++d) {
                dst[d] = (out_h[d] * inv_rms * w_norm[d]) / (1.0f + dn_exp_exact_f32(-zv[d]));
            }
        } else {
            for (; d < vd; ++d) {
                dst[d] = (out_h[d] * inv_rms * w_norm[d]) * act_silu(zv[d]);
            }
        }
    }

    // L1d-tiled 32-float DeltaNet strip dispatcher (AVX-512F / AVX2+FMA / ARM64 NEON, 0-ULP bit-exact!)
    static void deltanet_head_batch_l1_tiled(float* __restrict__ S, int kd, int vd, int tb,
                                             const float* __restrict__ dec_blk,
                                             const float* __restrict__ bet_blk,
                                             const float* __restrict__ kn_blk,
                                             const float* __restrict__ qn_blk,
                                             const float* __restrict__ vv_blk,
                                             float* __restrict__ out_blk) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
        if (cpu_has_avx512f()) {
            deltanet_head_batch_l1_tiled_avx512(S, kd, vd, tb, dec_blk, bet_blk, kn_blk, qn_blk, vv_blk, out_blk);
            return;
        }
#endif
        alignas(64) float s_tile[128 * 32];
        for (int d0 = 0; d0 < vd; d0 += 32) {
            for (int r = 0; r < kd; ++r) {
                std::memcpy(s_tile + (size_t)r * 32u, S + (size_t)r * vd + d0, 32u * sizeof(float));
            }
            for (int t = 0; t < tb; ++t) {
                const float decay = dec_blk[t];
                const float beta  = bet_blk[t];
                const float* kn = kn_blk + (size_t)t * kd;
                const float* qn = qn_blk + (size_t)t * kd;
                const float* vv = vv_blk + (size_t)t * vd + d0;
                float* oh_dst   = out_blk + (size_t)t * vd + d0;
#if defined(OROCHI_ARCH_ARM64)
                const float32x4_t vdec = vdupq_n_f32(decay);
                const float32x4_t vbet = vdupq_n_f32(beta);
                float32x4_t vp0 = vdupq_n_f32(0.0f), vp1 = vdupq_n_f32(0.0f), vp2 = vdupq_n_f32(0.0f), vp3 = vdupq_n_f32(0.0f);
                float32x4_t vp4 = vdupq_n_f32(0.0f), vp5 = vdupq_n_f32(0.0f), vp6 = vdupq_n_f32(0.0f), vp7 = vdupq_n_f32(0.0f);
                for (int r = 0; r < kd; ++r) {
                    float* sr = s_tile + (size_t)r * 32u;
                    const float32x4_t vkr = vdupq_n_f32(kn[r]);
                    float32x4_t s0 = vmulq_f32(vld1q_f32(sr +  0), vdec); vst1q_f32(sr +  0, s0); vp0 = vfmaq_f32(vp0, s0, vkr);
                    float32x4_t s1 = vmulq_f32(vld1q_f32(sr +  4), vdec); vst1q_f32(sr +  4, s1); vp1 = vfmaq_f32(vp1, s1, vkr);
                    float32x4_t s2 = vmulq_f32(vld1q_f32(sr +  8), vdec); vst1q_f32(sr +  8, s2); vp2 = vfmaq_f32(vp2, s2, vkr);
                    float32x4_t s3 = vmulq_f32(vld1q_f32(sr + 12), vdec); vst1q_f32(sr + 12, s3); vp3 = vfmaq_f32(vp3, s3, vkr);
                    float32x4_t s4 = vmulq_f32(vld1q_f32(sr + 16), vdec); vst1q_f32(sr + 16, s4); vp4 = vfmaq_f32(vp4, s4, vkr);
                    float32x4_t s5 = vmulq_f32(vld1q_f32(sr + 20), vdec); vst1q_f32(sr + 20, s5); vp5 = vfmaq_f32(vp5, s5, vkr);
                    float32x4_t s6 = vmulq_f32(vld1q_f32(sr + 24), vdec); vst1q_f32(sr + 24, s6); vp6 = vfmaq_f32(vp6, s6, vkr);
                    float32x4_t s7 = vmulq_f32(vld1q_f32(sr + 28), vdec); vst1q_f32(sr + 28, s7); vp7 = vfmaq_f32(vp7, s7, vkr);
                }
                const float32x4_t dl0 = vmulq_f32(vbet, vsubq_f32(vld1q_f32(vv +  0), vp0));
                const float32x4_t dl1 = vmulq_f32(vbet, vsubq_f32(vld1q_f32(vv +  4), vp1));
                const float32x4_t dl2 = vmulq_f32(vbet, vsubq_f32(vld1q_f32(vv +  8), vp2));
                const float32x4_t dl3 = vmulq_f32(vbet, vsubq_f32(vld1q_f32(vv + 12), vp3));
                const float32x4_t dl4 = vmulq_f32(vbet, vsubq_f32(vld1q_f32(vv + 16), vp4));
                const float32x4_t dl5 = vmulq_f32(vbet, vsubq_f32(vld1q_f32(vv + 20), vp5));
                const float32x4_t dl6 = vmulq_f32(vbet, vsubq_f32(vld1q_f32(vv + 24), vp6));
                const float32x4_t dl7 = vmulq_f32(vbet, vsubq_f32(vld1q_f32(vv + 28), vp7));
                float32x4_t oh0 = vdupq_n_f32(0.0f), oh1 = vdupq_n_f32(0.0f), oh2 = vdupq_n_f32(0.0f), oh3 = vdupq_n_f32(0.0f);
                float32x4_t oh4 = vdupq_n_f32(0.0f), oh5 = vdupq_n_f32(0.0f), oh6 = vdupq_n_f32(0.0f), oh7 = vdupq_n_f32(0.0f);
                for (int r = 0; r < kd; ++r) {
                    float* sr = s_tile + (size_t)r * 32u;
                    const float32x4_t vkr = vdupq_n_f32(kn[r]);
                    const float32x4_t vqr = vdupq_n_f32(qn[r]);
                    float32x4_t s0 = vfmaq_f32(vld1q_f32(sr +  0), dl0, vkr); vst1q_f32(sr +  0, s0); oh0 = vfmaq_f32(oh0, s0, vqr);
                    float32x4_t s1 = vfmaq_f32(vld1q_f32(sr +  4), dl1, vkr); vst1q_f32(sr +  4, s1); oh1 = vfmaq_f32(oh1, s1, vqr);
                    float32x4_t s2 = vfmaq_f32(vld1q_f32(sr +  8), dl2, vkr); vst1q_f32(sr +  8, s2); oh2 = vfmaq_f32(oh2, s2, vqr);
                    float32x4_t s3 = vfmaq_f32(vld1q_f32(sr + 12), dl3, vkr); vst1q_f32(sr + 12, s3); oh3 = vfmaq_f32(oh3, s3, vqr);
                    float32x4_t s4 = vfmaq_f32(vld1q_f32(sr + 16), dl4, vkr); vst1q_f32(sr + 16, s4); oh4 = vfmaq_f32(oh4, s4, vqr);
                    float32x4_t s5 = vfmaq_f32(vld1q_f32(sr + 20), dl5, vkr); vst1q_f32(sr + 20, s5); oh5 = vfmaq_f32(oh5, s5, vqr);
                    float32x4_t s6 = vfmaq_f32(vld1q_f32(sr + 24), dl6, vkr); vst1q_f32(sr + 24, s6); oh6 = vfmaq_f32(oh6, s6, vqr);
                    float32x4_t s7 = vfmaq_f32(vld1q_f32(sr + 28), dl7, vkr); vst1q_f32(sr + 28, s7); oh7 = vfmaq_f32(oh7, s7, vqr);
                }
                vst1q_f32(oh_dst +  0, oh0); vst1q_f32(oh_dst +  4, oh1);
                vst1q_f32(oh_dst +  8, oh2); vst1q_f32(oh_dst + 12, oh3);
                vst1q_f32(oh_dst + 16, oh4); vst1q_f32(oh_dst + 20, oh5);
                vst1q_f32(oh_dst + 24, oh6); vst1q_f32(oh_dst + 28, oh7);
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__FMA__)
                const __m256 vdec = _mm256_set1_ps(decay);
                const __m256 vbet = _mm256_set1_ps(beta);
                __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps();
                __m256 vp2 = _mm256_setzero_ps(), vp3 = _mm256_setzero_ps();
                for (int r = 0; r < kd; ++r) {
                    float* sr = s_tile + (size_t)r * 32u;
                    const __m256 vkr = _mm256_set1_ps(kn[r]);
                    __m256 s0 = _mm256_mul_ps(_mm256_load_ps(sr +  0), vdec); _mm256_store_ps(sr +  0, s0); vp0 = _mm256_fmadd_ps(s0, vkr, vp0);
                    __m256 s1 = _mm256_mul_ps(_mm256_load_ps(sr +  8), vdec); _mm256_store_ps(sr +  8, s1); vp1 = _mm256_fmadd_ps(s1, vkr, vp1);
                    __m256 s2 = _mm256_mul_ps(_mm256_load_ps(sr + 16), vdec); _mm256_store_ps(sr + 16, s2); vp2 = _mm256_fmadd_ps(s2, vkr, vp2);
                    __m256 s3 = _mm256_mul_ps(_mm256_load_ps(sr + 24), vdec); _mm256_store_ps(sr + 24, s3); vp3 = _mm256_fmadd_ps(s3, vkr, vp3);
                }
                const __m256 dl0 = _mm256_mul_ps(vbet, _mm256_sub_ps(_mm256_loadu_ps(vv +  0), vp0));
                const __m256 dl1 = _mm256_mul_ps(vbet, _mm256_sub_ps(_mm256_loadu_ps(vv +  8), vp1));
                const __m256 dl2 = _mm256_mul_ps(vbet, _mm256_sub_ps(_mm256_loadu_ps(vv + 16), vp2));
                const __m256 dl3 = _mm256_mul_ps(vbet, _mm256_sub_ps(_mm256_loadu_ps(vv + 24), vp3));
                __m256 oh0 = _mm256_setzero_ps(), oh1 = _mm256_setzero_ps();
                __m256 oh2 = _mm256_setzero_ps(), oh3 = _mm256_setzero_ps();
                for (int r = 0; r < kd; ++r) {
                    float* sr = s_tile + (size_t)r * 32u;
                    const __m256 vkr = _mm256_set1_ps(kn[r]);
                    const __m256 vqr = _mm256_set1_ps(qn[r]);
                    __m256 s0 = _mm256_fmadd_ps(dl0, vkr, _mm256_load_ps(sr +  0)); _mm256_store_ps(sr +  0, s0); oh0 = _mm256_fmadd_ps(s0, vqr, oh0);
                    __m256 s1 = _mm256_fmadd_ps(dl1, vkr, _mm256_load_ps(sr +  8)); _mm256_store_ps(sr +  8, s1); oh1 = _mm256_fmadd_ps(s1, vqr, oh1);
                    __m256 s2 = _mm256_fmadd_ps(dl2, vkr, _mm256_load_ps(sr + 16)); _mm256_store_ps(sr + 16, s2); oh2 = _mm256_fmadd_ps(s2, vqr, oh2);
                    __m256 s3 = _mm256_fmadd_ps(dl3, vkr, _mm256_load_ps(sr + 24)); _mm256_store_ps(sr + 24, s3); oh3 = _mm256_fmadd_ps(s3, vqr, oh3);
                }
                _mm256_storeu_ps(oh_dst +  0, oh0); _mm256_storeu_ps(oh_dst +  8, oh1);
                _mm256_storeu_ps(oh_dst + 16, oh2); _mm256_storeu_ps(oh_dst + 24, oh3);
#else
                float vp[32] = {};
                for (int r = 0; r < kd; ++r) {
                    float* sr = s_tile + (size_t)r * 32u;
                    const float kr = kn[r];
                    for (int d = 0; d < 32; ++d) { sr[d] *= decay; vp[d] += sr[d] * kr; }
                }
                float dl[32];
                for (int d = 0; d < 32; ++d) dl[d] = beta * (vv[d] - vp[d]);
                float oh[32] = {};
                for (int r = 0; r < kd; ++r) {
                    float* sr = s_tile + (size_t)r * 32u;
                    const float kr = kn[r], qr = qn[r];
                    for (int d = 0; d < 32; ++d) { sr[d] += kr * dl[d]; oh[d] += sr[d] * qr; }
                }
                std::memcpy(oh_dst, oh, 32u * sizeof(float));
#endif
            }
            for (int r = 0; r < kd; ++r) {
                std::memcpy(S + (size_t)r * vd + d0, s_tile + (size_t)r * 32u, 32u * sizeof(float));
            }
        }
    }

    // Exact shared SIMD DeltaNet state update (used by BOTH forward and replay -> 0-ULP bit-exact rollback!)
    // When `qn` and `out_h` are non-null, FUSES Pass 2 (S += kn*delta) and Pass 3 (out_h = S^T*qn) into ONE pass!
    // Marked noinline so forward and replay execute identical FP instructions (0-ULP bit-exact on ARM64 & x86_64!).
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    static void deltanet_update_state_head(float* __restrict__ S, int kd, int vd,
                                                  float decay, float beta,
                                                  const float* __restrict__ kn,
                                                  const float* __restrict__ vv,
                                                  float* __restrict__ v_pred,
                                                  float* __restrict__ delta,
                                                  const float* __restrict__ qn = nullptr,
                                                  float* __restrict__ out_h = nullptr) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
        if (vd >= 16 && cpu_has_avx512f()) {
            deltanet_update_state_head_avx512(S, kd, vd, decay, beta, kn, vv, v_pred, delta, qn, out_h);
            return;
        }
#endif
        std::fill(v_pred, v_pred + vd, 0.0f);
        for (int r = 0; r < kd; ++r) {
            float* sr = S + (size_t)r * vd;
            const float kr = kn[r];
            int d = 0;
#if defined(OROCHI_ARCH_ARM64)
            float32x4_t vdec = vdupq_n_f32(decay), vkr = vdupq_n_f32(kr);
            for (; d + 4 <= vd; d += 4) {
                float32x4_t sv = vmulq_f32(vld1q_f32(sr + d), vdec);
                vst1q_f32(sr + d, sv);
                vst1q_f32(v_pred + d, vfmaq_f32(vld1q_f32(v_pred + d), sv, vkr));
            }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
            __m512 vdec = _mm512_set1_ps(decay), vkr = _mm512_set1_ps(kr);
            for (; d + 16 <= vd; d += 16) {
                __m512 sv = _mm512_mul_ps(_mm512_loadu_ps(sr + d), vdec);
                _mm512_storeu_ps(sr + d, sv);
                _mm512_storeu_ps(v_pred + d, _mm512_fmadd_ps(sv, vkr, _mm512_loadu_ps(v_pred + d)));
            }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
            __m256 vdec = _mm256_set1_ps(decay), vkr = _mm256_set1_ps(kr);
            for (; d + 8 <= vd; d += 8) {
                __m256 sv = _mm256_mul_ps(_mm256_loadu_ps(sr + d), vdec);
                _mm256_storeu_ps(sr + d, sv);
                _mm256_storeu_ps(v_pred + d, _mm256_fmadd_ps(sv, vkr, _mm256_loadu_ps(v_pred + d)));
            }
#endif
            for (; d < vd; ++d) { sr[d] *= decay; v_pred[d] += sr[d] * kr; }
        }
        for (int d = 0; d < vd; ++d) delta[d] = beta * (vv[d] - v_pred[d]);
        if (qn && out_h && vd > 0) {
            std::memset(out_h, 0, static_cast<size_t>(vd) * sizeof(float));
            for (int r = 0; r < kd; ++r) {
                float* sr = S + (size_t)r * vd;
                const float kr = kn[r];
                const float qr = qn[r];
                int d = 0;
#if defined(OROCHI_ARCH_ARM64)
                float32x4_t vkr = vdupq_n_f32(kr), vqr = vdupq_n_f32(qr);
                for (; d + 4 <= vd; d += 4) {
                    float32x4_t sv = vfmaq_f32(vld1q_f32(sr + d), vld1q_f32(delta + d), vkr);
                    vst1q_f32(sr + d, sv);
                    vst1q_f32(out_h + d, vfmaq_f32(vld1q_f32(out_h + d), sv, vqr));
                }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
                __m512 vkr = _mm512_set1_ps(kr), vqr = _mm512_set1_ps(qr);
                for (; d + 16 <= vd; d += 16) {
                    __m512 sv = _mm512_fmadd_ps(_mm512_loadu_ps(delta + d), vkr, _mm512_loadu_ps(sr + d));
                    _mm512_storeu_ps(sr + d, sv);
                    _mm512_storeu_ps(out_h + d, _mm512_fmadd_ps(sv, vqr, _mm512_loadu_ps(out_h + d)));
                }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
                __m256 vkr = _mm256_set1_ps(kr), vqr = _mm256_set1_ps(qr);
                for (; d + 8 <= vd; d += 8) {
                    __m256 sv = _mm256_fmadd_ps(_mm256_loadu_ps(delta + d), vkr, _mm256_loadu_ps(sr + d));
                    _mm256_storeu_ps(sr + d, sv);
                    _mm256_storeu_ps(out_h + d, _mm256_fmadd_ps(sv, vqr, _mm256_loadu_ps(out_h + d)));
                }
#endif
                for (; d < vd; ++d) { sr[d] += kr * delta[d]; out_h[d] += sr[d] * qr; }
            }
        } else {
            for (int r = 0; r < kd; ++r) {
                float* sr = S + (size_t)r * vd;
                const float kr = kn[r];
                int d = 0;
#if defined(OROCHI_ARCH_ARM64)
                float32x4_t vkr = vdupq_n_f32(kr);
                for (; d + 4 <= vd; d += 4)
                    vst1q_f32(sr + d, vfmaq_f32(vld1q_f32(sr + d), vld1q_f32(delta + d), vkr));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
                __m512 vkr = _mm512_set1_ps(kr);
                for (; d + 16 <= vd; d += 16)
                    _mm512_storeu_ps(sr + d, _mm512_fmadd_ps(_mm512_loadu_ps(delta + d), vkr, _mm512_loadu_ps(sr + d)));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
                __m256 vkr = _mm256_set1_ps(kr);
                for (; d + 8 <= vd; d += 8)
                    _mm256_storeu_ps(sr + d, _mm256_fmadd_ps(_mm256_loadu_ps(delta + d), vkr, _mm256_loadu_ps(sr + d)));
#endif
                for (; d < vd; ++d) sr[d] += kr * delta[d];
            }
        }
    }

    // =========================================================================
    // DeltaNet Recurrence (Qwen3.5 / Qwen3.6) + Exact Replay Helper
    // =========================================================================
    void run_deltanet_layer(const LayerWeights& L, int K,
                            const ActQ8* const* xq_ptrs, float* sub_out,
                            size_t replay_base, bool record_replay = true) {
        const int H  = cfg.n_embd;
        const int kd = cfg.ssm_state_size;
        const int nk = cfg.ssm_group_count;
        const int nv = cfg.ssm_time_step_rank;
        const int vd = (nv > 0) ? (cfg.ssm_inner_size / nv) : 128;
        const int z_dim = nv * vd;
        const int ck = cfg.ssm_conv_kernel;

        auto& qkv_raw  = scratch.qkv_raw;  qkv_raw.resize((size_t)K * lin_c);
        auto& z_all    = scratch.z_all;    z_all.resize((size_t)K * z_dim);
        auto& a_all    = scratch.a_all;    a_all.resize((size_t)K * nv);
        auto& b_all    = scratch.b_all;    b_all.resize((size_t)K * nv);
        float* p_qkv_stk[64], *p_z_stk[64], *p_a_stk[64], *p_b_stk[64];
        std::vector<float*> p_qkv_d, p_z_d, p_a_d, p_b_d;
        float** p_qkv = p_qkv_stk, **p_z = p_z_stk, **p_a = p_a_stk, **p_b = p_b_stk;
        if (K > 64) {
            p_qkv_d.resize(K); p_z_d.resize(K); p_a_d.resize(K); p_b_d.resize(K);
            p_qkv = p_qkv_d.data(); p_z = p_z_d.data(); p_a = p_a_d.data(); p_b = p_b_d.data();
        }
        for (int t = 0; t < K; ++t) {
            p_qkv[t] = qkv_raw.data() + (size_t)t * lin_c;
            p_z[t]   = z_all.data()   + (size_t)t * z_dim;
            p_a[t]   = a_all.data()   + (size_t)t * nv;
            p_b[t]   = b_all.data()   + (size_t)t * nv;
        }

        MultiGemmJob dn_jobs[4] = {
            { &L.w_qkv,   p_qkv },
            { &L.w_z,     p_z   },
            { &L.w_alpha, p_a   },
            { &L.w_beta,  p_b   }
        };
        const auto t_dn0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        cpu_gemm_batch_multi(pool, dn_jobs, 4, xq_ptrs, K);
        const auto t_dn1 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // Record tiny inputs into replay log for exact O(acc) speculative rollback (skipped on cold prefill!)
        if (record_replay) {
            for (int t = 0; t < K; ++t) {
                auto& rep = dn_replay_log[replay_base + (size_t)t];
                std::memcpy(rep.qkv_all.data()   + (size_t)L.lin_idx * lin_c, p_qkv[t], (size_t)lin_c * 4);
                std::memcpy(rep.alpha_all.data() + (size_t)L.lin_idx * nv,    p_a[t],   (size_t)nv * 4);
                std::memcpy(rep.beta_all.data()  + (size_t)L.lin_idx * nv,    p_b[t],   (size_t)nv * 4);
            }
        }

        // Step 1: Causal Depthwise Conv1d (K=4) + Vectorized SiLU (contiguous t-outer for L1d streaming!)
        auto& qkv_conv = scratch.qkv_conv; qkv_conv.resize((size_t)K * lin_c);
        float* cstate = dn_conv_state.data() + (size_t)L.lin_idx * lin_c * ck;
        const float* cw = L.conv_w.data();
        if (ck == 4) {
            pool.run([&](int tid, int nt) {
                const int c0 = (tid * lin_c) / nt;
                const int c1 = ((tid + 1) * lin_c) / nt;
                const int clen = c1 - c0;
                if (clen <= 0) return;
                for (int t = 0; t < K; ++t) {
                    const float* src = qkv_raw.data() + (size_t)t * lin_c + c0;
                    float* dst = qkv_conv.data() + (size_t)t * lin_c + c0;
                    float* sc = cstate + (size_t)c0 * 4u;
                    const float* w = cw + (size_t)c0 * 4u;
                    for (int i = 0; i < clen; ++i, sc += 4, w += 4) {
                        const float s0 = sc[1], s1 = sc[2], s2 = sc[3], s3 = src[i];
                        sc[0] = s0; sc[1] = s1; sc[2] = s2; sc[3] = s3;
                        dst[i] = s0 * w[0] + s1 * w[1] + s2 * w[2] + s3 * w[3];
                    }
                    vec_silu_inplace_vec(dst, clen);
                }
            });
        } else {
            pool.run([&](int tid, int nt) {
                int c0 = (tid * lin_c) / nt;
                int c1 = ((tid + 1) * lin_c) / nt;
                for (int c = c0; c < c1; ++c) {
                    float* sc = cstate + (size_t)c * ck;
                    const float* w = cw + (size_t)c * ck;
                    float s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
                    for (int t = 0; t < K; ++t) {
                        s0 = s1; s1 = s2; s2 = s3;
                        s3 = qkv_raw[(size_t)t * lin_c + c];
                        float acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + s3 * w[3];
                        qkv_conv[(size_t)t * lin_c + c] = act_silu(acc);
                    }
                    sc[0] = s0; sc[1] = s1; sc[2] = s2; sc[3] = s3;
                }
            });
        }

        // Step 2: Gated DeltaNet Recurrence + Gated RMSNorm (parallel across nv heads!)
        auto& aout = scratch.aout; aout.resize((size_t)K * z_dim);
        float* s_layer = dn_ssm_state.data() + (size_t)L.lin_idx * nv * kd * vd;
        float* s_base_layer = dn_save_pending
                            ? (auto_base_snap.ssm_state.data() + (size_t)L.lin_idx * nv * kd * vd)
                            : nullptr;
        const int k_base = nk * kd;
        const int v_base = k_base * 2;
        const float q_scale = 1.0f / std::sqrt((float)kd);

        // Step 2: Gated DeltaNet Recurrence + Gated RMSNorm + FUSED L1-hot ActQ8::prepare_block_range!
        const bool fuse_aq_prep = ((vd & 127) == 0) && (nv * vd == z_dim);
        const bool use_l1_tiled = (K >= 4) && (kd <= 128) && (vd > 0) && ((vd & 31) == 0);
        auto& aq       = scratch.aq;       if ((int)aq.size() < K) aq.resize((size_t)K);
        auto& aq_ptrs  = scratch.aq_ptrs;  aq_ptrs.resize((size_t)K);
        auto& sub_ptrs = scratch.sub_ptrs; sub_ptrs.resize((size_t)K);
        for (int t = 0; t < K; ++t) {
            if (fuse_aq_prep) aq[t].init_storage(aout.data() + (size_t)t * z_dim, z_dim);
            aq_ptrs[t]  = &aq[t];
            sub_ptrs[t] = sub_out + (size_t)t * H;
        }

        pool.run([&](int tid, int nt) {
            int h0 = (tid * nv) / nt;
            int h1 = ((tid + 1) * nv) / nt;
            if (h0 >= h1) return;
            const float l2_eps = cfg.gdn_sigmoid_z ? 1e-6f : 1e-12f;

            if (use_l1_tiled) {
                const int max_tb = std::min(K, 128);
                std::vector<float> kn_blk((size_t)max_tb * kd);
                std::vector<float> qn_blk((size_t)max_tb * kd);
                std::vector<float> vv_blk((size_t)max_tb * vd);
                std::vector<float> out_blk((size_t)max_tb * vd);
                float dec_blk[128], bet_blk[128];

                for (int hv = h0; hv < h1; ++hv) {
                    const int hk = hv % nk;
                    float* S = s_layer + (size_t)hv * kd * vd;
                    if (s_base_layer) {
                        std::memcpy(s_base_layer + (size_t)hv * kd * vd, S, (size_t)kd * vd * sizeof(float));
                    }
                    const float sa  = L.ssm_a[hv];
                    const float dtb = L.ssm_dt_bias[hv];
                    const int b0 = (hv * vd) >> 5;
                    const int b1 = ((hv + 1) * vd) >> 5;

                    for (int t0 = 0; t0 < K; t0 += 128) {
                        const int tb = std::min(128, K - t0);
                        for (int j = 0; j < tb; ++j) {
                            const int t = t0 + j;
                            const float a_val = a_all[(size_t)t * nv + hv];
                            const float b_val = b_all[(size_t)t * nv + hv];
                            const float x_sp  = a_val + dtb;
                            const float sp    = (x_sp > 20.0f) ? x_sp : std::log(1.0f + std::exp(x_sp));
                            dec_blk[j] = std::exp(sp * sa);
                            bet_blk[j] = 1.0f / (1.0f + std::exp(-b_val));

                            const float* qb = qkv_conv.data() + (size_t)t * lin_c;
                            const float* qv = qb + (size_t)hk * kd;
                            const float* kv = qb + k_base + (size_t)hk * kd;
                            const float* vv = qb + v_base + (size_t)hv * vd;

                            float q2 = 0.0f, k2 = 0.0f;
                            for (int r = 0; r < kd; ++r) q2 += qv[r] * qv[r];
                            for (int r = 0; r < kd; ++r) k2 += kv[r] * kv[r];
                            const float iq = q_scale / std::sqrt(q2 + l2_eps);
                            const float ik = 1.0f    / std::sqrt(k2 + l2_eps);
                            float* qd = qn_blk.data() + (size_t)j * kd;
                            float* kd_p = kn_blk.data() + (size_t)j * kd;
                            for (int r = 0; r < kd; ++r) { qd[r] = qv[r] * iq; kd_p[r] = kv[r] * ik; }
                            std::memcpy(vv_blk.data() + (size_t)j * vd, vv, (size_t)vd * sizeof(float));
                        }

                        // L1d-tiled 32-float strips across tb tokens (16 KiB s_tile stays 100% L1d-hot!)
                        deltanet_head_batch_l1_tiled(S, kd, vd, tb, dec_blk, bet_blk,
                                                     kn_blk.data(), qn_blk.data(), vv_blk.data(), out_blk.data());

                        for (int j = 0; j < tb; ++j) {
                            const int t = t0 + j;
                            const float* oh  = out_blk.data() + (size_t)j * vd;
                            const float* zv  = z_all.data() + (size_t)t * z_dim + (size_t)hv * vd;
                            float* dst       = aout.data()  + (size_t)t * z_dim + (size_t)hv * vd;
                            deltanet_gated_rmsnorm_vec(oh, L.ssm_norm.data(), zv, dst, vd, cfg.rms_eps, cfg.gdn_sigmoid_z);
                            if (fuse_aq_prep) {
                                aq[t].prepare_block_range(b0, b1);
                            }
                        }
                    }
                }
                return;
            }

            float qn_stk[256], kn_stk[256], vp_stk[256], dl_stk[256], oh_stk[256];
            std::vector<float> qn_d, kn_d, vp_d, dl_d, oh_d;
            float* qn = qn_stk, *kn = kn_stk, *v_pred = vp_stk, *delta = dl_stk, *out_h = oh_stk;
            if (kd > 256 || vd > 256) {
                qn_d.resize(kd); kn_d.resize(kd); vp_d.resize(vd); dl_d.resize(vd); oh_d.resize(vd);
                qn = qn_d.data(); kn = kn_d.data(); v_pred = vp_d.data(); delta = dl_d.data(); out_h = oh_d.data();
            }
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv % nk; // GGML tiled V broadcast order (matching iq_qwen35_ops.comp!)
                float* S = s_layer + (size_t)hv * kd * vd; // row-major [r=0..kd-1][d=0..vd-1]
                if (s_base_layer) {
                    // Lazy head-local snapshot right before mutating S (S is loaded into L2 ONCE!)
                    std::memcpy(s_base_layer + (size_t)hv * kd * vd, S, (size_t)kd * vd * sizeof(float));
                }
                const float sa  = L.ssm_a[hv];
                const float dtb = L.ssm_dt_bias[hv];
                const int b0 = (hv * vd) >> 5;
                const int b1 = ((hv + 1) * vd) >> 5;

                for (int t = 0; t < K; ++t) {
                    const float a_val = a_all[(size_t)t * nv + hv];
                    const float b_val = b_all[(size_t)t * nv + hv];
                    float x_sp = a_val + dtb;
                    float sp   = (x_sp > 20.0f) ? x_sp : std::log(1.0f + std::exp(x_sp));
                    float decay = std::exp(sp * sa);
                    float beta  = 1.0f / (1.0f + std::exp(-b_val));

                    const float* qb = qkv_conv.data() + (size_t)t * lin_c;
                    const float* qv = qb + (size_t)hk * kd;
                    const float* kv = qb + k_base + (size_t)hk * kd;
                    const float* vv = qb + v_base + (size_t)hv * vd;

                    float q2 = 0.0f, k2 = 0.0f;
                    for (int r = 0; r < kd; ++r) q2 += qv[r] * qv[r];
                    for (int r = 0; r < kd; ++r) k2 += kv[r] * kv[r];
                    float iq = q_scale / std::sqrt(q2 + l2_eps);
                    float ik = 1.0f    / std::sqrt(k2 + l2_eps);
                    for (int r = 0; r < kd; ++r) { qn[r] = qv[r] * iq; kn[r] = kv[r] * ik; }

                    // Fused Pass 1 (S *= decay; v_pred = S^T * kn) + Pass 2+3 (S += kn*delta; out_h = S^T * qn)!
                    deltanet_update_state_head(S, kd, vd, decay, beta, kn, vv, v_pred, delta, qn, out_h);

                    // Vectorized Gated RMSNorm * sigmoid(z) (qwen4exp) OR SiLU(z) (qwen35moe)
                    const float* zv = z_all.data() + (size_t)t * z_dim + (size_t)hv * vd;
                    float* dst = aout.data() + (size_t)t * z_dim + (size_t)hv * vd;
                    deltanet_gated_rmsnorm_vec(out_h, L.ssm_norm.data(), zv, dst, vd, cfg.rms_eps, cfg.gdn_sigmoid_z);
                    if (fuse_aq_prep) {
                        aq[t].prepare_block_range(b0, b1);
                    }
                }
            }
        });

        // Step 3: Output projection W_ssm_out * aout -> sub_out (zero extra ActQ8 barrier when vd % 128 == 0!)
        const auto t_dn2 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!fuse_aq_prep) {
            if (pool.n_threads > 1 && (K >= 16 || (K >= 2 && z_dim >= 4096 && pool.n_threads >= 4))) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < K; t += nt) {
                        aq[t].prepare(aout.data() + (size_t)t * z_dim, z_dim);
                    }
                });
            } else {
                for (int t = 0; t < K; ++t) {
                    aq[t].prepare(aout.data() + (size_t)t * z_dim, z_dim);
                }
            }
        }
        cpu_gemm_batch(pool, L.w_ssm_out, aq_ptrs.data(), K, sub_ptrs.data());
        if (profile_enabled) {
            const auto t_dn3 = std::chrono::steady_clock::now();
            profile.dn_proj_ms += std::chrono::duration<double, std::milli>(t_dn1 - t_dn0).count();
            profile.dn_rec_ms  += std::chrono::duration<double, std::milli>(t_dn2 - t_dn1).count();
            profile.dn_out_ms  += std::chrono::duration<double, std::milli>(t_dn3 - t_dn2).count();
        }
    }

    // Batched Multi-Slot DeltaNet: shared weight projections across N packed tokens from B slots,
    // per-slot causal conv1d + sequential SSM recurrence across each slot's M_b tokens!
    void run_deltanet_layer_multi_slot(const LayerWeights& L, const SlotStepView* views, int B,
                                       const int* slot_off, const int* slot_len, int N,
                                       const ActQ8* const* xq_ptrs, float* sub_out,
                                       const size_t* replay_bases) {
        const int H  = cfg.n_embd;
        const int kd = cfg.ssm_state_size;
        const int nk = cfg.ssm_group_count;
        const int nv = cfg.ssm_time_step_rank;
        const int vd = (nv > 0) ? (cfg.ssm_inner_size / nv) : 128;
        const int z_dim = nv * vd;
        const int ck = cfg.ssm_conv_kernel;

        auto& qkv_raw = scratch.qkv_raw; qkv_raw.resize((size_t)N * lin_c);
        auto& z_all   = scratch.z_all;   z_all.resize((size_t)N * z_dim);
        auto& a_all   = scratch.a_all;   a_all.resize((size_t)N * nv);
        auto& b_all   = scratch.b_all;   b_all.resize((size_t)N * nv);
        float* p_qkv_stk[64], *p_z_stk[64], *p_a_stk[64], *p_b_stk[64];
        std::vector<float*> p_qkv_d, p_z_d, p_a_d, p_b_d;
        float** p_qkv = p_qkv_stk, **p_z = p_z_stk, **p_a = p_a_stk, **p_b = p_b_stk;
        if (N > 64) {
            p_qkv_d.resize(N); p_z_d.resize(N); p_a_d.resize(N); p_b_d.resize(N);
            p_qkv = p_qkv_d.data(); p_z = p_z_d.data(); p_a = p_a_d.data(); p_b = p_b_d.data();
        }
        for (int t = 0; t < N; ++t) {
            p_qkv[t] = qkv_raw.data() + (size_t)t * lin_c;
            p_z[t]   = z_all.data()   + (size_t)t * z_dim;
            p_a[t]   = a_all.data()   + (size_t)t * nv;
            p_b[t]   = b_all.data()   + (size_t)t * nv;
        }

        MultiGemmJob dn_jobs[4] = {
            { &L.w_qkv,   p_qkv },
            { &L.w_z,     p_z   },
            { &L.w_alpha, p_a   },
            { &L.w_beta,  p_b   }
        };
        cpu_gemm_batch_multi(pool, dn_jobs, 4, xq_ptrs, N);

        for (int b = 0; b < B; ++b) {
            if (!views[b].dn_replay_log) continue;
            const int off = slot_off[b];
            const int m   = slot_len[b];
            const size_t rb = replay_bases[b];
            for (int j = 0; j < m; ++j) {
                const int t = off + j;
                auto& rep = (*views[b].dn_replay_log)[rb + (size_t)j];
                std::memcpy(rep.qkv_all.data()   + (size_t)L.lin_idx * lin_c, p_qkv[t], (size_t)lin_c * 4);
                std::memcpy(rep.alpha_all.data() + (size_t)L.lin_idx * nv,    p_a[t],   (size_t)nv * 4);
                std::memcpy(rep.beta_all.data()  + (size_t)L.lin_idx * nv,    p_b[t],   (size_t)nv * 4);
            }
        }

        // Step 1: Per-slot Causal Depthwise Conv1d (K=4) + SiLU (parallel across B * lin_c, sequential over M_b!)
        auto& qkv_conv = scratch.qkv_conv; qkv_conv.resize((size_t)N * lin_c);
        const float* cw = L.conv_w.data();
        const int total_bc = B * lin_c;
        pool.run([&](int tid, int nt) {
            const int i0 = (tid * total_bc) / nt;
            const int i1 = ((tid + 1) * total_bc) / nt;
            for (int idx = i0; idx < i1; ++idx) {
                const int b = idx / lin_c;
                const int c = idx - b * lin_c;
                float* cstate = views[b].dn_conv_state->data() + (size_t)L.lin_idx * lin_c * ck;
                float* sc = cstate + (size_t)c * ck;
                const float* w = cw + (size_t)c * ck;
                float s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
                const int off = slot_off[b];
                const int m   = slot_len[b];
                for (int j = 0; j < m; ++j) {
                    const int t = off + j;
                    s0 = s1; s1 = s2; s2 = s3;
                    s3 = qkv_raw[(size_t)t * lin_c + c];
                    float acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + s3 * w[3];
                    qkv_conv[(size_t)t * lin_c + c] = act_silu(acc);
                }
                sc[0] = s0; sc[1] = s1; sc[2] = s2; sc[3] = s3;
            }
        });

        // Step 2: Per-slot Gated DeltaNet Recurrence + Gated RMSNorm + FUSED L1-hot ActQ8::prepare_block_range!
        auto& aout = scratch.aout; aout.resize((size_t)N * z_dim);
        const int k_base = nk * kd;
        const int v_base = k_base * 2;
        const float q_scale = 1.0f / std::sqrt((float)kd);
        const int total_bh = B * nv;
        const bool fuse_aq_prep = ((vd & 127) == 0) && (nv * vd == z_dim);
        auto& aq       = scratch.aq;       if ((int)aq.size() < N) aq.resize((size_t)N);
        auto& aq_ptrs  = scratch.aq_ptrs;  aq_ptrs.resize((size_t)N);
        auto& sub_ptrs = scratch.sub_ptrs; sub_ptrs.resize((size_t)N);
        for (int t = 0; t < N; ++t) {
            if (fuse_aq_prep) aq[t].init_storage(aout.data() + (size_t)t * z_dim, z_dim);
            aq_ptrs[t]  = &aq[t];
            sub_ptrs[t] = sub_out + (size_t)t * H;
        }

        pool.run([&](int tid, int nt) {
            const int j0 = (tid * total_bh) / nt;
            const int j1 = ((tid + 1) * total_bh) / nt;
            float qn_stk[256], kn_stk[256], vp_stk[256], dl_stk[256], oh_stk[256];
            std::vector<float> qn_d, kn_d, vp_d, dl_d, oh_d;
            float* qn = qn_stk, *kn = kn_stk, *v_pred = vp_stk, *delta = dl_stk, *out_h = oh_stk;
            if (kd > 256 || vd > 256) {
                qn_d.resize(kd); kn_d.resize(kd); vp_d.resize(vd); dl_d.resize(vd); oh_d.resize(vd);
                qn = qn_d.data(); kn = kn_d.data(); v_pred = vp_d.data(); delta = dl_d.data(); out_h = oh_d.data();
            }
            for (int ji = j0; ji < j1; ++ji) {
                const int b  = ji / nv;
                const int hv = ji - b * nv;
                const int hk = hv % nk;
                float* s_layer = views[b].dn_ssm_state->data() + (size_t)L.lin_idx * nv * kd * vd;
                float* S = s_layer + (size_t)hv * kd * vd;
                if (views[b].dn_save_pending && *views[b].dn_save_pending && views[b].auto_base_snap) {
                    float* s_base = views[b].auto_base_snap->ssm_state.data() + (size_t)L.lin_idx * nv * kd * vd;
                    std::memcpy(s_base + (size_t)hv * kd * vd, S, (size_t)kd * vd * sizeof(float));
                }
                const float sa  = L.ssm_a[hv];
                const float dtb = L.ssm_dt_bias[hv];
                const int b0 = (hv * vd) >> 5;
                const int b1 = ((hv + 1) * vd) >> 5;
                const int off = slot_off[b];
                const int m   = slot_len[b];
                for (int j = 0; j < m; ++j) {
                    const int t = off + j;
                    const float a_val = a_all[(size_t)t * nv + hv];
                    const float b_val = b_all[(size_t)t * nv + hv];
                    float x_sp = a_val + dtb;
                    float sp   = (x_sp > 20.0f) ? x_sp : std::log(1.0f + std::exp(x_sp));
                    float decay = std::exp(sp * sa);
                    float beta  = 1.0f / (1.0f + std::exp(-b_val));

                    const float* qb = qkv_conv.data() + (size_t)t * lin_c;
                    const float* qv = qb + (size_t)hk * kd;
                    const float* kv = qb + k_base + (size_t)hk * kd;
                    const float* vv = qb + v_base + (size_t)hv * vd;

                    float q2 = 0.0f, k2 = 0.0f;
                    for (int r = 0; r < kd; ++r) q2 += qv[r] * qv[r];
                    for (int r = 0; r < kd; ++r) k2 += kv[r] * kv[r];
                    const float l2_eps = cfg.gdn_sigmoid_z ? 1e-6f : 1e-12f;
                    float iq = q_scale / std::sqrt(q2 + l2_eps);
                    float ik = 1.0f    / std::sqrt(k2 + l2_eps);
                    for (int r = 0; r < kd; ++r) { qn[r] = qv[r] * iq; kn[r] = kv[r] * ik; }

                    deltanet_update_state_head(S, kd, vd, decay, beta, kn, vv, v_pred, delta, qn, out_h);

                    const float* zv = z_all.data() + (size_t)t * z_dim + (size_t)hv * vd;
                    float* dst = aout.data() + (size_t)t * z_dim + (size_t)hv * vd;
                    deltanet_gated_rmsnorm_vec(out_h, L.ssm_norm.data(), zv, dst, vd, cfg.rms_eps, cfg.gdn_sigmoid_z);
                    if (fuse_aq_prep) {
                        aq[t].prepare_block_range(b0, b1);
                    }
                }
            }
        });

        // Step 3: Shared Output Projection W_ssm_out * aout -> sub_out
        if (!fuse_aq_prep) {
            if (pool.n_threads > 1 && (N >= 16 || (N >= 2 && z_dim >= 4096 && pool.n_threads >= 4))) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < N; t += nt) {
                        aq[t].prepare(aout.data() + (size_t)t * z_dim, z_dim);
                    }
                });
            } else {
                for (int t = 0; t < N; ++t) {
                    aq[t].prepare(aout.data() + (size_t)t * z_dim, z_dim);
                }
            }
        }
        cpu_gemm_batch(pool, L.w_ssm_out, aq_ptrs.data(), N, sub_ptrs.data());
    }

    // =========================================================================
    // GQA / Sliding-Window Full Attention (Qwen3.5/3.6 + Gemma 4)
    // =========================================================================
    void run_attention_layer(const LayerWeights& L, int pos0, int K,
                             const ActQ8* const* xq_ptrs, float* sub_out,
                             size_t replay_base = 0, bool record_replay = true) {
        const int H   = cfg.n_embd;
        const int nq  = cfg.n_head;
        const int nkv = (L.n_head_kv > 0) ? L.n_head_kv : cfg.n_head_kv;
        const int hd  = L.head_dim;
        const int q_stride_per_head = L.has_q_gate ? (hd * 2) : hd;
        const int q_dim = nq * q_stride_per_head;
        const int kv_dim = nkv * hd;
        const float rope_theta = (L.is_sliding && cfg.kind == CpuArchKind::Gemma4MoE)
                               ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
        const int rot_dim = (L.is_sliding && cfg.kind == CpuArchKind::Gemma4MoE) ? hd : cfg.n_rot;
        const float* rfreqs = L.rope_freqs.empty() ? nullptr : L.rope_freqs.data();

        auto& q_all = scratch.q_all; q_all.resize((size_t)K * q_dim);
        auto& k_all = scratch.k_all;
        auto& v_all = scratch.v_all;
        auto& pq = scratch.pq; pq.resize((size_t)K);
        auto& pk = scratch.pk; pk.resize((size_t)K);
        auto& pv = scratch.pv; pv.resize((size_t)K);
        for (int t = 0; t < K; ++t) pq[t] = q_all.data() + (size_t)t * q_dim;

        const bool has_q_bias = ((int)L.q_bias.size() >= q_dim);
        const bool has_k_bias = (L.owns_kv && (int)L.k_bias.size() >= kv_dim);
        const bool has_v_bias = (L.owns_kv && (int)L.v_bias.size() >= kv_dim);
        bool qkv_bias_done = false;

        const auto t_at0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (L.w_qkv_attn.valid()) {
            const int qkv_d = q_dim + 2 * kv_dim;
            auto& fused = scratch.fused_qkv; fused.resize((size_t)K * qkv_d);
            auto& pf = scratch.pf; pf.resize((size_t)K);
            for (int t = 0; t < K; ++t) pf[t] = fused.data() + (size_t)t * qkv_d;
            cpu_gemm_batch(pool, L.w_qkv_attn, xq_ptrs, K, pf.data());
            if (L.owns_kv) { k_all.resize((size_t)K * kv_dim); v_all.resize((size_t)K * kv_dim); }
            for (int t = 0; t < K; ++t) {
                std::memcpy(pq[t], pf[t], (size_t)q_dim * 4);
                if (L.owns_kv) {
                    std::memcpy(k_all.data() + (size_t)t * kv_dim, pf[t] + q_dim, (size_t)kv_dim * 4);
                    std::memcpy(v_all.data() + (size_t)t * kv_dim, pf[t] + q_dim + kv_dim, (size_t)kv_dim * 4);
                }
            }
        } else {
            if (L.owns_kv) {
                k_all.resize((size_t)K * kv_dim);
                v_all.resize((size_t)K * kv_dim);
                for (int t = 0; t < K; ++t) {
                    pk[t] = k_all.data() + (size_t)t * kv_dim;
                    pv[t] = v_all.data() + (size_t)t * kv_dim;
                }
                if (L.w_v.valid()) {
                    if (K <= 9 && (has_q_bias || has_k_bias || has_v_bias)) {
                        // FUSED L1-HOT QKV + BIAS: zero extra barrier, adds bias[r0..r1) while Q/K/V are L1-hot!
                        pool.run([&](int tid, int nt) {
                            cpu_gemm_batch_slice(L.w_q, tid, nt, xq_ptrs, K, pq.data(), false, 1.0f);
                            if (has_q_bias) {
                                int r0 = 0, r1 = 0;
                                gemm_slice_row_range(L.w_q, tid, nt, r0, r1);
                                r1 = std::min(r1, q_dim);
                                const int rlen = r1 - r0;
                                if (rlen > 0) {
                                    const float* qb = L.q_bias.data() + r0;
                                    for (int t = 0; t < K; ++t) vec_add_inplace(pq[t] + r0, qb, rlen);
                                }
                            }
                            cpu_gemm_batch_slice(L.w_k, tid, nt, xq_ptrs, K, pk.data(), false, 1.0f);
                            if (has_k_bias) {
                                int r0 = 0, r1 = 0;
                                gemm_slice_row_range(L.w_k, tid, nt, r0, r1);
                                r1 = std::min(r1, kv_dim);
                                const int rlen = r1 - r0;
                                if (rlen > 0) {
                                    const float* kb = L.k_bias.data() + r0;
                                    for (int t = 0; t < K; ++t) vec_add_inplace(pk[t] + r0, kb, rlen);
                                }
                            }
                            cpu_gemm_batch_slice(L.w_v, tid, nt, xq_ptrs, K, pv.data(), false, 1.0f);
                            if (has_v_bias) {
                                int r0 = 0, r1 = 0;
                                gemm_slice_row_range(L.w_v, tid, nt, r0, r1);
                                r1 = std::min(r1, kv_dim);
                                const int rlen = r1 - r0;
                                if (rlen > 0) {
                                    const float* vb = L.v_bias.data() + r0;
                                    for (int t = 0; t < K; ++t) vec_add_inplace(pv[t] + r0, vb, rlen);
                                }
                            }
                        });
                        qkv_bias_done = true;
                    } else {
                        MultiGemmJob qkv_jobs[3] = { { &L.w_q, pq.data() }, { &L.w_k, pk.data() }, { &L.w_v, pv.data() } };
                        cpu_gemm_batch_multi(pool, qkv_jobs, 3, xq_ptrs, K);
                    }
                } else {
                    MultiGemmJob qk_jobs[2] = { { &L.w_q, pq.data() }, { &L.w_k, pk.data() } };
                    cpu_gemm_batch_multi(pool, qk_jobs, 2, xq_ptrs, K);
                    // Gemma 4 k_eq_v (alternative attention): V = K before K-norm/RoPE
                    std::memcpy(v_all.data(), k_all.data(), (size_t)K * kv_dim * 4);
                }
            } else {
                cpu_gemm_batch(pool, L.w_q, xq_ptrs, K, pq.data());
            }
        }
        if (!qkv_bias_done && L.owns_kv) {
            if (has_k_bias) {
                for (int t = 0; t < K; ++t) vec_add_inplace(k_all.data() + (size_t)t * kv_dim, L.k_bias.data(), kv_dim);
            }
            if (has_v_bias) {
                for (int t = 0; t < K; ++t) vec_add_inplace(v_all.data() + (size_t)t * kv_dim, L.v_bias.data(), kv_dim);
            }
        }
        const bool q_bias_pending = has_q_bias && !qkv_bias_done;
        const auto t_at1 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // Precompute RoPE cos/sin[K, half] (ZERO std::pow!) + K/V norms & KV cache write
        // Q-bias (if pending) + Q-norm + Q-RoPE are FUSED directly into the parallel Attention barrier below!
        auto& kvc = kv_layers[L.kv_idx];
        const int rd = (rfreqs != nullptr) ? hd : std::min(hd, rot_dim > 0 ? rot_dim : hd);
        const int half = rd >> 1;
        const bool rope_hit = (half > 0 &&
                               scratch.rope_cache_pos0 == pos0 &&
                               scratch.rope_cache_K == K &&
                               scratch.rope_cache_half == half &&
                               scratch.rope_cache_theta == rope_theta &&
                               scratch.rope_cache_rfreq == rfreqs &&
                               scratch.rope_cos.size() == (size_t)K * (size_t)half &&
                               scratch.rope_sin.size() == (size_t)K * (size_t)half);
        if (!rope_hit) {
            scratch.rope_cos.resize((size_t)K * (size_t)half);
            scratch.rope_sin.resize((size_t)K * (size_t)half);
            const bool have_inv = ((int)L.rope_inv_freq.size() == half);
            auto fill_rope_tok = [&](int t) {
                const int pos = pos0 + t;
                float* rcos = scratch.rope_cos.data() + (size_t)t * (size_t)half;
                float* rsin = scratch.rope_sin.data() + (size_t)t * (size_t)half;
                if (have_inv) {
                    for (int d = 0; d < half; ++d) {
                        const float inv_f = L.rope_inv_freq[d];
                        if (inv_f == 0.0f) {
                            rcos[d] = 1.0f;
                            rsin[d] = 0.0f;
                        } else {
                            const float ang = (float)pos * inv_f;
                            rcos[d] = std::cos(ang);
                            rsin[d] = std::sin(ang);
                        }
                    }
                } else {
                    for (int d = 0; d < half; ++d) {
                        float inv_f = std::pow(rope_theta, -2.0f * (float)d / (float)rd);
                        if (rfreqs) {
                            float rf = rfreqs[d];
                            if (!std::isfinite(rf) || rf <= 0.0f || rf > 1e8f) {
                                rcos[d] = 1.0f;
                                rsin[d] = 0.0f;
                                continue;
                            }
                            inv_f /= rf;
                        }
                        const float ang = (float)pos * inv_f;
                        rcos[d] = std::cos(ang);
                        rsin[d] = std::sin(ang);
                    }
                }
            };
            if (K >= 16 && pool.n_threads > 1 && half > 0) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < K; t += nt) fill_rope_tok(t);
                });
            } else if (half > 0) {
                for (int t = 0; t < K; ++t) fill_rope_tok(t);
            }
            scratch.rope_cache_pos0  = pos0;
            scratch.rope_cache_K     = K;
            scratch.rope_cache_half  = half;
            scratch.rope_cache_theta = rope_theta;
            scratch.rope_cache_rfreq = rfreqs;
        }

        if (L.owns_kv) {
            auto prep_kv_tok = [&](int t) {
                const float* rcos = scratch.rope_cos.data() + (size_t)t * (size_t)half;
                const float* rsin = scratch.rope_sin.data() + (size_t)t * (size_t)half;
                for (int hk = 0; hk < nkv; ++hk) {
                    float* kh_p = k_all.data() + (size_t)t * kv_dim + (size_t)hk * hd;
                    float* vh_p = v_all.data() + (size_t)t * kv_dim + (size_t)hk * hd;
                    if (!L.k_norm.empty()) rmsnorm_f32(kh_p, L.k_norm.data(), hd, cfg.rms_eps, kh_p);
                    if (cfg.has_v_norm)    rmsnorm_f32(vh_p, nullptr,         hd, cfg.rms_eps, vh_p);
                    if (cfg.use_neox_rope) {
                        for (int d = 0; d < half; ++d) {
                            const float c = rcos[d], s = rsin[d];
                            const float x0 = kh_p[d], x1 = kh_p[d + half];
                            kh_p[d]        = x0 * c - x1 * s;
                            kh_p[d + half] = x0 * s + x1 * c;
                        }
                    } else {
                        for (int d = 0; d < half; ++d) {
                            const float c = rcos[d], s = rsin[d];
                            const float x0 = kh_p[2 * d], x1 = kh_p[2 * d + 1];
                            kh_p[2 * d]     = x0 * c - x1 * s;
                            kh_p[2 * d + 1] = x0 * s + x1 * c;
                        }
                    }
                }
            };
            if (K >= 16 && pool.n_threads > 1) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < K; t += nt) prep_kv_tok(t);
                });
                for (int t = 0; t < K; ++t) {
                    const int pos = pos0 + t;
                    if (pos < kvc.max_slots()) {
                        for (int hk = 0; hk < nkv; ++hk) {
                            const float* kh_p = k_all.data() + (size_t)t * kv_dim + (size_t)hk * hd;
                            const float* vh_p = v_all.data() + (size_t)t * kv_dim + (size_t)hk * hd;
                            kvc.write_head(pos, hk, kh_p, vh_p);
                        }
                        kvc.commit_token(pos);
                    }
                }
            } else {
                for (int t = 0; t < K; ++t) {
                    const int pos = pos0 + t;
                    if (pos < kvc.max_slots()) {
                        prep_kv_tok(t);
                        for (int hk = 0; hk < nkv; ++hk) {
                            const float* kh_p = k_all.data() + (size_t)t * kv_dim + (size_t)hk * hd;
                            const float* vh_p = v_all.data() + (size_t)t * kv_dim + (size_t)hk * hd;
                            kvc.write_head(pos, hk, kh_p, vh_p);
                        }
                        kvc.commit_token(pos);
                    }
                }
            }
        }

        // GQA / SWA Tiered Attention + FUSED Parallel Q-Bias/Q-Norm/Q-RoPE + FUSED L1-hot ActQ8::prepare_block_range!
        const float attn_scale = (cfg.attn_scale_override > 0.0f)
                               ? cfg.attn_scale_override
                               : (1.0f / std::sqrt((float)hd));
        const int g_mul = std::max(1, nq / nkv);
        const int a_dim = nq * hd;
        auto& aout = scratch.aout;
        aout.resize((size_t)K * a_dim);
        const bool fuse_aq_prep = ((hd & 127) == 0);
        auto& aq       = scratch.aq;       if ((int)aq.size() < K) aq.resize((size_t)K);
        auto& aq_ptrs  = scratch.aq_ptrs;  aq_ptrs.resize((size_t)K);
        auto& sub_ptrs = scratch.sub_ptrs; sub_ptrs.resize((size_t)K);
        for (int t = 0; t < K; ++t) {
            if (fuse_aq_prep) aq[t].init_storage(aout.data() + (size_t)t * a_dim, a_dim);
            aq_ptrs[t]  = &aq[t];
            sub_ptrs[t] = sub_out + (size_t)t * H;
        }

        // 1M-Context Native QSA Sparse Indexer: update compressed keys & select top-K token indices BEFORE attention!
        int qsa_n_sparse = 0;
        if (has_qsa_indexers_ && L.owns_kv && L.kv_idx >= 0 &&
            L.kv_idx < (int)qwen4_qsa_indexers_.size() && qwen4_qsa_indexers_[L.kv_idx].enabled &&
            L.kv_idx < (int)auto_base_snap.cur_qsa_states.size()) {
            auto& qsa = qwen4_qsa_indexers_[L.kv_idx];
            auto& qsa_st = auto_base_snap.cur_qsa_states[(size_t)L.kv_idx];
            if (record_replay) {
                qsa_step_ckpts_.resize((size_t)K);
                qsa.step_batch(pool, xq_ptrs, pos0, K, L.rope_inv_freq, cfg.rms_eps,
                               qsa_st, qsa_step_ckpts_.data());
                if (replay_base + (size_t)K <= dn_replay_log.size()) {
                    for (int t = 0; t < K; ++t) {
                        auto& qv = dn_replay_log[replay_base + (size_t)t].qsa_after_step;
                        if (qv.size() != qwen4_qsa_indexers_.size()) qv.resize(qwen4_qsa_indexers_.size());
                        qv[(size_t)L.kv_idx] = qsa_step_ckpts_[(size_t)t];
                    }
                }
            } else {
                qsa.step_batch(pool, xq_ptrs, pos0, K, L.rope_inv_freq, cfg.rms_eps,
                               qsa_st, nullptr);
            }
            qsa_indices_buf_.resize((size_t)K);
            qsa_n_sparse = qsa.select_topk_tokens_batch(
                pool, xq_ptrs, pos0, K, L.rope_inv_freq, cfg.rms_eps,
                qsa_st, qsa_indices_buf_.data());
        }

        pool.run([&](int tid, int nt) {
            const int n_groups_per_kv = std::max(1, std::min(g_mul, (nt + nkv - 1) / nkv));
            const int total_jobs = nkv * n_groups_per_kv;
            const int j0 = (tid * total_jobs) / nt;
            const int j1 = ((tid + 1) * total_jobs) / nt;

            constexpr int MAX_Q_BATCH = 64;
            int          pos_buf[MAX_Q_BATCH];
            const float* qv_buf[MAX_Q_BATCH];
            float*       out_buf[MAX_Q_BATCH];
            const bool   has_q_norm = !L.q_norm.empty();
            const float* qn_w = has_q_norm ? L.q_norm.data() : nullptr;

            auto prep_q_head = [&](int t, int qh, const float* rcos, const float* rsin) -> float* {
                float* qh_p = q_all.data() + (size_t)t * q_dim + (size_t)qh * q_stride_per_head;
                if (q_bias_pending) {
                    vec_add_inplace(qh_p, L.q_bias.data() + (size_t)qh * q_stride_per_head, q_stride_per_head);
                }
                if (has_q_norm) rmsnorm_f32(qh_p, qn_w, hd, cfg.rms_eps, qh_p);
                if (cfg.use_neox_rope) {
                    for (int d = 0; d < half; ++d) {
                        const float c = rcos[d], s = rsin[d];
                        const float x0 = qh_p[d], x1 = qh_p[d + half];
                        qh_p[d]        = x0 * c - x1 * s;
                        qh_p[d + half] = x0 * s + x1 * c;
                    }
                } else {
                    for (int d = 0; d < half; ++d) {
                        const float c = rcos[d], s = rsin[d];
                        const float x0 = qh_p[2 * d], x1 = qh_p[2 * d + 1];
                        qh_p[2 * d]     = x0 * c - x1 * s;
                        qh_p[2 * d + 1] = x0 * s + x1 * c;
                    }
                }
                return qh_p;
            };

            auto apply_q_gate = [&](const float* const* q_list, float* const* o_list, int cnt) {
                if (!L.has_q_gate) return;
                for (int i = 0; i < cnt; ++i) {
                    const float* gv = q_list[i] + hd;
                    float* dst = o_list[i];
                    for (int d = 0; d < hd; ++d) {
                        dst[d] /= (1.0f + std::exp(-gv[d]));
                    }
                }
            };

            for (int ji = j0; ji < j1; ++ji) {
                const int hk = ji / n_groups_per_kv;
                const int g  = ji % n_groups_per_kv;
                const int qh_base = hk * g_mul;
                const int qh_end  = (hk + 1 == nkv) ? nq : std::min(nq, (hk + 1) * g_mul);
                const int g_cnt   = qh_end - qh_base;
                if (g_cnt <= 0) continue;
                const int q0 = qh_base + (g * g_cnt) / n_groups_per_kv;
                const int q1 = qh_base + ((g + 1) * g_cnt) / n_groups_per_kv;
                if (q1 <= q0) continue;

                int n_q = 0;
                auto flush_batch = [&]() {
                    if (n_q == 0) return;
                    if (n_q == 1) {
                        kvc.attend_query_head(pos_buf[0], hk, qv_buf[0], attn_scale,
                                              TieredKvLayerCache::DEFAULT_TOP_COLD_PAGES, out_buf[0]);
                    } else {
                        kvc.attend_query_heads_batch(pos_buf, hk, qv_buf, n_q, attn_scale,
                                                     TieredKvLayerCache::DEFAULT_TOP_COLD_PAGES, out_buf);
                    }
                    apply_q_gate(qv_buf, out_buf, n_q);
                    n_q = 0;
                };
                for (int t = 0; t < K; ++t) {
                    const int pos = pos0 + t;
                    const float* rcos = scratch.rope_cos.data() + (size_t)t * (size_t)half;
                    const float* rsin = scratch.rope_sin.data() + (size_t)t * (size_t)half;
                    if (qsa_n_sparse > 0 && !qsa_indices_buf_[(size_t)t].empty()) {
                        flush_batch();
                        const auto& idx_vec = qsa_indices_buf_[(size_t)t];
                        for (int qs = q0; qs < q1; qs += MAX_Q_BATCH) {
                            const int qe = std::min(q1, qs + MAX_Q_BATCH);
                            int n_sq = 0;
                            for (int qh = qs; qh < qe; ++qh) {
                                qv_buf[n_sq]  = prep_q_head(t, qh, rcos, rsin);
                                out_buf[n_sq] = aout.data() + (size_t)t * a_dim + (size_t)qh * hd;
                                ++n_sq;
                            }
                            kvc.attend_indices_multi_q(
                                hk, qv_buf, n_sq, attn_scale,
                                idx_vec.data(), (int)idx_vec.size(), out_buf);
                            apply_q_gate(qv_buf, out_buf, n_sq);
                        }
                    } else {
                        for (int qh = q0; qh < q1; ++qh) {
                            pos_buf[n_q] = pos;
                            qv_buf[n_q]  = prep_q_head(t, qh, rcos, rsin);
                            out_buf[n_q] = aout.data() + (size_t)t * a_dim + (size_t)qh * hd;
                            if (++n_q == MAX_Q_BATCH) flush_batch();
                        }
                    }
                }
                flush_batch();
                if (fuse_aq_prep) {
                    const int b0 = (q0 * hd) >> 5;
                    const int b1 = (q1 * hd) >> 5;
                    for (int t = 0; t < K; ++t) {
                        aq[t].prepare_block_range(b0, b1);
                    }
                }
            }
        });

        // Output projection W_o * aout -> sub_out (zero extra ActQ8 barrier when hd % 128 == 0!)
        const auto t_at2 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!fuse_aq_prep) {
            if (pool.n_threads > 1 && (K >= 16 || (K >= 2 && a_dim >= 4096 && pool.n_threads >= 4))) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < K; t += nt) {
                        aq[t].prepare(aout.data() + (size_t)t * a_dim, a_dim);
                    }
                });
            } else {
                for (int t = 0; t < K; ++t) {
                    aq[t].prepare(aout.data() + (size_t)t * a_dim, a_dim);
                }
            }
        }
        if ((int)L.o_bias.size() >= H && K <= 9 && L.w_o.valid()) {
            pool.run([&](int tid, int nt) {
                cpu_gemm_batch_slice(L.w_o, tid, nt, aq_ptrs.data(), K, sub_ptrs.data(), false, 1.0f);
                int r0 = 0, r1 = 0;
                gemm_slice_row_range(L.w_o, tid, nt, r0, r1);
                r1 = std::min(r1, H);
                const int rlen = r1 - r0;
                if (rlen > 0) {
                    const float* ob = L.o_bias.data() + r0;
                    for (int t = 0; t < K; ++t) vec_add_inplace(sub_ptrs[t] + r0, ob, rlen);
                }
            });
        } else {
            cpu_gemm_batch(pool, L.w_o, aq_ptrs.data(), K, sub_ptrs.data());
            if ((int)L.o_bias.size() >= H) {
                for (int t = 0; t < K; ++t) vec_add_inplace(sub_ptrs[t], L.o_bias.data(), H);
            }
        }
        if (profile_enabled) {
            const auto t_at3 = std::chrono::steady_clock::now();
            profile.attn_qkv_ms += std::chrono::duration<double, std::milli>(t_at1 - t_at0).count();
            profile.attn_kv_ms  += std::chrono::duration<double, std::milli>(t_at2 - t_at1).count();
            profile.attn_out_ms += std::chrono::duration<double, std::milli>(t_at3 - t_at2).count();
        }
    }

    // Batched Multi-Slot Attention (GQA / SWA): shared QKV & W_o projections across N packed tokens
    // from B slots (each slot b submits M_b >= 1 consecutive tokens at pos_b..pos_b+M_b-1),
    // per-slot RoPE(pos_b + j), per-slot KV write, and causal per-slot TieredKvLayerCache attention!
    void run_attention_layer_multi_slot(const LayerWeights& L, const SlotStepView* views, int B,
                                        const int* slot_off, const int* slot_len, int N,
                                        const ActQ8* const* xq_ptrs, float* sub_out,
                                        const size_t* replay_bases = nullptr) {
        const int H   = cfg.n_embd;
        const int nq  = cfg.n_head;
        const int nkv = (L.n_head_kv > 0) ? L.n_head_kv : cfg.n_head_kv;
        const int hd  = L.head_dim;
        const int q_stride_per_head = L.has_q_gate ? (hd * 2) : hd;
        const int q_dim = nq * q_stride_per_head;
        const int kv_dim = nkv * hd;
        const float rope_theta = (L.is_sliding && cfg.kind == CpuArchKind::Gemma4MoE)
                               ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
        const int rot_dim = (L.is_sliding && cfg.kind == CpuArchKind::Gemma4MoE) ? hd : cfg.n_rot;
        const float* rfreqs = L.rope_freqs.empty() ? nullptr : L.rope_freqs.data();

        auto& q_all = scratch.q_all; q_all.resize((size_t)N * q_dim);
        auto& k_all = scratch.k_all;
        auto& v_all = scratch.v_all;
        auto& pq = scratch.pq; pq.resize((size_t)N);
        auto& pk = scratch.pk; pk.resize((size_t)N);
        auto& pv = scratch.pv; pv.resize((size_t)N);
        for (int t = 0; t < N; ++t) pq[t] = q_all.data() + (size_t)t * q_dim;

        const bool has_q_bias = ((int)L.q_bias.size() >= q_dim);
        const bool has_k_bias = (L.owns_kv && (int)L.k_bias.size() >= kv_dim);
        const bool has_v_bias = (L.owns_kv && (int)L.v_bias.size() >= kv_dim);
        bool qkv_bias_done = false;

        if (L.w_qkv_attn.valid()) {
            const int qkv_d = q_dim + 2 * kv_dim;
            auto& fused = scratch.fused_qkv; fused.resize((size_t)N * qkv_d);
            auto& pf = scratch.pf; pf.resize((size_t)N);
            for (int t = 0; t < N; ++t) pf[t] = fused.data() + (size_t)t * qkv_d;
            cpu_gemm_batch(pool, L.w_qkv_attn, xq_ptrs, N, pf.data());
            if (L.owns_kv) { k_all.resize((size_t)N * kv_dim); v_all.resize((size_t)N * kv_dim); }
            for (int t = 0; t < N; ++t) {
                std::memcpy(pq[t], pf[t], (size_t)q_dim * 4);
                if (L.owns_kv) {
                    std::memcpy(k_all.data() + (size_t)t * kv_dim, pf[t] + q_dim, (size_t)kv_dim * 4);
                    std::memcpy(v_all.data() + (size_t)t * kv_dim, pf[t] + q_dim + kv_dim, (size_t)kv_dim * 4);
                }
            }
        } else {
            if (L.owns_kv) {
                k_all.resize((size_t)N * kv_dim);
                v_all.resize((size_t)N * kv_dim);
                for (int t = 0; t < N; ++t) {
                    pk[t] = k_all.data() + (size_t)t * kv_dim;
                    pv[t] = v_all.data() + (size_t)t * kv_dim;
                }
                if (L.w_v.valid()) {
                    if (N <= 9 && (has_q_bias || has_k_bias || has_v_bias)) {
                        pool.run([&](int tid, int nt) {
                            cpu_gemm_batch_slice(L.w_q, tid, nt, xq_ptrs, N, pq.data(), false, 1.0f);
                            if (has_q_bias) {
                                int r0 = 0, r1 = 0;
                                gemm_slice_row_range(L.w_q, tid, nt, r0, r1);
                                r1 = std::min(r1, q_dim);
                                const int rlen = r1 - r0;
                                if (rlen > 0) {
                                    const float* qb = L.q_bias.data() + r0;
                                    for (int t = 0; t < N; ++t) vec_add_inplace(pq[t] + r0, qb, rlen);
                                }
                            }
                            cpu_gemm_batch_slice(L.w_k, tid, nt, xq_ptrs, N, pk.data(), false, 1.0f);
                            if (has_k_bias) {
                                int r0 = 0, r1 = 0;
                                gemm_slice_row_range(L.w_k, tid, nt, r0, r1);
                                r1 = std::min(r1, kv_dim);
                                const int rlen = r1 - r0;
                                if (rlen > 0) {
                                    const float* kb = L.k_bias.data() + r0;
                                    for (int t = 0; t < N; ++t) vec_add_inplace(pk[t] + r0, kb, rlen);
                                }
                            }
                            cpu_gemm_batch_slice(L.w_v, tid, nt, xq_ptrs, N, pv.data(), false, 1.0f);
                            if (has_v_bias) {
                                int r0 = 0, r1 = 0;
                                gemm_slice_row_range(L.w_v, tid, nt, r0, r1);
                                r1 = std::min(r1, kv_dim);
                                const int rlen = r1 - r0;
                                if (rlen > 0) {
                                    const float* vb = L.v_bias.data() + r0;
                                    for (int t = 0; t < N; ++t) vec_add_inplace(pv[t] + r0, vb, rlen);
                                }
                            }
                        });
                        qkv_bias_done = true;
                    } else {
                        MultiGemmJob qkv_jobs[3] = { { &L.w_q, pq.data() }, { &L.w_k, pk.data() }, { &L.w_v, pv.data() } };
                        cpu_gemm_batch_multi(pool, qkv_jobs, 3, xq_ptrs, N);
                    }
                } else {
                    MultiGemmJob qk_jobs[2] = { { &L.w_q, pq.data() }, { &L.w_k, pk.data() } };
                    cpu_gemm_batch_multi(pool, qk_jobs, 2, xq_ptrs, N);
                    std::memcpy(v_all.data(), k_all.data(), (size_t)N * kv_dim * 4);
                }
            } else {
                cpu_gemm_batch(pool, L.w_q, xq_ptrs, N, pq.data());
            }
        }
        if (!qkv_bias_done && L.owns_kv) {
            if (has_k_bias) {
                for (int t = 0; t < N; ++t) vec_add_inplace(k_all.data() + (size_t)t * kv_dim, L.k_bias.data(), kv_dim);
            }
            if (has_v_bias) {
                for (int t = 0; t < N; ++t) vec_add_inplace(v_all.data() + (size_t)t * kv_dim, L.v_bias.data(), kv_dim);
            }
        }
        const bool q_bias_pending = has_q_bias && !qkv_bias_done;

        // Per-slot precomputed RoPE[N, half] + K/V norms & per-slot sequential KV write (pos_b .. pos_b+M_b-1)
        // Q-bias (if pending) + Q-norm + Q-RoPE are FUSED into the parallel Attention barrier below!
        const int rd = (rfreqs != nullptr) ? hd : std::min(hd, rot_dim > 0 ? rot_dim : hd);
        const int half = rd >> 1;
        scratch.rope_cache_pos0 = -1; // Multi-slot positions vary per slot; invalidate solo RoPE cache!
        scratch.rope_cos.resize((size_t)N * (size_t)half);
        scratch.rope_sin.resize((size_t)N * (size_t)half);
        const bool have_inv = ((int)L.rope_inv_freq.size() == half);
        for (int b = 0; b < B; ++b) {
            auto& kvc = (*views[b].kv_layers)[L.kv_idx];
            const int off = slot_off[b];
            const int m   = slot_len[b];
            for (int j = 0; j < m; ++j) {
                const int t   = off + j;
                const int pos = views[b].pos + j;
                float* rcos = scratch.rope_cos.data() + (size_t)t * (size_t)half;
                float* rsin = scratch.rope_sin.data() + (size_t)t * (size_t)half;
                if (have_inv) {
                    for (int d = 0; d < half; ++d) {
                        const float inv_f = L.rope_inv_freq[d];
                        if (inv_f == 0.0f) {
                            rcos[d] = 1.0f;
                            rsin[d] = 0.0f;
                        } else {
                            const float ang = (float)pos * inv_f;
                            rcos[d] = std::cos(ang);
                            rsin[d] = std::sin(ang);
                        }
                    }
                } else {
                    for (int d = 0; d < half; ++d) {
                        float inv_f = std::pow(rope_theta, -2.0f * (float)d / (float)rd);
                        if (rfreqs) {
                            float rf = rfreqs[d];
                            if (!std::isfinite(rf) || rf <= 0.0f || rf > 1e8f) {
                                rcos[d] = 1.0f;
                                rsin[d] = 0.0f;
                                continue;
                            }
                            inv_f /= rf;
                        }
                        const float ang = (float)pos * inv_f;
                        rcos[d] = std::cos(ang);
                        rsin[d] = std::sin(ang);
                    }
                }
                if (L.owns_kv && pos < kvc.max_slots()) {
                    for (int hk = 0; hk < nkv; ++hk) {
                        float* kh_p = k_all.data() + (size_t)t * kv_dim + (size_t)hk * hd;
                        float* vh_p = v_all.data() + (size_t)t * kv_dim + (size_t)hk * hd;
                        if (!L.k_norm.empty()) rmsnorm_f32(kh_p, L.k_norm.data(), hd, cfg.rms_eps, kh_p);
                        if (cfg.has_v_norm)    rmsnorm_f32(vh_p, nullptr,         hd, cfg.rms_eps, vh_p);
                        if (cfg.use_neox_rope) {
                            for (int d = 0; d < half; ++d) {
                                const float c = rcos[d], s = rsin[d];
                                const float x0 = kh_p[d], x1 = kh_p[d + half];
                                kh_p[d]        = x0 * c - x1 * s;
                                kh_p[d + half] = x0 * s + x1 * c;
                            }
                        } else {
                            for (int d = 0; d < half; ++d) {
                                const float c = rcos[d], s = rsin[d];
                                const float x0 = kh_p[2 * d], x1 = kh_p[2 * d + 1];
                                kh_p[2 * d]     = x0 * c - x1 * s;
                                kh_p[2 * d + 1] = x0 * s + x1 * c;
                            }
                        }
                        kvc.write_head(pos, hk, kh_p, vh_p);
                    }
                    kvc.commit_token(pos);
                }
            }
        }

        // Per-slot Causal Tiered Attention (M_b tokens share KV reads within each slot b!)
        // + FUSED Parallel Q-Bias/Q-Norm/Q-RoPE + FUSED L1-hot ActQ8::prepare_block_range!
        const float attn_scale = (cfg.attn_scale_override > 0.0f)
                               ? cfg.attn_scale_override
                               : (1.0f / std::sqrt((float)hd));
        const int g_mul = std::max(1, nq / nkv);
        const int a_dim = nq * hd;
        auto& aout = scratch.aout;
        aout.resize((size_t)N * a_dim);
        const bool fuse_aq_prep = ((hd & 127) == 0);
        auto& aq       = scratch.aq;       if ((int)aq.size() < N) aq.resize((size_t)N);
        auto& aq_ptrs  = scratch.aq_ptrs;  aq_ptrs.resize((size_t)N);
        auto& sub_ptrs = scratch.sub_ptrs; sub_ptrs.resize((size_t)N);
        for (int t = 0; t < N; ++t) {
            if (fuse_aq_prep) aq[t].init_storage(aout.data() + (size_t)t * a_dim, a_dim);
            aq_ptrs[t]  = &aq[t];
            sub_ptrs[t] = sub_out + (size_t)t * H;
        }

        // 1M-Context Native QSA Sparse Indexer (per-slot isolated states, BEFORE attention!)
        int qsa_n_sparse = 0;
        if (has_qsa_indexers_ && L.owns_kv && L.kv_idx >= 0 &&
            L.kv_idx < (int)qwen4_qsa_indexers_.size() && qwen4_qsa_indexers_[L.kv_idx].enabled) {
            auto& qsa = qwen4_qsa_indexers_[L.kv_idx];
            qsa_indices_buf_.resize((size_t)N);
            for (int b = 0; b < B; ++b) {
                const int off = slot_off[b];
                const int m   = slot_len[b];
                if (!views[b].auto_base_snap ||
                    L.kv_idx >= (int)views[b].auto_base_snap->cur_qsa_states.size()) {
                    for (int j = 0; j < m; ++j) qsa_indices_buf_[(size_t)(off + j)].clear();
                    continue;
                }
                auto& qsa_st = views[b].auto_base_snap->cur_qsa_states[(size_t)L.kv_idx];
                qsa_step_ckpts_.resize((size_t)m);
                qsa.step_batch(pool, xq_ptrs + off, views[b].pos, m, L.rope_inv_freq, cfg.rms_eps,
                               qsa_st, qsa_step_ckpts_.data());
                if (views[b].dn_replay_log && replay_bases) {
                    const size_t rb = replay_bases[b];
                    if (rb + (size_t)m <= views[b].dn_replay_log->size()) {
                        for (int j = 0; j < m; ++j) {
                            auto& qv = (*views[b].dn_replay_log)[rb + (size_t)j].qsa_after_step;
                            if (qv.size() != qwen4_qsa_indexers_.size()) qv.resize(qwen4_qsa_indexers_.size());
                            qv[(size_t)L.kv_idx] = qsa_step_ckpts_[(size_t)j];
                        }
                    }
                }
                qsa_n_sparse += qsa.select_topk_tokens_batch(
                    pool, xq_ptrs + off, views[b].pos, m, L.rope_inv_freq, cfg.rms_eps,
                    qsa_st, qsa_indices_buf_.data() + off);
            }
        }

        pool.run([&](int tid, int nt) {
            const int total_kv_heads = B * nkv;
            const int n_groups_per_kv = std::max(1, std::min(g_mul, (nt + total_kv_heads - 1) / total_kv_heads));
            const int total_jobs = total_kv_heads * n_groups_per_kv;
            const int j0 = (tid * total_jobs) / nt;
            const int j1 = ((tid + 1) * total_jobs) / nt;

            constexpr int MAX_Q_BATCH = 64;
            int          pos_buf[MAX_Q_BATCH];
            const float* qv_buf[MAX_Q_BATCH];
            float*       out_buf[MAX_Q_BATCH];
            const bool   has_q_norm = !L.q_norm.empty();
            const float* qn_w = has_q_norm ? L.q_norm.data() : nullptr;

            auto prep_q_head = [&](int t, int qh, const float* rcos, const float* rsin) -> float* {
                float* qh_p = q_all.data() + (size_t)t * q_dim + (size_t)qh * q_stride_per_head;
                if (q_bias_pending) {
                    vec_add_inplace(qh_p, L.q_bias.data() + (size_t)qh * q_stride_per_head, q_stride_per_head);
                }
                if (has_q_norm) rmsnorm_f32(qh_p, qn_w, hd, cfg.rms_eps, qh_p);
                if (cfg.use_neox_rope) {
                    for (int d = 0; d < half; ++d) {
                        const float c = rcos[d], s = rsin[d];
                        const float x0 = qh_p[d], x1 = qh_p[d + half];
                        qh_p[d]        = x0 * c - x1 * s;
                        qh_p[d + half] = x0 * s + x1 * c;
                    }
                } else {
                    for (int d = 0; d < half; ++d) {
                        const float c = rcos[d], s = rsin[d];
                        const float x0 = qh_p[2 * d], x1 = qh_p[2 * d + 1];
                        qh_p[2 * d]     = x0 * c - x1 * s;
                        qh_p[2 * d + 1] = x0 * s + x1 * c;
                    }
                }
                return qh_p;
            };

            auto apply_q_gate = [&](const float* const* q_list, float* const* o_list, int cnt) {
                if (!L.has_q_gate) return;
                for (int i = 0; i < cnt; ++i) {
                    const float* gv = q_list[i] + hd;
                    float* dst = o_list[i];
                    for (int d = 0; d < hd; ++d) {
                        dst[d] /= (1.0f + std::exp(-gv[d]));
                    }
                }
            };

            for (int ji = j0; ji < j1; ++ji) {
                const int kv_slot = ji / n_groups_per_kv;
                const int g       = ji % n_groups_per_kv;
                const int b       = kv_slot / nkv;
                const int hk      = kv_slot % nkv;
                const int qh_base = hk * g_mul;
                const int qh_end  = (hk + 1 == nkv) ? nq : std::min(nq, (hk + 1) * g_mul);
                const int g_cnt   = qh_end - qh_base;
                if (g_cnt <= 0) continue;
                const int q0 = qh_base + (g * g_cnt) / n_groups_per_kv;
                const int q1 = qh_base + ((g + 1) * g_cnt) / n_groups_per_kv;
                if (q1 <= q0) continue;

                const auto& kvc = (*views[b].kv_layers)[L.kv_idx];
                const int off   = slot_off[b];
                const int m     = slot_len[b];
                int n_q = 0;
                auto flush_batch = [&]() {
                    if (n_q == 0) return;
                    if (n_q == 1) {
                        kvc.attend_query_head(pos_buf[0], hk, qv_buf[0], attn_scale,
                                              TieredKvLayerCache::DEFAULT_TOP_COLD_PAGES, out_buf[0]);
                    } else {
                        kvc.attend_query_heads_batch(pos_buf, hk, qv_buf, n_q, attn_scale,
                                                     TieredKvLayerCache::DEFAULT_TOP_COLD_PAGES, out_buf);
                    }
                    apply_q_gate(qv_buf, out_buf, n_q);
                    n_q = 0;
                };
                for (int j = 0; j < m; ++j) {
                    const int t   = off + j;
                    const int pos = views[b].pos + j;
                    const float* rcos = scratch.rope_cos.data() + (size_t)t * (size_t)half;
                    const float* rsin = scratch.rope_sin.data() + (size_t)t * (size_t)half;
                    if (qsa_n_sparse > 0 && !qsa_indices_buf_[(size_t)t].empty()) {
                        flush_batch();
                        const auto& idx_vec = qsa_indices_buf_[(size_t)t];
                        for (int qs = q0; qs < q1; qs += MAX_Q_BATCH) {
                            const int qe = std::min(q1, qs + MAX_Q_BATCH);
                            int n_sq = 0;
                            for (int qh = qs; qh < qe; ++qh) {
                                qv_buf[n_sq]  = prep_q_head(t, qh, rcos, rsin);
                                out_buf[n_sq] = aout.data() + (size_t)t * a_dim + (size_t)qh * hd;
                                ++n_sq;
                            }
                            kvc.attend_indices_multi_q(
                                hk, qv_buf, n_sq, attn_scale,
                                idx_vec.data(), (int)idx_vec.size(), out_buf);
                            apply_q_gate(qv_buf, out_buf, n_sq);
                        }
                    } else {
                        for (int qh = q0; qh < q1; ++qh) {
                            pos_buf[n_q] = pos;
                            qv_buf[n_q]  = prep_q_head(t, qh, rcos, rsin);
                            out_buf[n_q] = aout.data() + (size_t)t * a_dim + (size_t)qh * hd;
                            if (++n_q == MAX_Q_BATCH) flush_batch();
                        }
                    }
                }
                flush_batch();
                if (fuse_aq_prep) {
                    const int b0 = (q0 * hd) >> 5;
                    const int b1 = (q1 * hd) >> 5;
                    for (int j = 0; j < m; ++j) {
                        aq[off + j].prepare_block_range(b0, b1);
                    }
                }
            }
        });

        // Shared Output Projection W_o * aout -> sub_out
        if (!fuse_aq_prep) {
            if (pool.n_threads > 1 && (N >= 16 || (N >= 2 && a_dim >= 4096 && pool.n_threads >= 4))) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < N; t += nt) {
                        aq[t].prepare(aout.data() + (size_t)t * a_dim, a_dim);
                    }
                });
            } else {
                for (int t = 0; t < N; ++t) {
                    aq[t].prepare(aout.data() + (size_t)t * a_dim, a_dim);
                }
            }
        }
        if ((int)L.o_bias.size() >= H && N <= 9 && L.w_o.valid()) {
            pool.run([&](int tid, int nt) {
                cpu_gemm_batch_slice(L.w_o, tid, nt, aq_ptrs.data(), N, sub_ptrs.data(), false, 1.0f);
                int r0 = 0, r1 = 0;
                gemm_slice_row_range(L.w_o, tid, nt, r0, r1);
                r1 = std::min(r1, H);
                const int rlen = r1 - r0;
                if (rlen > 0) {
                    const float* ob = L.o_bias.data() + r0;
                    for (int t = 0; t < N; ++t) vec_add_inplace(sub_ptrs[t] + r0, ob, rlen);
                }
            });
        } else {
            cpu_gemm_batch(pool, L.w_o, aq_ptrs.data(), N, sub_ptrs.data());
            if ((int)L.o_bias.size() >= H) {
                for (int t = 0; t < N; ++t) vec_add_inplace(sub_ptrs[t], L.o_bias.data(), H);
            }
        }
    }

    // =========================================================================
    // Softmax & Sigmoid Top-K Router Helpers
    // =========================================================================
    void route_sigmoid_topk(const float* rlog, int NE, int TK, bool norm_w,
                            float scale_factor, const float* exp_probs_b,
                            int* out_ids, float* out_wts) const {
        float probs_stk[512];
        std::vector<float> probs_dyn;
        float* probs = probs_stk;
        std::pair<float, int> sc_stk[512];
        std::vector<std::pair<float, int>> sc_dyn;
        std::pair<float, int>* sc = sc_stk;
        if (NE > 512) {
            probs_dyn.resize((size_t)NE); probs = probs_dyn.data();
            sc_dyn.resize((size_t)NE);    sc = sc_dyn.data();
        }
        for (int e = 0; e < NE; ++e) {
            const float p = 1.0f / (1.0f + fast_exp_clamped_f32(-rlog[e]));
            probs[e] = p;
            const float sel = exp_probs_b ? (p + exp_probs_b[e]) : p;
            sc[e] = {sel, e};
        }
        std::partial_sort(sc, sc + TK, sc + NE, [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        double sum_w = 0.0;
        for (int k = 0; k < TK; ++k) sum_w += (double)probs[sc[k].second];
        const double inv = norm_w ? (1.0 / std::max(1e-12, sum_w)) : 1.0;
        for (int k = 0; k < TK; ++k) {
            const int eid = sc[k].second;
            out_ids[k] = eid;
            out_wts[k] = (float)((double)probs[eid] * inv) * scale_factor;
        }
    }

    void route_softmax_topk(const float* rlog, int NE, int TK, bool norm_w,
                            float scale_factor, const float* per_exp_scale,
                            int* out_ids, float* out_wts) const {
        float mx = -1e30f;
        for (int e = 0; e < NE; ++e) if (rlog[e] > mx) mx = rlog[e];
        std::pair<float, int> sc_stk[512];
        std::vector<std::pair<float, int>> sc_dyn;
        std::pair<float, int>* sc = sc_stk;
        if (NE > 512) { sc_dyn.resize((size_t)NE); sc = sc_dyn.data(); }
        double total_exp = 0.0;
        for (int e = 0; e < NE; ++e) {
            float v = std::exp(rlog[e] - mx);
            sc[e] = {v, e};
            total_exp += v;
        }
        std::partial_sort(sc, sc + TK, sc + NE, [](const auto& a, const auto& b){ return a.first > b.first; });
        double denom = 0.0;
        if (norm_w) {
            for (int k = 0; k < TK; ++k) denom += sc[k].first;
        } else {
            denom = total_exp;
        }
        double inv = 1.0 / std::max(1e-12, denom);
        for (int k = 0; k < TK; ++k) {
            int eid = sc[k].second;
            float w = (float)(sc[k].first * inv) * scale_factor;
            if (per_exp_scale) w *= per_exp_scale[eid];
            out_ids[k] = eid;
            out_wts[k] = w;
        }
    }

    ExpertWeightSlice make_expert_slice(const LayerWeights& L, int eid) const {
        ExpertWeightSlice ew;
        ew.gate_type = L.gate_type;
        ew.up_type   = L.up_type;
        ew.down_type = L.down_type;
        ew.gate_rb   = L.gate_rb;
        ew.up_rb     = L.up_rb;
        ew.down_rb   = L.down_rb;
        if (L.is_coachwhip_packed) {
            const uint8_t* base = L.exps_packed_base + (size_t)eid * L.packed_exp_stride;
            ew.gate = base;
            ew.up   = base + L.gate_exp_bytes;
            ew.down = base + L.gate_exp_bytes + L.up_exp_bytes;
        } else if (L.has_fused_gate_up) {
            const uint8_t* gu = L.exps_packed_base + (size_t)eid * L.packed_exp_stride;
            ew.gate = gu;
            ew.up   = gu + L.gate_exp_bytes;
            ew.down = L.exps_down_base + (size_t)eid * L.down_exp_bytes;
        } else if (L.has_split_exps) {
            ew.gate = L.split_exps_gate[(size_t)eid];
            ew.up   = L.split_exps_up[(size_t)eid];
            ew.down = L.split_exps_down[(size_t)eid];
        } else {
            ew.gate = L.exps_gate_base + (size_t)eid * L.gate_exp_bytes;
            ew.up   = L.exps_up_base   + (size_t)eid * L.up_exp_bytes;
            ew.down = L.exps_down_base + (size_t)eid * L.down_exp_bytes;
        }
        return ew;
    }

    // =========================================================================
    // Qwen3.5 / Qwen3.6 / GLM-4.5 Post-Norm + Fused (Router + Shared Gate/Up + L1-hot SiLU) +
    // Work-Balanced (Routed MoE + Shared Down) — zero high-core straggler stall!
    // =========================================================================
    void run_qwen_moe_layer(const LayerWeights& L, int K, float* h, float* sub, float* xn,
                            float* rlog, std::vector<ActQ8>& xq,
                            std::vector<const ActQ8*>& xq_ptrs, std::vector<float*>& y_ptrs,
                            int max_experts_override = -1,
                            bool fuse_attn_residual = false,
                            bool skip_post_norm = false,
                            bool skip_residual_add = false) {
        const int H = cfg.n_embd;
        const int ne_stride = std::max(1, cfg.n_expert);
        const bool use_routed = L.is_moe && (max_experts_override != 0);
        const int raw_tk = (max_experts_override > 0) ? std::min(cfg.n_expert_used, max_experts_override) : cfg.n_expert_used;
        auto prep_post_attn_tok = [&](int t) {
            float* st = sub + (size_t)t * H;
            if (!skip_post_norm) {
                float* ht  = h + (size_t)t * H;
                float* xnt = xn + (size_t)t * H;
                if (fuse_attn_residual) {
                    vec_add_inplace(ht, st, H);
                }
                rmsnorm_f32(ht, L.post_attn_norm.data(), H, cfg.rms_eps, xnt);
                xq[t].prepare(xnt, H);
            }
            // Routed MoE zeroes `sub` L1-locally inside Stage 2 (`zero_out_in_stage2 = true`)!
            if (!use_routed) std::memset(st, 0, (size_t)H * sizeof(float));
            xq_ptrs[t] = &xq[t];
            y_ptrs[t]  = rlog + (size_t)t * ne_stride;
        };
        if (should_parallel_tokens(K, H)) {
            pool.run([&](int tid, int nt) {
                for (int t = tid; t < K; t += nt) prep_post_attn_tok(t);
            });
        } else {
            for (int t = 0; t < K; ++t) prep_post_attn_tok(t);
        }

        if (use_routed && L.has_shared_expert) {
            // FUSED PATH: Barrier 1 computes w_router + w_sh_gate + w_sh_up + L1-hot SIMD SiLU*up!
            const int SI = L.w_sh_gate.N;
            const bool has_sh_gate = !L.sh_gate_inp.empty();
            const int64_t sh_down_elems = (int64_t)L.w_sh_down.N * (int64_t)L.w_sh_down.K;
            const bool overlap_sh_down = (K <= 8) && (pool.n_threads <= 16) && (sh_down_elems <= 2097152LL);
            auto& sg = scratch.sg; sg.resize((size_t)K * SI);
            auto& su = scratch.su; su.resize((size_t)K * SI);
            auto& pg = scratch.pg; pg.resize((size_t)K);
            auto& pu = scratch.pu; pu.resize((size_t)K);
            auto& pd = scratch.pd; pd.resize((size_t)K);
            const bool need_sd = overlap_sh_down || has_sh_gate;
            if (need_sd) scratch.sd.resize((size_t)K * H);
            for (int t = 0; t < K; ++t) {
                pg[t] = sg.data() + (size_t)t * SI;
                pu[t] = su.data() + (size_t)t * SI;
                pd[t] = need_sd ? (scratch.sd.data() + (size_t)t * H) : (sub + (size_t)t * H);
            }
            const auto t_sh0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool both_raw = (!L.w_sh_gate.repacked && !L.w_sh_up.repacked);
            const bool both_rep = (L.w_sh_gate.repacked && L.w_sh_gate.repacked->valid() &&
                                   L.w_sh_up.repacked   && L.w_sh_up.repacked->valid());
            const bool fuse_act = (K <= 9) && (both_raw || both_rep);
            if (fuse_act) {
                pool.run([&](int tid, int nt) {
                    cpu_gemm_batch_slice(L.w_router,  tid, nt, xq_ptrs.data(), K, y_ptrs.data(), false, 1.0f);
                    cpu_gemm_batch_slice(L.w_sh_gate, tid, nt, xq_ptrs.data(), K, pg.data(),     false, 1.0f);
                    cpu_gemm_batch_slice(L.w_sh_up,   tid, nt, xq_ptrs.data(), K, pu.data(),     false, 1.0f);
                    int r0 = 0, r1 = 0;
                    gemm_slice_row_range(L.w_sh_gate, tid, nt, r0, r1);
                    const int rlen = r1 - r0;
                    if (rlen > 0) {
                        for (int t = 0; t < K; ++t) {
                            vec_silu_mul_inplace(pg[t] + r0, pu[t] + r0, rlen);
                        }
                    }
                });
            } else {
                MultiGemmJob jobs[3] = {
                    { &L.w_router,  y_ptrs.data() },
                    { &L.w_sh_gate, pg.data()     },
                    { &L.w_sh_up,   pu.data()     }
                };
                cpu_gemm_batch_multi(pool, jobs, 3, xq_ptrs.data(), K);
                if (pool.n_threads > 1 && K >= 4) {
                    pool.run([&](int tid, int nt) {
                        for (int t = tid; t < K; t += nt) vec_silu_mul_inplace(pg[t], pu[t], SI);
                    });
                } else {
                    for (int t = 0; t < K; ++t) vec_silu_mul_inplace(pg[t], pu[t], SI);
                }
            }
            const auto t_sh1 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            // Route top-K + quantize shared expert intermediate + precompute optional per-token shared gate scalar
            const int TK = std::min(cfg.n_expert, raw_tk);
            auto& eids = scratch.eids; eids.resize((size_t)K * TK);
            auto& ewts = scratch.ewts; ewts.resize((size_t)K * TK);
            auto& mq      = scratch.mq;      if ((int)mq.size() < K) mq.resize((size_t)K);
            auto& mq_ptrs = scratch.mq_ptrs; mq_ptrs.resize((size_t)K);
            const float* rbias = ((int)L.exp_probs_b.size() >= cfg.n_expert) ? L.exp_probs_b.data() : nullptr;
            float sh_sc_stk[64];
            std::vector<float> sh_sc_dyn;
            float* sh_sc_arr = sh_sc_stk;
            if (has_sh_gate && K > 64) { sh_sc_dyn.resize((size_t)K); sh_sc_arr = sh_sc_dyn.data(); }
            for (int t = 0; t < K; ++t) {
                if (cfg.router_sigmoid) {
                    route_sigmoid_topk(rlog + (size_t)t * cfg.n_expert, cfg.n_expert, TK,
                                       cfg.norm_topk_prob, cfg.routed_scaling_factor, rbias,
                                       eids.data() + (size_t)t * TK, ewts.data() + (size_t)t * TK);
                } else {
                    route_softmax_topk(rlog + (size_t)t * cfg.n_expert, cfg.n_expert, TK,
                                       cfg.norm_topk_prob, cfg.routed_scaling_factor, nullptr,
                                       eids.data() + (size_t)t * TK, ewts.data() + (size_t)t * TK);
                }
                if (has_sh_gate) {
                    float dot = 0.0f;
                    const float* xt = xn + (size_t)t * H;
                    for (int i = 0; i < H; ++i) dot += L.sh_gate_inp[i] * xt[i];
                    sh_sc_arr[t] = 1.0f / (1.0f + std::exp(-dot));
                }
            }
            if (should_parallel_tokens(K, SI)) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < K; t += nt) {
                        mq[t].prepare(pg[t], SI);
                        mq_ptrs[t] = &mq[t];
                    }
                });
            } else {
                for (int t = 0; t < K; ++t) {
                    mq[t].prepare(pg[t], SI);
                    mq_ptrs[t] = &mq[t];
                }
            }

            // Stage-2 Barrier Fusion (Universal for ALL Shared-Expert MoEs: GLM-4.5, Qwen3.5/3.6, DeepSeek-V3):
            //   - Reuses prequantized `xq.data()` (zero redundant ActQ8::prepare barrier!)
            //   - Zeroes `sub[:, h0..h1)` L1-locally inside Stage 2 (`zero_out_in_stage2 = true`)
            //   - Fuses `w_sh_down[h0..h1)` + `sh_sc` + `h += sub` directly into Stage 2 while `sub` is L1d-hot!
            const auto t_moe0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (overlap_sh_down) {
                cpu_moe_experts_batched(
                    pool, K, H, cfg.n_ff_exp, TK, false /*SwiGLU*/,
                    xn, eids.data(), ewts.data(), sub,
                    [&](int eid) { return make_expert_slice(L, eid); },
                    moe_scratch,
                    [&]() {
                        cpu_gemm_batch_slice(L.w_sh_down, 0, 1, mq_ptrs.data(), K, pd.data(), false, 1.0f);
                    },
                    xq.data(),
                    [&](int /*tid*/, int /*ntr*/, int h0, int h1) {
                        const int hlen = h1 - h0;
                        if (hlen <= 0) return;
                        for (int t = 0; t < K; ++t) {
                            float* st = sub + (size_t)t * H + h0;
                            vec_add_inplace(st, pd[t] + h0, hlen, has_sh_gate ? sh_sc_arr[t] : 1.0f);
                            if (!skip_residual_add) vec_add_inplace(h + (size_t)t * H + h0, st, hlen);
                        }
                    },
                    /*zero_out_in_stage2=*/true);
            } else {
                cpu_moe_experts_batched(
                    pool, K, H, cfg.n_ff_exp, TK, false /*SwiGLU*/,
                    xn, eids.data(), ewts.data(), sub,
                    [&](int eid) { return make_expert_slice(L, eid); },
                    moe_scratch,
                    nullptr,
                    xq.data(),
                    [&](int /*tid*/, int /*ntr*/, int h0, int h1) {
                        const int hlen = h1 - h0;
                        if (hlen <= 0) return;
                        if (!has_sh_gate) {
                            // Accumulate w_sh_down[h0..h1) directly into L1d-hot `sub` (zero intermediate `sd` traffic!)
                            cpu_gemm_batch_row_range(L.w_sh_down, h0, h1, mq_ptrs.data(), K, pd.data(), /*add_to_out=*/true, 1.0f);
                            if (!skip_residual_add) {
                                for (int t = 0; t < K; ++t) {
                                    vec_add_inplace(h + (size_t)t * H + h0, sub + (size_t)t * H + h0, hlen);
                                }
                            }
                        } else {
                            cpu_gemm_batch_row_range(L.w_sh_down, h0, h1, mq_ptrs.data(), K, pd.data(), /*add_to_out=*/false, 1.0f);
                            for (int t = 0; t < K; ++t) {
                                float* st = sub + (size_t)t * H + h0;
                                vec_add_inplace(st, pd[t] + h0, hlen, sh_sc_arr[t]);
                                if (!skip_residual_add) vec_add_inplace(h + (size_t)t * H + h0, st, hlen);
                            }
                        }
                    },
                    /*zero_out_in_stage2=*/true);
            }
            if (profile_enabled) {
                const auto t_moe1 = std::chrono::steady_clock::now();
                profile.shared_mlp_ms += std::chrono::duration<double, std::milli>(t_sh1 - t_sh0).count();
                profile.moe_experts_ms += std::chrono::duration<double, std::milli>(t_moe1 - t_moe0).count();
                profile.moe_layer_calls++;
                profile.moe_unique_experts_sum += (uint64_t)moe_scratch.groups.size();
            }
            return;
        }

        // 1. Routed MoE only (zero shared expert: fuse `h += sub` directly into Stage 2!)
        if (use_routed) {
            const auto t_r0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            cpu_gemm_batch(pool, L.w_router, xq_ptrs.data(), K, y_ptrs.data());
            const auto t_r1 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const int TK = std::min(cfg.n_expert, raw_tk);
            auto& eids = scratch.eids; eids.resize((size_t)K * TK);
            auto& ewts = scratch.ewts; ewts.resize((size_t)K * TK);
            for (int t = 0; t < K; ++t) {
                if (cfg.router_sigmoid) {
                    const float* rbias = ((int)L.exp_probs_b.size() >= cfg.n_expert) ? L.exp_probs_b.data() : nullptr;
                    route_sigmoid_topk(rlog + (size_t)t * cfg.n_expert, cfg.n_expert, TK,
                                       cfg.norm_topk_prob, cfg.routed_scaling_factor, rbias,
                                       eids.data() + (size_t)t * TK, ewts.data() + (size_t)t * TK);
                } else {
                    route_softmax_topk(rlog + (size_t)t * cfg.n_expert, cfg.n_expert, TK,
                                       cfg.norm_topk_prob, cfg.routed_scaling_factor, nullptr,
                                       eids.data() + (size_t)t * TK, ewts.data() + (size_t)t * TK);
                }
            }
            cpu_moe_experts_batched(
                pool, K, H, cfg.n_ff_exp, TK, false /*SwiGLU*/,
                xn, eids.data(), ewts.data(), sub,
                [&](int eid) { return make_expert_slice(L, eid); },
                moe_scratch,
                nullptr,
                xq.data(),
                [&](int /*tid*/, int /*ntr*/, int h0, int h1) {
                    if (skip_residual_add) return;
                    const int hlen = h1 - h0;
                    if (hlen <= 0) return;
                    for (int t = 0; t < K; ++t) {
                        vec_add_inplace(h + (size_t)t * H + h0, sub + (size_t)t * H + h0, hlen);
                    }
                },
                /*zero_out_in_stage2=*/true);
            if (profile_enabled) {
                const auto t_m1 = std::chrono::steady_clock::now();
                profile.router_ms += std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();
                profile.moe_experts_ms += std::chrono::duration<double, std::milli>(t_m1 - t_r1).count();
                profile.moe_layer_calls++;
                profile.moe_unique_experts_sum += (uint64_t)moe_scratch.groups.size();
            }
            return;
        }

        // 2. Dense FFN only (e.g. GLM-4.5 leading dense layers or Qwen3.5-0.8B draft model)
        if (L.has_shared_expert) {
            const int SI = L.w_sh_gate.N;
            auto& sg = scratch.sg; sg.resize((size_t)K * SI);
            auto& su = scratch.su; su.resize((size_t)K * SI);
            auto& sd = scratch.sd; sd.resize((size_t)K * H);
            auto& pg = scratch.pg; pg.resize((size_t)K);
            auto& pu = scratch.pu; pu.resize((size_t)K);
            auto& pd = scratch.pd; pd.resize((size_t)K);
            for (int t = 0; t < K; ++t) {
                pg[t] = sg.data() + (size_t)t * SI;
                pu[t] = su.data() + (size_t)t * SI;
                pd[t] = sd.data() + (size_t)t * H;
            }
            const auto t_d0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool both_raw = (!L.w_sh_gate.repacked && !L.w_sh_up.repacked);
            const bool both_rep = (L.w_sh_gate.repacked && L.w_sh_gate.repacked->valid() &&
                                   L.w_sh_up.repacked   && L.w_sh_up.repacked->valid());
            if (K <= 9 && (both_raw || both_rep)) {
                pool.run([&](int tid, int nt) {
                    cpu_gemm_batch_slice(L.w_sh_gate, tid, nt, xq_ptrs.data(), K, pg.data(), false, 1.0f);
                    cpu_gemm_batch_slice(L.w_sh_up,   tid, nt, xq_ptrs.data(), K, pu.data(), false, 1.0f);
                    int r0 = 0, r1 = 0;
                    gemm_slice_row_range(L.w_sh_gate, tid, nt, r0, r1);
                    const int rlen = r1 - r0;
                    if (rlen > 0) {
                        for (int t = 0; t < K; ++t) {
                            vec_silu_mul_inplace(pg[t] + r0, pu[t] + r0, rlen);
                        }
                    }
                });
            } else {
                MultiGemmJob sh_jobs[2] = { { &L.w_sh_gate, pg.data() }, { &L.w_sh_up, pu.data() } };
                cpu_gemm_batch_multi(pool, sh_jobs, 2, xq_ptrs.data(), K);
                if (pool.n_threads > 1 && K >= 4) {
                    pool.run([&](int tid, int nt) {
                        for (int t = tid; t < K; t += nt) vec_silu_mul_inplace(pg[t], pu[t], SI);
                    });
                } else {
                    for (int t = 0; t < K; ++t) vec_silu_mul_inplace(pg[t], pu[t], SI);
                }
            }
            auto& mq      = scratch.mq;      if ((int)mq.size() < K) mq.resize((size_t)K);
            auto& mq_ptrs = scratch.mq_ptrs; mq_ptrs.resize((size_t)K);
            if (should_parallel_tokens(K, SI)) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < K; t += nt) {
                        mq[t].prepare(pg[t], SI);
                        mq_ptrs[t] = &mq[t];
                    }
                });
            } else {
                for (int t = 0; t < K; ++t) {
                    mq[t].prepare(pg[t], SI);
                    mq_ptrs[t] = &mq[t];
                }
            }
            cpu_gemm_batch(pool, L.w_sh_down, mq_ptrs.data(), K, pd.data());
            if (profile_enabled) {
                const auto t_d1 = std::chrono::steady_clock::now();
                profile.shared_mlp_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
            }
            const bool has_sh_gate = !L.sh_gate_inp.empty();
            auto combine_dense_tok = [&](int t) {
                float sh_sc = 1.0f;
                if (has_sh_gate) {
                    float dot = 0.0f;
                    const float* xt = xn + (size_t)t * H;
                    for (int i = 0; i < H; ++i) dot += L.sh_gate_inp[i] * xt[i];
                    sh_sc = 1.0f / (1.0f + std::exp(-dot));
                }
                float* st = sub + (size_t)t * H;
                vec_add_inplace(st, pd[t], H, sh_sc);
                if (!skip_residual_add) vec_add_inplace(h + (size_t)t * H, st, H);
            };
            if (should_parallel_tokens(K, H)) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < K; t += nt) combine_dense_tok(t);
                });
            } else {
                for (int t = 0; t < K; ++t) combine_dense_tok(t);
            }
            return;
        }

        // 3. Residual add (Routed MoE only)
        if (!skip_residual_add) {
            if (should_parallel_tokens(K, H)) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < K; t += nt) vec_add_inplace(h + (size_t)t * H, sub + (size_t)t * H, H);
                });
            } else {
                vec_add_inplace(h, sub, K * H);
            }
        }
    }

    // =========================================================================
    // Gemma 4 26B-A4B Parallel Shared Dense MLP + Routed MoE Block
    // Exact math matching llama.cpp `src/models/gemma4.cpp` lines 381-453!
    // FUSES w_sh_gate + w_sh_up + parallel L1-hot GeGLU + w_router into Barrier 1,
    // and overlaps w_sh_down + post_ffw_norm_1 inside routed MoE Barrier 2 when
    // 2 <= K <= 8 and n_unique >= nt (eliminating 30 thread barriers/verify step!).
    // =========================================================================
    void run_gemma4_ffn_layer(const LayerWeights& L, int K, float* h, float* sub, float* xn,
                              float* rlog, std::vector<ActQ8>& xq,
                              std::vector<const ActQ8*>& xq_ptrs, std::vector<float*>& y_ptrs,
                              int max_experts_override = -1) {
        const int H = cfg.n_embd;
        const bool use_routed = L.is_moe && (max_experts_override != 0);
        const int raw_tk = (max_experts_override > 0) ? std::min(cfg.n_expert_used, max_experts_override) : cfg.n_expert_used;

        auto& cur_mlp = scratch.cur_mlp;
        if (L.has_shared_expert) {
            cur_mlp.resize((size_t)K * H);
        } else {
            cur_mlp.assign((size_t)K * H, 0.0f);
        }

        // Prepare Shared Dense MLP input (xq) AND Router input (rtr_xq) in a SINGLE pass over h[t]
        // (keeps h[t] L1-hot for both norms; parallelizes only on large prefill K >= 16!)
        const int SI = L.has_shared_expert ? L.w_sh_gate.N : 0;
        if (L.has_shared_expert) {
            auto& sg = scratch.sg; sg.resize((size_t)K * SI);
            auto& su = scratch.su; su.resize((size_t)K * SI);
            auto& pg = scratch.pg; pg.resize((size_t)K);
            auto& pu = scratch.pu; pu.resize((size_t)K);
            auto& pd = scratch.pd; pd.resize((size_t)K);
            for (int t = 0; t < K; ++t) {
                pg[t] = sg.data() + (size_t)t * SI;
                pu[t] = su.data() + (size_t)t * SI;
                pd[t] = cur_mlp.data() + (size_t)t * H;
            }
        }
        auto& rtr_xq    = scratch.rtr_xq;
        auto& rtr_xptrs = scratch.rtr_xptrs;
        auto& r_in      = scratch.r_in;
        const float inv_sqrt_h = use_routed ? (1.0f / std::sqrt((float)H)) : 0.0f;
        if (use_routed) {
            r_in.resize((size_t)K * H);
            if ((int)rtr_xq.size() < K) rtr_xq.resize((size_t)K);
            rtr_xptrs.resize((size_t)K);
        }
        auto prep_pre_ffn_tok = [&](int t) {
            const float* ht = h + (size_t)t * H;
            if (L.has_shared_expert) {
                float* xnt = xn + (size_t)t * H;
                rmsnorm_f32(ht, L.ffn_norm.data(), H, cfg.rms_eps, xnt);
                xq[t].prepare(xnt, H);
                xq_ptrs[t] = &xq[t];
            }
            if (use_routed) {
                float* rt = r_in.data() + (size_t)t * H;
                rmsnorm_f32(ht, nullptr, H, cfg.rms_eps, rt);
                if (!L.router_input_scale.empty()) {
                    const float* rsc = L.router_input_scale.data();
                    for (int i = 0; i < H; ++i) rt[i] *= inv_sqrt_h * rsc[i];
                } else {
                    for (int i = 0; i < H; ++i) rt[i] *= inv_sqrt_h;
                }
                rtr_xq[t].prepare(rt, H);
                rtr_xptrs[t] = &rtr_xq[t];
                y_ptrs[t]    = rlog + (size_t)t * cfg.n_expert;
            }
        };
        if (K >= 16 && pool.n_threads > 1 && (L.has_shared_expert || use_routed)) {
            pool.run([&](int tid, int nt) {
                const int t0 = (tid * K) / nt;
                const int t1 = ((tid + 1) * K) / nt;
                for (int t = t0; t < t1; ++t) prep_pre_ffn_tok(t);
            });
        } else if (L.has_shared_expert || use_routed) {
            for (int t = 0; t < K; ++t) prep_pre_ffn_tok(t);
        }

        // Barrier 1 (FUSED): w_sh_gate + w_sh_up + parallel L1-hot GeGLU + w_router!
        const auto t_sh0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (L.has_shared_expert && K <= 9) {
            const bool both_raw = (!L.w_sh_gate.repacked && !L.w_sh_up.repacked);
            const bool both_rep = (L.w_sh_gate.repacked && L.w_sh_gate.repacked->valid() &&
                                   L.w_sh_up.repacked   && L.w_sh_up.repacked->valid());
            const bool fuse_act = both_raw || both_rep;
            auto& pg = scratch.pg;
            auto& pu = scratch.pu;
            pool.run([&](int tid, int nt) {
                cpu_gemm_batch_slice(L.w_sh_gate, tid, nt, xq_ptrs.data(), K, pg.data(), false, 1.0f);
                cpu_gemm_batch_slice(L.w_sh_up,   tid, nt, xq_ptrs.data(), K, pu.data(), false, 1.0f);
                if (fuse_act) {
                    int r0 = 0, r1 = 0;
                    if (both_raw) {
                        r0 = (tid * SI) / nt;
                        r1 = ((tid + 1) * SI) / nt;
                    } else {
                        const int n_tiles = (SI + 3) >> 2;
                        r0 = std::min(SI, ((tid * n_tiles) / nt) << 2);
                        r1 = std::min(SI, (((tid + 1) * n_tiles) / nt) << 2);
                    }
                    for (int t = 0; t < K; ++t) {
                        float* g = pg[t];
                        const float* u = pu[t];
                        for (int i = r0; i < r1; ++i) g[i] = act_gelu_tanh(g[i]) * u[i];
                    }
                }
                if (use_routed) {
                    cpu_gemm_batch_slice(L.w_router, tid, nt, rtr_xptrs.data(), K, y_ptrs.data(), false, 1.0f);
                }
            });
            if (!fuse_act) {
                for (int t = 0; t < K; ++t) {
                    float* g = pg[t];
                    const float* u = pu[t];
                    for (int i = 0; i < SI; ++i) g[i] = act_gelu_tanh(g[i]) * u[i];
                }
            }
        } else {
            if (L.has_shared_expert) {
                auto& pg = scratch.pg;
                auto& pu = scratch.pu;
                MultiGemmJob sh_jobs[2] = { { &L.w_sh_gate, pg.data() }, { &L.w_sh_up, pu.data() } };
                cpu_gemm_batch_multi(pool, sh_jobs, 2, xq_ptrs.data(), K);
                // Parallel GeGLU across K * SI for large prefill batches
                const int total_ks = K * SI;
                pool.run([&](int tid, int nt) {
                    const int i0 = (tid * total_ks) / nt;
                    const int i1 = ((tid + 1) * total_ks) / nt;
                    for (int idx = i0; idx < i1; ++idx) {
                        const int t = idx / SI;
                        const int r = idx - t * SI;
                        pg[t][r] = act_gelu_tanh(pg[t][r]) * pu[t][r];
                    }
                });
            }
            if (use_routed) {
                cpu_gemm_batch(pool, L.w_router, rtr_xptrs.data(), K, y_ptrs.data());
            }
        }

        // Quantize Shared Dense MLP intermediate before Down / Routed MoE
        auto& mq      = scratch.mq;
        auto& mq_ptrs = scratch.mq_ptrs;
        if (L.has_shared_expert) {
            auto& pg = scratch.pg;
            if ((int)mq.size() < K) mq.resize((size_t)K);
            mq_ptrs.resize((size_t)K);
            if (K >= 16 && pool.n_threads > 1) {
                pool.run([&](int tid, int nt) {
                    const int t0 = (tid * K) / nt;
                    const int t1 = ((tid + 1) * K) / nt;
                    for (int t = t0; t < t1; ++t) {
                        mq[t].prepare(pg[t], SI);
                        mq_ptrs[t] = &mq[t];
                    }
                });
            } else {
                for (int t = 0; t < K; ++t) {
                    mq[t].prepare(pg[t], SI);
                    mq_ptrs[t] = &mq[t];
                }
            }
        }

        // Barrier 2: Routed GeGLU MoE (`pre_ffw_norm_2` -> MoE -> `post_ffw_norm_2`)
        // Overlaps `w_sh_down` + `post_ffw_norm_1` as job #0 inside MoE when `2 <= K <= 8` & `n_unique >= nt`!
        if (use_routed) {
            const int TK = std::min(cfg.n_expert, raw_tk);
            const float* exp_sc = L.down_exps_scale.empty() ? nullptr : L.down_exps_scale.data();
            auto& eids = scratch.eids; eids.resize((size_t)K * TK);
            auto& ewts = scratch.ewts; ewts.resize((size_t)K * TK);
            for (int t = 0; t < K; ++t) {
                route_softmax_topk(rlog + (size_t)t * cfg.n_expert, cfg.n_expert, TK,
                                   true /*norm_w*/, 1.0f, exp_sc,
                                   eids.data() + (size_t)t * TK, ewts.data() + (size_t)t * TK);
            }

            bool overlap_sh_down = false;
            if (L.has_shared_expert && K >= 2 && K <= 8) {
                const int nt = std::max(1, pool.n_threads);
                const int total_a = K * TK;
                int n_unique = 0;
                if (total_a <= 128) {
                    int tmp_ids[128];
                    std::memcpy(tmp_ids, eids.data(), (size_t)total_a * sizeof(int));
                    std::sort(tmp_ids, tmp_ids + total_a);
                    n_unique = (int)(std::unique(tmp_ids, tmp_ids + total_a) - tmp_ids);
                } else {
                    n_unique = nt;
                }
                overlap_sh_down = (n_unique >= nt);
            }

            auto& pd = scratch.pd;
            if (L.has_shared_expert && !overlap_sh_down) {
                cpu_gemm_batch(pool, L.w_sh_down, mq_ptrs.data(), K, pd.data());
                if (L.is_moe && !L.ffn_post_norm_1.empty()) {
                    for (int t = 0; t < K; ++t) {
                        rmsnorm_f32(pd[t], L.ffn_post_norm_1.data(), H, cfg.rms_eps, pd[t]);
                    }
                }
            }
            const auto t_sh1 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            // Expert input: RMSNorm(h, pre_ffw_norm_2)
            const float* nw = L.ffn_pre_norm_2.empty() ? L.ffn_norm.data() : L.ffn_pre_norm_2.data();
            if (K >= 16 && pool.n_threads > 1) {
                pool.run([&](int tid, int nt) {
                    const int t0 = (tid * K) / nt;
                    const int t1 = ((tid + 1) * K) / nt;
                    for (int t = t0; t < t1; ++t) {
                        rmsnorm_f32(h + (size_t)t * H, nw, H, cfg.rms_eps, xn + (size_t)t * H);
                    }
                });
            } else {
                for (int t = 0; t < K; ++t) {
                    rmsnorm_f32(h + (size_t)t * H, nw, H, cfg.rms_eps, xn + (size_t)t * H);
                }
            }
            if (overlap_sh_down) {
                cpu_moe_experts_batched(
                    pool, K, H, cfg.n_ff_exp, TK, true /*GeGLU*/,
                    xn, eids.data(), ewts.data(), sub,
                    [&](int eid) { return make_expert_slice(L, eid); },
                    moe_scratch,
                    [&]() {
                        cpu_gemm_batch_slice(L.w_sh_down, 0, 1, mq_ptrs.data(), K, pd.data(), false, 1.0f);
                        if (L.is_moe && !L.ffn_post_norm_1.empty()) {
                            for (int t = 0; t < K; ++t) {
                                rmsnorm_f32(pd[t], L.ffn_post_norm_1.data(), H, cfg.rms_eps, pd[t]);
                            }
                        }
                    },
                    nullptr, nullptr, /*zero_out_in_stage2=*/true);
            } else {
                cpu_moe_experts_batched(
                    pool, K, H, cfg.n_ff_exp, TK, true /*GeGLU*/,
                    xn, eids.data(), ewts.data(), sub,
                    [&](int eid) { return make_expert_slice(L, eid); },
                    moe_scratch,
                    nullptr, nullptr, nullptr, /*zero_out_in_stage2=*/true);
            }

            if (profile_enabled) {
                const auto t_m1 = std::chrono::steady_clock::now();
                profile.shared_mlp_ms += std::chrono::duration<double, std::milli>(t_sh1 - t_sh0).count();
                profile.moe_experts_ms += std::chrono::duration<double, std::milli>(t_m1 - t_sh1).count();
                profile.moe_layer_calls++;
                profile.moe_unique_experts_sum += (uint64_t)moe_scratch.groups.size();
            }

            // Fused per-token post_ffw_norm_2 + combine(cur_mlp) + post_ffw_norm + residual add (L1-hot!)
            const bool has_pn2 = !L.ffn_post_norm_2.empty();
            const bool has_pn  = !L.ffn_post_norm.empty();
            auto finish_routed_tok = [&](int t) {
                float* st = sub + (size_t)t * H;
                if (has_pn2) {
                    rmsnorm_f32(st, L.ffn_post_norm_2.data(), H, cfg.rms_eps, st);
                }
                vec_add_inplace(st, cur_mlp.data() + (size_t)t * H, H);
                if (has_pn) {
                    rmsnorm_f32(st, L.ffn_post_norm.data(), H, cfg.rms_eps, st);
                }
                vec_add_inplace(h + (size_t)t * H, st, H);
            };
            if (K >= 16 && pool.n_threads > 1) {
                pool.run([&](int tid, int nt) {
                    const int t0 = (tid * K) / nt;
                    const int t1 = ((tid + 1) * K) / nt;
                    for (int t = t0; t < t1; ++t) finish_routed_tok(t);
                });
            } else {
                for (int t = 0; t < K; ++t) finish_routed_tok(t);
            }
        } else {
            if (L.has_shared_expert) {
                auto& pd = scratch.pd;
                cpu_gemm_batch(pool, L.w_sh_down, mq_ptrs.data(), K, pd.data());
                if (L.is_moe && !L.ffn_post_norm_1.empty()) {
                    for (int t = 0; t < K; ++t) {
                        rmsnorm_f32(pd[t], L.ffn_post_norm_1.data(), H, cfg.rms_eps, pd[t]);
                    }
                }
            }
            if (profile_enabled) {
                const auto t_sh1 = std::chrono::steady_clock::now();
                profile.shared_mlp_ms += std::chrono::duration<double, std::milli>(t_sh1 - t_sh0).count();
            }
            // Fused post_ffw_norm + residual add directly from cur_mlp (zero memcpy into sub!)
            const bool has_pn = !L.ffn_post_norm.empty();
            for (int t = 0; t < K; ++t) {
                float* ct = cur_mlp.data() + (size_t)t * H;
                if (has_pn) {
                    rmsnorm_f32(ct, L.ffn_post_norm.data(), H, cfg.rms_eps, ct);
                }
                vec_add_inplace(h + (size_t)t * H, ct, H);
            }
        }
    }

    // =========================================================================
    // Multi-Shard GGUF v3 Discovery & Metadata/Tensor Parser
    // =========================================================================
    static std::vector<std::string> discover_shards(const std::string& path) {
        namespace fs = std::filesystem;
        std::vector<std::string> res;
        std::error_code ec;
        if (fs::is_directory(path, ec)) {
            for (const auto& e : fs::directory_iterator(path, ec)) {
                if (!e.is_regular_file(ec)) continue;
                std::string fn = e.path().filename().string();
                if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf")
                    res.push_back(e.path().string());
            }
            std::sort(res.begin(), res.end());
            return res;
        }
        auto p = path.rfind("-of-");
        if (p != std::string::npos && p >= 6 && path[p - 6] == '-') {
            std::string prefix = path.substr(0, p - 5);
            std::string suffix = path.substr(p);
            int total = std::atoi(path.substr(p + 4, 5).c_str());
            for (int i = 1; i <= total; ++i) {
                char buf[16]; std::snprintf(buf, sizeof(buf), "%05d", i);
                std::string cand = prefix + buf + suffix;
                if (fs::exists(cand, ec)) res.push_back(cand);
            }
            if (!res.empty()) return res;
        }
        if (fs::exists(path, ec)) res.push_back(path);
        return res;
    }

    bool parse_gguf_shard(int fd, int shard_idx, bool load_meta,
                          std::vector<std::string>& tok_strs,
                          std::vector<int32_t>& tok_types,
                          std::vector<std::string>& tok_merges,
                          std::string& tok_model,
                          int& bos_id, int& eos_id, int& eot_id, int& eom_id,
                          bool& add_bos, bool& add_bos_explicit,
                          std::unordered_map<int, uint32_t>& cw_gate_dt,
                          std::unordered_map<int, uint32_t>& cw_up_dt,
                          std::unordered_map<int, uint32_t>& cw_down_dt,
                          std::unordered_map<int, size_t>&   cw_exp_stride,
                          bool& out_shard_skipped,
                          bool& out_shard_engram_only) {
        out_shard_skipped = false;
        out_shard_engram_only = false;
        int dfd = orochi::os_io::dup_fd(fd);
        if (dfd < 0) return false;
        FILE* fp = orochi::os_io::fdopen_rb(dfd);
        if (!fp) { orochi::os_io::close_fd(dfd); return false; }
        orochi::os_io::fseek64(fp, 0, SEEK_SET);

        char magic[4]; uint32_t ver = 0; uint64_t n_tens = 0, n_kv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
            std::fclose(fp); return false;
        }
        bool ok = true;
        auto rd = [&](void* dst, size_t sz, size_t cnt) {
            if (cnt > 0 && std::fread(dst, sz, cnt, fp) != cnt) ok = false;
        };
        rd(&ver, 4, 1); rd(&n_tens, 8, 1); rd(&n_kv, 8, 1);
        if (!ok) { std::fclose(fp); return false; }

        auto rd_str = [&]() -> std::string {
            uint64_t n = 0; rd(&n, 8, 1);
            if (!ok || n > (256ULL << 20)) { ok = false; return {}; }
            std::string s((size_t)n, '\0');
            if (n > 0) rd(&s[0], 1, (size_t)n);
            return s;
        };
        auto scalar_sz = [](uint32_t t) -> size_t {
            switch (t) {
                case 0: case 1: case 7: return 1;
                case 2: case 3: return 2;
                case 4: case 5: case 6: return 4;
                case 10: case 11: case 12: return 8;
                default: return 0;
            }
        };
        std::function<void(uint32_t)> skip_val = [&](uint32_t t) {
            size_t sz = scalar_sz(t);
            if (sz > 0) { orochi::os_io::fseek64(fp, (int64_t)sz, SEEK_CUR); return; }
            if (t == 8) { uint64_t n = 0; rd(&n, 8, 1); orochi::os_io::fseek64(fp, (int64_t)n, SEEK_CUR); return; }
            if (t == 9) {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                size_t esz = scalar_sz(et);
                if (esz > 0) orochi::os_io::fseek64(fp, (int64_t)(ln * esz), SEEK_CUR);
                else for (uint64_t i = 0; i < ln; ++i) skip_val(et);
            }
        };
        auto rd_u64 = [&](uint32_t t) -> uint64_t {
            if (t == 0)  { uint8_t v = 0; rd(&v, 1, 1); return v; }
            if (t == 1)  { int8_t  v = 0; rd(&v, 1, 1); return (uint64_t)(int64_t)v; }
            if (t == 2)  { uint16_t v = 0; rd(&v, 2, 1); return v; }
            if (t == 3)  { int16_t  v = 0; rd(&v, 2, 1); return (uint64_t)(int64_t)v; }
            if (t == 4)  { uint32_t v = 0; rd(&v, 4, 1); return v; }
            if (t == 5)  { int32_t  v = 0; rd(&v, 4, 1); return (uint64_t)(int64_t)v; }
            if (t == 7)  { uint8_t  v = 0; rd(&v, 1, 1); return v; }
            if (t == 10) { uint64_t v = 0; rd(&v, 8, 1); return v; }
            if (t == 11) { int64_t  v = 0; rd(&v, 8, 1); return (uint64_t)v; }
            skip_val(t); return 0;
        };
        auto rd_f32 = [&](uint32_t t) -> float {
            if (t == 6)  { float v = 0; rd(&v, 4, 1); return v; }
            if (t == 12) { double v = 0; rd(&v, 8, 1); return (float)v; }
            return (float)rd_u64(t);
        };
        auto rd_i_or_arr0 = [&](uint32_t t) -> int {
            if (t == 9) {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                int first = 0;
                for (uint64_t j = 0; j < ln; ++j) {
                    int v = (int)rd_u64(et);
                    if (j == 0) first = v;
                }
                return first;
            }
            return (int)rd_u64(t);
        };

        auto ends_with = [](const std::string& s, const char* suf) -> bool {
            size_t sl = std::strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };

        uint64_t alignment = 32;
        std::string shard_arch;
        for (uint64_t i = 0; i < n_kv && ok; ++i) {
            std::string k = rd_str();
            uint32_t vt = 0; rd(&vt, 4, 1);
            if (k == "general.alignment") { alignment = rd_u64(vt); continue; }
            if (!load_meta) {
                if (k == "general.architecture" && vt == 8) shard_arch = rd_str();
                else skip_val(vt);
                continue;
            }

            if (k == "general.architecture" && vt == 8) cfg.arch = rd_str();
            else if (k == "general.name" && vt == 8)    cfg.model_name = rd_str();
            else if (k == "coachwhip.interleaved")      cfg.coachwhip_interleaved = (rd_u64(vt) != 0);
            else if (k.rfind("coachwhip.blk.", 0) == 0) {
                // Parse coachwhip.blk.<il>.(gate_dtype|up_dtype|down_dtype|expert_stride)
                size_t dot = k.find('.', 14);
                if (dot != std::string::npos) {
                    int il = std::atoi(k.substr(14, dot - 14).c_str());
                    std::string sub = k.substr(dot + 1);
                    if (sub == "gate_dtype")         cw_gate_dt[il]    = (uint32_t)rd_u64(vt);
                    else if (sub == "up_dtype")      cw_up_dt[il]      = (uint32_t)rd_u64(vt);
                    else if (sub == "down_dtype")    cw_down_dt[il]    = (uint32_t)rd_u64(vt);
                    else if (sub == "expert_stride") cw_exp_stride[il] = (size_t)rd_u64(vt);
                    else skip_val(vt);
                } else skip_val(vt);
            }
            else if (ends_with(k, ".hyper_connection.count"))              cfg.hc_count = (int)rd_u64(vt);
            else if (ends_with(k, ".hyper_connection.low_rank"))           cfg.hc_lowrank = (int)rd_u64(vt);
            else if (ends_with(k, ".attention.indexer.head_count"))        cfg.indexer_n_heads = (int)rd_u64(vt);
            else if (ends_with(k, ".attention.indexer.key_length"))        cfg.indexer_head_dim = (int)rd_u64(vt);
            else if (ends_with(k, ".attention.indexer.top_k"))             cfg.indexer_budget = (int)rd_u64(vt);
            else if (vt == 9 && ends_with(k, ".attention.compress_ratios")) {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                for (uint64_t j = 0; j < ln; ++j) {
                    int r = (int)rd_u64(et);
                    if (r > 0) cfg.indexer_compress_ratio = r;
                }
            }
            else if (vt == 9 && ends_with(k, ".ple.layers")) {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                cfg.ple_layers.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) cfg.ple_layers[(size_t)j] = (int)rd_u64(et);
            }
            else if (ends_with(k, ".ple.ngram_size"))                      cfg.ple_ngram_size = (int)rd_u64(vt);
            else if (ends_with(k, ".ple.heads_per_ngram"))                 cfg.ple_heads_per_ngram = (int)rd_u64(vt);
            else if (ends_with(k, ".ple.conv_kernel"))                     cfg.ple_conv_kernel = (int)rd_u64(vt);
            else if (ends_with(k, ".ple.eos_token_id"))                    cfg.ple_eos_token_id = (int)rd_u64(vt);
            else if (vt == 9 && (ends_with(k, ".ple.layer_multipliers") ||
                                 ends_with(k, ".ple.head_offsets") ||
                                 ends_with(k, ".ple.head_vocab_sizes"))) {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                auto& dst = ends_with(k, ".ple.layer_multipliers") ? cfg.ple_layer_multipliers
                          : (ends_with(k, ".ple.head_offsets")     ? cfg.ple_head_offsets
                                                                   : cfg.ple_head_vocab_sizes);
                dst.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) dst[(size_t)j] = rd_u64(et);
            }
            else if (ends_with(k, ".block_count"))                         cfg.n_layer = (int)rd_u64(vt);
            else if (ends_with(k, ".nextn_predict_layers"))                cfg.trailing_block_count = (int)rd_u64(vt);
            else if (ends_with(k, ".leading_dense_block_count"))           cfg.leading_dense_block_count = (int)rd_u64(vt);
            else if (ends_with(k, ".expert_gating_func"))                  cfg.expert_gating_func = (int)rd_u64(vt);
            else if (ends_with(k, ".embedding_length"))                    cfg.n_embd = (int)rd_u64(vt);
            else if (ends_with(k, ".attention.head_count"))                cfg.n_head = rd_i_or_arr0(vt);
            else if (ends_with(k, ".attention.head_count_kv")) {
                if (vt == 9) {
                    uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                    cfg.layer_n_head_kv.resize((size_t)ln);
                    for (uint64_t j = 0; j < ln; ++j) cfg.layer_n_head_kv[(size_t)j] = (int)rd_u64(et);
                    if (!cfg.layer_n_head_kv.empty()) cfg.n_head_kv = cfg.layer_n_head_kv[0];
                } else {
                    cfg.n_head_kv = (int)rd_u64(vt);
                }
            }
            else if (ends_with(k, ".embedding_length_per_layer_input"))    cfg.n_embd_per_layer = (int)rd_u64(vt);
            else if (ends_with(k, ".attention.key_length"))                cfg.head_dim = (int)rd_u64(vt);
            else if (ends_with(k, ".attention.key_length_swa"))            cfg.head_dim_swa = (int)rd_u64(vt);
            else if (ends_with(k, ".attention.layer_norm_rms_epsilon"))    cfg.rms_eps = rd_f32(vt);
            else if (ends_with(k, ".attention.sliding_window"))            cfg.sliding_window = (int)rd_u64(vt);
            else if (ends_with(k, ".attention.shared_kv_layers"))          cfg.n_kv_shared_layers = (int)rd_u64(vt);
            else if (vt == 9 && ends_with(k, ".attention.sliding_window_pattern")) {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                cfg.layer_is_sliding.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) cfg.layer_is_sliding[(size_t)j] = (rd_u64(et) != 0) ? 1 : 0;
            }
            else if (ends_with(k, ".rope.freq_base"))                      cfg.rope_freq_base = rd_f32(vt);
            else if (ends_with(k, ".rope.freq_base_swa"))                  cfg.rope_freq_base_swa = rd_f32(vt);
            else if (ends_with(k, ".rope.dimension_count"))                cfg.n_rot = (int)rd_u64(vt);
            else if (ends_with(k, ".expert_count"))                        cfg.n_expert = (int)rd_u64(vt);
            else if (ends_with(k, ".expert_used_count"))                   cfg.n_expert_used = (int)rd_u64(vt);
            else if (ends_with(k, ".expert_feed_forward_length"))          cfg.n_ff_exp = rd_i_or_arr0(vt);
            else if (ends_with(k, ".expert_shared_feed_forward_length"))   cfg.n_ff_shexp = (int)rd_u64(vt);
            else if (ends_with(k, ".feed_forward_length") && !ends_with(k, "_feed_forward_length"))
                                                                           cfg.n_ff_shexp = rd_i_or_arr0(vt);
            else if (ends_with(k, ".expert_weights_norm"))                 cfg.norm_topk_prob = (rd_u64(vt) != 0);
            else if (ends_with(k, ".expert_weights_scale"))                cfg.routed_scaling_factor = rd_f32(vt);
            else if (ends_with(k, ".full_attention_interval"))             cfg.full_attn_interval = (int)rd_u64(vt);
            else if (ends_with(k, ".ssm.conv_kernel"))                     cfg.ssm_conv_kernel = (int)rd_u64(vt);
            else if (ends_with(k, ".ssm.state_size"))                      cfg.ssm_state_size = (int)rd_u64(vt);
            else if (ends_with(k, ".ssm.group_count"))                     cfg.ssm_group_count = (int)rd_u64(vt);
            else if (ends_with(k, ".ssm.time_step_rank"))                  cfg.ssm_time_step_rank = (int)rd_u64(vt);
            else if (ends_with(k, ".ssm.inner_size"))                      cfg.ssm_inner_size = (int)rd_u64(vt);
            else if (ends_with(k, ".final_logit_softcapping"))             cfg.final_logit_softcapping = rd_f32(vt);
            else if (k == "tokenizer.ggml.model" && vt == 8)               tok_model = rd_str();
            else if (k == "tokenizer.ggml.bos_token_id")                   bos_id = (int)rd_u64(vt);
            else if (k == "tokenizer.ggml.eos_token_id")                   eos_id = (int)rd_u64(vt);
            else if (k == "tokenizer.ggml.eot_token_id")                   eot_id = (int)rd_u64(vt);
            else if (k == "tokenizer.ggml.eom_token_id")                   eom_id = (int)rd_u64(vt);
            else if (k == "tokenizer.ggml.add_bos_token")                  { add_bos = (rd_u64(vt) != 0); add_bos_explicit = true; }
            else if (vt == 9 && k == "tokenizer.ggml.tokens") {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                tok_strs.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) tok_strs[(size_t)j] = rd_str();
            } else if (vt == 9 && k == "tokenizer.ggml.merges") {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                tok_merges.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) tok_merges[(size_t)j] = rd_str();
            } else if (vt == 9 && k == "tokenizer.ggml.token_type") {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                tok_types.resize((size_t)ln);
                if (et == 5) rd(tok_types.data(), 4, (size_t)ln);
                else for (uint64_t j = 0; j < ln; ++j) tok_types[(size_t)j] = (int32_t)rd_u64(et);
            } else {
                skip_val(vt);
            }
        }

        if (!load_meta && !shard_arch.empty() && !cfg.arch.empty() && shard_arch != cfg.arch) {
            out_shard_skipped = true;
            std::fclose(fp);
            return true;
        }

        std::vector<GgufTensor> local_tens;
        local_tens.reserve((size_t)n_tens);
        bool all_engram = (shard_idx > 0 && n_tens > 0);
        for (uint64_t i = 0; i < n_tens && ok; ++i) {
            GgufTensor t;
            t.name = rd_str();
            t.shard_idx = shard_idx;
            if (all_engram && t.name != "per_layer_token_embd.weight" && !ends_with(t.name, ".ple_embed_tokens.weight")) {
                all_engram = false;
            }
            uint32_t nd = 0; rd(&nd, 4, 1);
            if (!ok || nd > 16u) { ok = false; break; }
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) { uint64_t v = 0; rd(&v, 8, 1); t.dims[d] = (int64_t)v; }
            rd(&t.ggml_type, 4, 1);
            rd(&t.file_offset, 8, 1);
            int64_t nrows = 1;
            for (size_t d = 1; d < t.dims.size(); ++d) nrows *= t.dims[d];
            t.nbytes = (!t.dims.empty() && t.dims[0] > 0 && nrows > 0)
                     ? ((uint64_t)quant_row_bytes(t.ggml_type, t.dims[0]) * (uint64_t)nrows)
                     : 0ULL;
            local_tens.push_back(std::move(t));
        }
        out_shard_engram_only = all_engram;

        if (alignment == 0) alignment = 32;
        uint64_t cur_p = (uint64_t)orochi::os_io::ftell64(fp);
        uint64_t data_base = ((cur_p + alignment - 1) / alignment) * alignment;
        for (auto& t : local_tens) {
            t.file_offset += data_base;
            tensors_[t.name] = std::move(t);
        }
        std::fclose(fp);
        return ok;
    }
};

} // namespace orochi::cpu_moe
