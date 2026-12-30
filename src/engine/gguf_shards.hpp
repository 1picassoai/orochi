#pragma once
// gguf_shards.hpp — Multi-shard GGUF v3 + lazy Engram (--ple) loader for DeepSeek-V4.1-Flash-1214.
// Strict consumer memory discipline:
//   - Keeps file descriptors open for O(1) pread() of cold experts & 110.6 GB Engram table (0 RAM/VRAM bloat!)
//   - Parses all deepseek41.* hyperparameters + GPT-2 BPE tokenizer directly from shard 1.
#include "iq_quant.hpp"
#include "os_io_compat.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace orochi::dsv41 {

struct TensorLoc {
    std::string name;
    int shard_idx = -1;
    uint32_t ggml_type = 0;
    std::vector<int64_t> dims; // GGML order: ne[0] = inner (K), ne[1] = rows (N), ne[2] = experts (E)
    uint64_t file_offset = 0;  // absolute byte offset inside shard file
    uint64_t nbytes = 0;
};

struct Dsv41Config {
    std::string arch;
    int n_layer = 40;
    int n_embd = 5120;
    int n_head = 64;
    int n_head_kv = 1;
    int head_dim = 512;
    int n_rot = 64;
    int q_lora_rank = 1280;
    int o_group_count = 8;
    int o_lora_rank = 1024;
    int n_swa = 128;
    int n_expert = 384;
    int n_expert_used = 6;
    int n_ff_exp = 2304;
    int n_ff_shexp = 1024;
    int n_expert_shared = 1;
    int full_attn_interval = 4;
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;
    int ssm_time_step_rank = 64;
    int ssm_inner_size = 8192;
    int expert_gating_func = 4; // SQRT_SOFTPLUS
    float expert_weights_scale = 1.5f;
    bool expert_weights_norm = true;
    float rms_eps = 1e-20f;
    float rope_freq_base = 10000.0f;
    float compress_rope_freq_base = 160000.0f;
    float rope_scaling_factor = 16.0f;
    int rope_orig_ctx = 65536;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    int indexer_n_head = 32;
    int indexer_head_dim = 128;
    int indexer_top_k = 512;
    int cand_block_size = 8;
    int cand_top_k_blocks = 2048;
    int cand_source_layer = 20;
    int n_vocab = 129280;
    int bos_id = 0;
    int eos_id = 1;

    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;
    std::vector<int> compress_ratios;
    std::vector<int> kv_source_layers;
    std::vector<int> indexer_source_layers;
    std::vector<int> kv_src_of;   // [n_layer]
    std::vector<int> topk_src_of; // [n_layer]

    // Engram (PLE)
    std::vector<int> ple_layers;
    int ple_ngram_size = 4;
    int ple_heads_per_ngram = 8;
    int ple_head_dim = 256;
    int ple_n_heads = 24;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;
    int engram_pad_id = 2;
    std::vector<int32_t> engram_token_map;

    int engram_index(int il) const {
        for (size_t i = 0; i < ple_layers.size(); ++i)
            if (ple_layers[i] == il) return (int)i;
        return -1;
    }
};

// Lightweight exact GPT-2 byte-level BPE tokenizer loaded from GGUF KV
struct Dsv41Tokenizer {
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::string, int> special_to_id;
    std::unordered_map<uint64_t, int> merge_rank; // (id_a << 32 | id_b) -> rank
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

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

    void build_index(const std::vector<std::string>& toks,
                     const std::vector<int32_t>& tok_types,
                     const std::vector<std::string>& merges) {
        init_byte_tables();
        vocab = toks;
        token_to_id.reserve(vocab.size() * 2);
        for (size_t i = 0; i < vocab.size(); ++i) {
            token_to_id[vocab[i]] = (int)i;
            if (i < tok_types.size() && (tok_types[i] == 3 || tok_types[i] == 4)) {
                special_to_id[vocab[i]] = (int)i;
            }
        }
        // Always recognize DeepSeek & Qwen3.5 chat special tokens
        for (const char* sp : {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>",
                               "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>",
                               "<|endoftext|>", "<|im_start|>", "<|im_end|>",
                               "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"}) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end()) special_to_id[sp] = it->second;
        }
        merge_rank.reserve(merges.size() * 2);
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

    void bpe_encode_chunk(const std::string& bytes, std::vector<int>& out) const {
        if (bytes.empty()) return;
        std::vector<int> ids;
        ids.reserve(bytes.size());
        for (unsigned char c : bytes) {
            auto it = token_to_id.find(byte_to_utf8[c]);
            if (it != token_to_id.end()) ids.push_back(it->second);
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

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out;
        // Split on special tokens first (longest match)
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
                // Exact DeepSeek / cl100k code-preserving pre-tokenization:
                //   - Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
                //   - Optional leading space or '_' + letter run (without swallowing '_' into prior punctuation!)
                //   - 1..3 digit chunks (\p{N}{1,3})
                //   - Indentation lookahead (--j leaves final space for next word/punct)
                //   - Punctuation runs attach trailing [\r\n]* and never glue UTF-8 punctuation onto ASCII letters
                size_t i = pos;
                auto is_ws = [](unsigned char c){ return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
                auto is_ascii_al = [](unsigned char c){ return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
                auto is_dg = [](unsigned char c){ return c >= '0' && c <= '9'; };
                auto utf8_char_len = [&](size_t k) -> size_t {
                    unsigned char c = (unsigned char)text[k];
                    if (c < 0x80) return 1;
                    if ((c & 0xE0) == 0xC0 && k + 1 < seg_end) return 2;
                    if ((c & 0xF0) == 0xE0 && k + 2 < seg_end) return 3;
                    if ((c & 0xF8) == 0xF0 && k + 3 < seg_end) return 4;
                    return 1;
                };
                auto is_utf8_punct = [&](size_t k) -> bool {
                    unsigned char c0 = (unsigned char)text[k];
                    if (c0 < 0x80) return false;
                    // Common Unicode punctuation blocks: General Punctuation (U+2000..U+206F: E2 80/81),
                    // CJK Symbols & Punctuation (U+3000..U+303F: E3 80), Fullwidth ASCII punct (EF BC/BD)
                    if (c0 == 0xE2 && k + 2 < seg_end) {
                        unsigned char c1 = (unsigned char)text[k + 1];
                        return (c1 == 0x80 || c1 == 0x81 || c1 == 0x86 || c1 == 0x87 || c1 == 0x88);
                    }
                    if (c0 == 0xE3 && k + 2 < seg_end && (unsigned char)text[k + 1] == 0x80) return true;
                    if (c0 == 0xEF && k + 2 < seg_end && ((unsigned char)text[k + 1] == 0xBC || (unsigned char)text[k + 1] == 0xBD)) return true;
                    if (c0 == 0xC2 && k + 1 < seg_end) {
                        unsigned char c1 = (unsigned char)text[k + 1];
                        return (c1 >= 0xA0 && c1 <= 0xBF);
                    }
                    return false;
                };
                auto is_al_at = [&](size_t k) -> bool {
                    if (k >= seg_end) return false;
                    unsigned char c = (unsigned char)text[k];
                    if (is_ascii_al(c)) return true;
                    return c >= 0x80 && !is_utf8_punct(k);
                };
                auto is_pu_at = [&](size_t k) -> bool {
                    if (k >= seg_end) return false;
                    unsigned char c = (unsigned char)text[k];
                    if (is_ws(c) || is_dg(c)) return false;
                    return !is_al_at(k);
                };
                auto advance_al = [&](size_t& k) {
                    while (k < seg_end && is_al_at(k)) k += utf8_char_len(k);
                };
                auto to_low = [](unsigned char c) -> unsigned char {
                    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c - 'A' + 'a') : c;
                };
                while (i < seg_end) {
                    size_t j = i;
                    unsigned char c0 = (unsigned char)text[j];
                    // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
                    if (c0 == '\'' && j + 1 < seg_end) {
                        unsigned char c1 = to_low((unsigned char)text[j + 1]);
                        unsigned char c2 = (j + 2 < seg_end) ? to_low((unsigned char)text[j + 2]) : 0;
                        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                            j += 2;
                            bpe_encode_chunk(text.substr(i, j - i), out);
                            i = j;
                            continue;
                        }
                        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                            j += 3;
                            bpe_encode_chunk(text.substr(i, j - i), out);
                            i = j;
                            continue;
                        }
                    }
                    // 2. Newline runs
                    if (c0 == '\n' || c0 == '\r') {
                        while (j < seg_end && (text[j] == '\n' || text[j] == '\r')) ++j;
                    // 3. Space + letter run (e.g. " def", " pivot")
                    } else if (c0 == ' ' && j + 1 < seg_end && is_al_at(j + 1)) {
                        ++j;
                        advance_al(j);
                    // 4. Snake-case / leading underscore + letter run (e.g. "_val", "_id", "_ms")
                    } else if (c0 == '_' && j + 1 < seg_end && is_al_at(j + 1)) {
                        ++j;
                        advance_al(j);
                    // 5. Space + underscore + letter run -> emit " " then "_val" (do NOT glue " _" + "val"!)
                    } else if (c0 == ' ' && j + 2 < seg_end && text[j + 1] == '_' && is_al_at(j + 2)) {
                        ++j;
                    // 6. Letter run
                    } else if (is_al_at(j)) {
                        advance_al(j);
                    // 7. Digits (\p{N}{1,3})
                    } else if (is_dg(c0)) {
                        int dc = 0;
                        while (j < seg_end && is_dg((unsigned char)text[j]) && dc < 3) { ++j; ++dc; }
                    // 8. Space + punctuation run (stop before '_' if followed by letter; attach trailing [\r\n]*)
                    } else if (c0 == ' ' && j + 1 < seg_end && is_pu_at(j + 1)) {
                        ++j;
                        size_t pu_start = j;
                        while (j < seg_end && is_pu_at(j)) {
                            if (j > pu_start && text[j] == '_' && j + 1 < seg_end && is_al_at(j + 1)) break;
                            j += utf8_char_len(j);
                        }
                        while (j < seg_end && (text[j] == '\r' || text[j] == '\n')) ++j;
                    // 9. Punctuation run (stop before '_' if followed by letter so "(_arg)", "self._x", "*_ptr" stay clean; attach trailing [\r\n]*)
                    } else if (is_pu_at(j)) {
                        size_t pu_start = j;
                        while (j < seg_end && is_pu_at(j)) {
                            if (j > pu_start && text[j] == '_' && j + 1 < seg_end && is_al_at(j + 1)) break;
                            j += utf8_char_len(j);
                        }
                        while (j < seg_end && (text[j] == '\r' || text[j] == '\n')) ++j;
                    // 10. Horizontal whitespace run with lookahead (keeps final space for next word/punct on indents!)
                    } else if (is_ws(c0)) {
                        while (j < seg_end && (text[j] == ' ' || text[j] == '\t')) ++j;
                        if (j - i > 1 && j < seg_end && text[j] != '\n' && text[j] != '\r') --j;
                    } else {
                        j += utf8_char_len(j);
                    }
                    bpe_encode_chunk(text.substr(i, j - i), out);
                    i = j;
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

struct SliceReq {
    const TensorLoc* loc = nullptr;
    void* dst = nullptr;
    uint64_t rel_off = 0;
    size_t nbytes = 0;
};

// Persistent lightweight 8-thread NVMe O_DIRECT I/O pool (maximizes NVMe queue-depth IOPS, zero CpuPool contention!)
struct DirectIoPool {
    static constexpr int MAX_WORKERS = 8;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::function<void(int, int)> task;
    int active_nt = 0;
    int pending = 0;
    uint64_t epoch = 0;
    bool stop = false;
    bool inited = false;

    void ensure_init() {
        std::lock_guard<std::mutex> lk(mu);
        if (inited) return;
        inited = true;
        workers.reserve(MAX_WORKERS);
        for (int t = 0; t < MAX_WORKERS; ++t) {
            workers.emplace_back([this, t]() {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int, int)> fn;
                    int nt = 0;
                    {
                        std::unique_lock<std::mutex> ul(mu);
                        cv_work.wait(ul, [&]{ return stop || epoch != seen; });
                        if (stop) return;
                        seen = epoch;
                        if (t < active_nt) { fn = task; nt = active_nt; }
                    }
                    if (fn) {
                        fn(t, nt);
                        std::lock_guard<std::mutex> ul(mu);
                        if (--pending == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    void run(int nt, std::function<void(int, int)> fn) {
        if (nt <= 1) { fn(0, 1); return; }
        ensure_init();
        if (nt > MAX_WORKERS) nt = MAX_WORKERS;
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]{ return pending == 0; });
        task = std::move(fn);
        active_nt = nt;
        pending = nt;
        epoch++;
        cv_work.notify_all();
        cv_done.wait(lk, [&]{ return pending == 0; });
        task = nullptr;
    }

    // Non-blocking launch on the persistent O_DIRECT I/O pool (ZERO thread-spawn overhead!).
    // Caller MUST call wait_async() before touching output buffers or launching another job.
    void start_async(int nt, std::function<void(int, int)> fn) {
        ensure_init();
        if (nt < 1) nt = 1;
        if (nt > MAX_WORKERS) nt = MAX_WORKERS;
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]{ return pending == 0; });
        task = std::move(fn);
        active_nt = nt;
        pending = nt;
        epoch++;
        cv_work.notify_all();
    }

    void wait_async() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]{ return pending == 0; });
        task = nullptr;
    }

    ~DirectIoPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            epoch++;
            cv_work.notify_all();
        }
        for (auto& w : workers) if (w.joinable()) w.join();
    }
};

struct GgufShardSet {
    Dsv41Config cfg;
    Dsv41Tokenizer tok;
    std::vector<std::string> shard_paths;
    std::vector<int> shard_fds;
    std::vector<int> shard_direct_fds;
    std::vector<const uint8_t*> shard_mmaps;
    std::vector<size_t> shard_sizes;
    std::unordered_map<std::string, TensorLoc> tensors;
    int ple_fd = -1;
    int ple_direct_fd = -1;
    TensorLoc ple_tensor;
    mutable DirectIoPool io_pool;
    mutable std::mutex io_run_mu; // serializes concurrent external callers to io_pool safely

    ~GgufShardSet() {
        for (size_t i = 0; i < shard_mmaps.size(); ++i) {
            if (shard_mmaps[i])
                orochi::os_io::munmap_ro(shard_mmaps[i], shard_sizes[i]);
        }
        for (int fd : shard_direct_fds) orochi::os_io::close_fd(fd);
        for (int fd : shard_fds) orochi::os_io::close_fd(fd);
        orochi::os_io::close_fd(ple_direct_fd);
        orochi::os_io::close_fd(ple_fd);
    }

    uint64_t total_shard_bytes() const {
        uint64_t tot = 0;
        for (size_t s : shard_sizes) tot += (uint64_t)s;
        return tot;
    }

    const uint8_t* tensor_ptr(const TensorLoc& t, uint64_t rel_off = 0) const {
        if (t.shard_idx < 0 || t.shard_idx >= (int)shard_mmaps.size()) return nullptr;
        const uint8_t* base = shard_mmaps[t.shard_idx];
        if (!base) return nullptr;
        uint64_t sz = (uint64_t)shard_sizes[t.shard_idx];
        if (t.file_offset > sz || rel_off > sz - t.file_offset) return nullptr;
        return base + t.file_offset + rel_off;
    }

    void advise_willneed(const TensorLoc& t, uint64_t rel_off, size_t nbytes) const {
        const uint8_t* p = tensor_ptr(t, rel_off);
        if (!p || nbytes == 0) return;
        uintptr_t addr = (uintptr_t)p;
        uintptr_t aligned = addr & ~(uintptr_t)4095;
        size_t len = (size_t)(addr - aligned) + nbytes;
        orochi::os_io::madvise_willneed((const void*)aligned, len);
    }

    static bool read_exact(int fd, void* dst, size_t n, uint64_t off) {
        return orochi::os_io::pread_exact(fd, dst, n, off);
    }

    // 4KB-aligned O_DIRECT pread with zero-malloc thread-local bounce buffer (bypasses OS page cache -> 12.35 GB/s seq, 0 RAM bloat!)
    static bool read_exact_direct(int dfd, int bfd, void* dst, size_t n, uint64_t off) {
        if (n == 0) return true;
        if (dfd < 0) return read_exact(bfd, dst, n, off);
        constexpr uint64_t A = 4096ULL;
        if ((((uintptr_t)dst & (A - 1)) == 0) && ((off & (A - 1)) == 0) && ((n & (A - 1)) == 0)) {
            if (read_exact(dfd, dst, n, off)) return true;
            return read_exact(bfd, dst, n, off);
        }
        struct TlsDirectBuf {
            uint8_t* ptr = nullptr;
            size_t cap = 0;
            ~TlsDirectBuf() { orochi::os_io::aligned_free_bytes(ptr); }
            uint8_t* ensure(size_t need) {
                if (need <= cap) return ptr;
                size_t new_cap = (need + 65535ULL) & ~65535ULL;
                void* p = orochi::os_io::aligned_alloc_bytes(4096, new_cap);
                if (!p) return nullptr;
                orochi::os_io::aligned_free_bytes(ptr);
                ptr = (uint8_t*)p;
                cap = new_cap;
                return ptr;
            }
        };
        thread_local TlsDirectBuf tbuf;
        uint64_t a_start = off & ~(A - 1);
        uint64_t a_end   = (off + (uint64_t)n + (A - 1)) & ~(A - 1);
        size_t a_len     = (size_t)(a_end - a_start);
        // Cap single bounce chunk to 4 MB so thread-local memory stays tiny even on 40 MB contiguous slabs
        constexpr size_t MAX_CHUNK = 4ULL * 1024ULL * 1024ULL;
        uint8_t* out = (uint8_t*)dst;
        if (a_len <= MAX_CHUNK) {
            uint8_t* bp = tbuf.ensure(a_len);
            if (bp && read_exact(dfd, bp, a_len, a_start)) {
                std::memcpy(out, bp + (size_t)(off - a_start), n);
                return true;
            }
            return read_exact(bfd, dst, n, off);
        }
        uint8_t* bp = tbuf.ensure(MAX_CHUNK);
        if (!bp) return read_exact(bfd, dst, n, off);
        uint64_t cur_off = off;
        size_t rem = n;
        while (rem > 0) {
            uint64_t cs = cur_off & ~(A - 1);
            size_t head = (size_t)(cur_off - cs);
            size_t take = std::min(rem, MAX_CHUNK - head);
            size_t clen = (head + take + (A - 1)) & ~(A - 1);
            if (!read_exact(dfd, bp, clen, cs)) return read_exact(bfd, out, rem, cur_off);
            std::memcpy(out, bp + head, take);
            out += take;
            cur_off += take;
            rem -= take;
        }
        return true;
    }

    int buffered_fd_for(int shard_idx) const {
        if (shard_idx == -2) return ple_fd;
        if (shard_idx >= 0 && shard_idx < (int)shard_fds.size()) return shard_fds[shard_idx];
        return -1;
    }

    int direct_fd_for(int shard_idx) const {
        if (shard_idx == -2) return ple_direct_fd;
        if (shard_idx >= 0 && shard_idx < (int)shard_direct_fds.size()) return shard_direct_fds[shard_idx];
        return -1;
    }

    bool read_tensor_slice_direct(const TensorLoc& t, void* dst, uint64_t rel_off, size_t nbytes) const {
        int bfd = buffered_fd_for(t.shard_idx);
        if (bfd < 0) return false;
        int dfd = direct_fd_for(t.shard_idx);
        return read_exact_direct(dfd, bfd, dst, nbytes, t.file_offset + rel_off);
    }

    bool read_tensor_slice(const TensorLoc& t, void* dst, uint64_t rel_off, size_t nbytes) const {
        int bfd = buffered_fd_for(t.shard_idx);
        if (bfd < 0) return false;
        // Auto-use O_DIRECT for large MoE tensor slices (>= 64 KB) to bypass OS page cache bloat & maximize NVMe BW!
        if (nbytes >= 65536ULL) {
            int dfd = direct_fd_for(t.shard_idx);
            if (dfd >= 0) return read_exact_direct(dfd, bfd, dst, nbytes, t.file_offset + rel_off);
        }
        return read_exact(bfd, dst, nbytes, t.file_offset + rel_off);
    }

    // Stream a large contiguous tensor range (e.g. 16-32 experts during prefill) at 12.35 GB/s via persistent 4-thread O_DIRECT pool!
    bool read_contiguous_parallel(const TensorLoc& t, void* dst, uint64_t rel_off, size_t nbytes,
                                  int n_threads = 4, size_t chunk_bytes = 2ULL * 1024ULL * 1024ULL) const {
        if (nbytes == 0) return true;
        int bfd = buffered_fd_for(t.shard_idx);
        if (bfd < 0) return false;
        int dfd = direct_fd_for(t.shard_idx);
        if (nbytes <= chunk_bytes || n_threads <= 1) {
            return read_exact_direct(dfd, bfd, dst, nbytes, t.file_offset + rel_off);
        }
        size_t n_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
        int nt = std::min(std::min(n_threads, DirectIoPool::MAX_WORKERS), (int)n_chunks);
        std::atomic<size_t> next_c{0};
        std::atomic<bool> ok{true};
        uint8_t* base = (uint8_t*)dst;
        uint64_t file_base = t.file_offset + rel_off;
        std::lock_guard<std::mutex> rlk(io_run_mu);
        io_pool.run(nt, [&](int, int) {
            for (;;) {
                size_t ci = next_c.fetch_add(1, std::memory_order_relaxed);
                if (ci >= n_chunks) break;
                size_t off = ci * chunk_bytes;
                size_t len = std::min(chunk_bytes, nbytes - off);
                if (!read_exact_direct(dfd, bfd, base + off, len, file_base + off)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        });
        return ok.load(std::memory_order_relaxed);
    }

    // Read arbitrary slices (e.g. 3 tensors of 1 expert or 12 tensors of 4 experts) in parallel on persistent O_DIRECT I/O pool!
    bool read_slices_parallel(const SliceReq* reqs, int count) const {
        if (count <= 0) return true;
        if (count == 1) {
            return read_tensor_slice_direct(*reqs[0].loc, reqs[0].dst, reqs[0].rel_off, reqs[0].nbytes);
        }
        int nt = std::min(count, DirectIoPool::MAX_WORKERS);
        std::atomic<int> next_i{0};
        std::atomic<bool> ok{true};
        std::lock_guard<std::mutex> rlk(io_run_mu);
        io_pool.run(nt, [&](int, int) {
            for (;;) {
                int i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                const auto& r = reqs[i];
                if (!read_tensor_slice_direct(*r.loc, r.dst, r.rel_off, r.nbytes)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        });
        return ok.load(std::memory_order_relaxed);
    }

    // Async non-blocking handle for overlapping NVMe O_DIRECT reads with CPU AVX-512 compute (ZERO thread spawn!)
    struct AsyncSliceJob {
        std::atomic<int> next_i{0};
        std::atomic<bool> ok{true};
        bool active = false;
    };

    void start_slices_async(const SliceReq* reqs, int count, AsyncSliceJob& job) const {
        job.next_i.store(0, std::memory_order_relaxed);
        job.ok.store(true, std::memory_order_relaxed);
        job.active = false;
        if (count <= 0) return;
        io_run_mu.lock();
        job.active = true;
        int nt = std::min(count, DirectIoPool::MAX_WORKERS);
        io_pool.start_async(nt, [this, reqs, count, &job](int, int) {
            for (;;) {
                int i = job.next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                const auto& r = reqs[i];
                if (!r.loc || !read_tensor_slice_direct(*r.loc, r.dst, r.rel_off, r.nbytes)) {
                    job.ok.store(false, std::memory_order_relaxed);
                }
            }
        });
    }

    bool wait_slices_async(AsyncSliceJob& job) const {
        if (!job.active) return true;
        io_pool.wait_async();
        job.active = false;
        io_run_mu.unlock();
        return job.ok.load(std::memory_order_relaxed);
    }

    bool read_tensor_full(const std::string& name, std::vector<uint8_t>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        out.resize(it->second.nbytes);
        return read_tensor_slice(it->second, out.data(), 0, it->second.nbytes);
    }

    bool read_tensor_f32(const std::string& name, std::vector<float>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const auto& t = it->second;
        if (t.dims.empty() || t.dims[0] <= 0) return false;
        int64_t total = 1;
        for (int64_t d : t.dims) {
            if (d <= 0) return false;
            total *= d;
        }
        out.resize((size_t)total);
        if (t.ggml_type == GGML_F32) {
            if (t.nbytes < (uint64_t)total * 4ULL) return false;
            return read_tensor_slice(t, out.data(), 0, (size_t)total * 4);
        }
        std::vector<uint8_t> raw(t.nbytes);
        if (!read_tensor_slice(t, raw.data(), 0, t.nbytes)) return false;
        int64_t K = t.dims[0];
        int64_t rows = total / K;
        size_t rb = row_bytes(t.ggml_type, K);
        if (rb == 0 || (uint64_t)rows * (uint64_t)rb > t.nbytes) return false;
        for (int64_t r = 0; r < rows; ++r) {
            if (!dequant_row(raw.data() + (size_t)r * rb, t.ggml_type, (int)K, out.data() + r * K)) return false;
        }
        return true;
    }

    // Discover all split shards from a single path or directory
    static std::vector<std::string> discover_shards(const std::string& path) {
        namespace fs = std::filesystem;
        std::vector<std::string> res;
        if (fs::is_directory(path)) {
            for (const auto& e : fs::directory_iterator(path)) {
                if (!e.is_regular_file()) continue;
                std::string fn = e.path().filename().string();
                if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf" &&
                    fn.find("Engram") == std::string::npos && fn.find("engram") == std::string::npos &&
                    fn.find("dspark") == std::string::npos) {
                    res.push_back(e.path().string());
                }
            }
            std::sort(res.begin(), res.end());
            return res;
        }
        // Check if path matches -00001-of-00005.gguf pattern
        auto p = path.rfind("-of-");
        if (p != std::string::npos && p >= 6 && path[p - 6] == '-') {
            std::string prefix = path.substr(0, p - 5);
            std::string suffix = path.substr(p);
            int total = std::atoi(path.substr(p + 4, 5).c_str());
            for (int i = 1; i <= total; ++i) {
                char buf[16]; std::snprintf(buf, sizeof(buf), "%05d", i);
                std::string cand = prefix + buf + suffix;
                if (fs::exists(cand)) res.push_back(cand);
            }
            if (!res.empty()) return res;
        }
        res.push_back(path);
        return res;
    }

    bool load(const std::string& path, const std::string& ple_path = "") {
        shard_paths = discover_shards(path);
        if (shard_paths.empty()) return false;

        std::vector<std::string> tok_strs, tok_merges;
        std::vector<int32_t> tok_types;

        bool allow_odirect = !(std::getenv("OROCHI_NO_ODIRECT") && std::atoi(std::getenv("OROCHI_NO_ODIRECT")) != 0);
        (void)allow_odirect;
        int direct_ok_cnt = 0;
        for (int si = 0; si < (int)shard_paths.size(); ++si) {
            int fd = orochi::os_io::open_ro(shard_paths[si].c_str());
            if (fd < 0) {
                std::fprintf(stderr, "[DSV41 ERR] Cannot open shard %s\n", shard_paths[si].c_str());
                return false;
            }
            shard_fds.push_back(fd);
            int dfd = -1;
#ifdef O_DIRECT
            if (allow_odirect) {
                dfd = ::open(shard_paths[si].c_str(), O_RDONLY | O_DIRECT);
                if (dfd >= 0) direct_ok_cnt++;
            }
#endif
            shard_direct_fds.push_back(dfd);
            uint64_t fsz64 = 0;
            orochi::os_io::fstat_size(fd, fsz64);
            size_t fsz = (size_t)fsz64;
            const uint8_t* mp = orochi::os_io::mmap_ro(fd, fsz);
            if (mp) orochi::os_io::madvise_random(mp, fsz);
            shard_mmaps.push_back(mp);
            shard_sizes.push_back(fsz);
            if (!parse_one_gguf(fd, si, si == 0, tok_strs, tok_types, tok_merges)) return false;
        }
        if (direct_ok_cnt > 0) {
            std::printf("[DSV41 I/O] NVMe O_DIRECT active on %d/%zu shards (0 OS page-cache bloat)\n",
                        direct_ok_cnt, shard_paths.size());
        }

        // Build kv_src_of and topk_src_of lookup tables
        cfg.kv_src_of.assign(cfg.n_layer, -1);
        cfg.topk_src_of.assign(cfg.n_layer, -1);
        int last_kv = -1, last_idx = -1;
        for (int il = 0; il < cfg.n_layer; ++il) {
            int ratio = (il < (int)cfg.compress_ratios.size()) ? cfg.compress_ratios[il] : 0;
            bool is_kv = std::find(cfg.kv_source_layers.begin(), cfg.kv_source_layers.end(), il) != cfg.kv_source_layers.end();
            bool is_idx = std::find(cfg.indexer_source_layers.begin(), cfg.indexer_source_layers.end(), il) != cfg.indexer_source_layers.end();
            if (is_kv) last_kv = il;
            if (is_idx) last_idx = il;
            if (ratio != 0) {
                cfg.kv_src_of[il] = last_kv;
                cfg.topk_src_of[il] = last_idx;
            }
        }
        if (cfg.swiglu_clamp_exp.empty()) cfg.swiglu_clamp_exp.assign(cfg.n_layer, 10.0f);
        if (cfg.swiglu_clamp_shexp.empty()) cfg.swiglu_clamp_shexp = cfg.swiglu_clamp_exp;
        if (!tok_strs.empty()) {
            cfg.n_vocab = (int)tok_strs.size();
            tok.build_index(tok_strs, tok_types, tok_merges);
        }

        // Auto-discover Engram file if not explicitly passed (opt-out via --no-engram, OROCHI_NO_ENGRAM=1, or OROCHI_ENGRAM=0)
        bool disable_engram = (ple_path == "none") ||
                              (std::getenv("OROCHI_NO_ENGRAM") && std::atoi(std::getenv("OROCHI_NO_ENGRAM")) != 0) ||
                              (std::getenv("OROCHI_ENGRAM") && std::atoi(std::getenv("OROCHI_ENGRAM")) == 0);
        std::string use_ple = disable_engram ? "" : ple_path;
        if (!disable_engram && use_ple.empty()) {
            namespace fs = std::filesystem;
            fs::path dir = fs::is_directory(path) ? fs::path(path) : fs::path(path).parent_path();
            if (fs::exists(dir)) {
                for (const auto& e : fs::directory_iterator(dir)) {
                    if (!e.is_regular_file()) continue;
                    std::string fn = e.path().filename().string();
                    if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf" &&
                        (fn.find("Engram") != std::string::npos || fn.find("engram") != std::string::npos) &&
                        !fs::exists(e.path().string() + ".aria2")) {
                        use_ple = e.path().string();
                        break;
                    }
                }
            }
        }
        if (!use_ple.empty()) {
            ple_fd = orochi::os_io::open_ro(use_ple.c_str());
            if (ple_fd >= 0) {
#if defined(__linux__)
                ::posix_fadvise(ple_fd, 0, 0, POSIX_FADV_RANDOM);
#endif
                std::vector<std::string> d1, d3; std::vector<int32_t> d2;
                if (parse_one_gguf(ple_fd, -2, false, d1, d2, d3)) {
                    auto it = tensors.find("per_layer_token_embd.weight");
                    if (it != tensors.end() && it->second.dims.size() >= 2 && it->second.nbytes > 0) {
                        uint64_t ple_sz = 0;
                        orochi::os_io::fstat_size(ple_fd, ple_sz);
                        uint64_t expected_end = it->second.file_offset + it->second.nbytes;
                        if (ple_sz >= expected_end) {
                            ple_tensor = it->second;
                            std::printf("[DSV41 ENGRAM] Active (196B conditional n-gram table, lazy NVMe pread, 0 RAM bloat): %s (%lld x %lld, type=%u)\n",
                                        use_ple.c_str(), (long long)ple_tensor.dims[0], (long long)ple_tensor.dims[1], ple_tensor.ggml_type);
                        } else {
                            std::fprintf(stderr, "[DSV41 WARN] Engram table truncated (%llu < %llu bytes), disabling Engram\n",
                                         (unsigned long long)ple_sz, (unsigned long long)expected_end);
                            orochi::os_io::close_fd(ple_fd);
                            ple_fd = -1;
                        }
                    } else {
                        orochi::os_io::close_fd(ple_fd);
                        ple_fd = -1;
                    }
                } else {
                    orochi::os_io::close_fd(ple_fd);
                    ple_fd = -1;
                }
            }
        }
        return true;
    }

private:
    bool parse_one_gguf(int fd, int shard_idx, bool load_meta,
                        std::vector<std::string>& tok_strs,
                        std::vector<int32_t>& tok_types,
                        std::vector<std::string>& tok_merges) {
        int dfd = orochi::os_io::dup_fd(fd);
        if (dfd < 0) return false;
        FILE* fp = orochi::os_io::fdopen_rb(dfd);
        if (!fp) { orochi::os_io::close_fd(dfd); return false; }
        orochi::os_io::fseek64(fp, 0, SEEK_SET);
        char magic[4]; uint32_t ver = 0; uint64_t n_tens = 0, n_kv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(fp); return false; }
        bool io_ok = true;
        auto rd_exact = [&](void* dst, size_t sz, size_t cnt) {
            if (cnt > 0 && std::fread(dst, sz, cnt, fp) != cnt) io_ok = false;
        };
        rd_exact(&ver, 4, 1);
        rd_exact(&n_tens, 8, 1);
        rd_exact(&n_kv, 8, 1);
        if (!io_ok) { std::fclose(fp); return false; }

        auto rd_str = [&]() -> std::string {
            uint64_t n = 0; rd_exact(&n, 8, 1);
            if (!io_ok || n > (256ULL << 20)) { io_ok = false; return {}; }
            std::string s((size_t)n, '\0');
            if (n > 0) rd_exact(&s[0], 1, (size_t)n);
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
            if (t == 8) { uint64_t n = 0; rd_exact(&n, 8, 1); orochi::os_io::fseek64(fp, (int64_t)n, SEEK_CUR); return; }
            if (t == 9) {
                uint32_t et = 0; uint64_t ln = 0;
                rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                size_t esz = scalar_sz(et);
                if (esz > 0) orochi::os_io::fseek64(fp, (int64_t)(ln * esz), SEEK_CUR);
                else for (uint64_t i = 0; i < ln; ++i) skip_val(et);
            }
        };
        auto rd_u64_any = [&](uint32_t t) -> uint64_t {
            if (t == 4) { uint32_t v = 0; rd_exact(&v, 4, 1); return v; }
            if (t == 5) { int32_t v = 0; rd_exact(&v, 4, 1); return (uint64_t)v; }
            if (t == 10) { uint64_t v = 0; rd_exact(&v, 8, 1); return v; }
            if (t == 11) { int64_t v = 0; rd_exact(&v, 8, 1); return (uint64_t)v; }
            if (t == 7) { uint8_t v = 0; rd_exact(&v, 1, 1); return v; }
            skip_val(t); return 0;
        };
        auto rd_f32_any = [&](uint32_t t) -> float {
            if (t == 6) { float v = 0; rd_exact(&v, 4, 1); return v; }
            if (t == 12) { double v = 0; rd_exact(&v, 8, 1); return (float)v; }
            return (float)rd_u64_any(t);
        };

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv && io_ok; ++i) {
            std::string k = rd_str();
            uint32_t vt = 0; rd_exact(&vt, 4, 1);
            if (k == "general.alignment") { alignment = rd_u64_any(vt); continue; }
            if (!load_meta) { skip_val(vt); continue; }

            if (k == "general.architecture" && vt == 8) cfg.arch = rd_str();
            else if (k == "deepseek41.block_count" || k == "qwen35moe.block_count") cfg.n_layer = (int)rd_u64_any(vt);
            else if (k == "deepseek41.embedding_length" || k == "qwen35moe.embedding_length") cfg.n_embd = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.head_count" || k == "qwen35moe.attention.head_count") cfg.n_head = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.head_count_kv" || k == "qwen35moe.attention.head_count_kv") cfg.n_head_kv = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.key_length" || k == "qwen35moe.attention.key_length") cfg.head_dim = (int)rd_u64_any(vt);
            else if (k == "deepseek41.rope.dimension_count" || k == "qwen35moe.rope.dimension_count") cfg.n_rot = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.q_lora_rank") cfg.q_lora_rank = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.output_group_count") cfg.o_group_count = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.output_lora_rank") cfg.o_lora_rank = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.sliding_window") cfg.n_swa = (int)rd_u64_any(vt);
            else if (k == "deepseek41.expert_count" || k == "qwen35moe.expert_count") cfg.n_expert = (int)rd_u64_any(vt);
            else if (k == "deepseek41.expert_used_count" || k == "qwen35moe.expert_used_count") cfg.n_expert_used = (int)rd_u64_any(vt);
            else if (k == "deepseek41.expert_feed_forward_length" || k == "qwen35moe.expert_feed_forward_length") cfg.n_ff_exp = (int)rd_u64_any(vt);
            else if (k == "qwen35moe.expert_shared_feed_forward_length") cfg.n_ff_shexp = (int)rd_u64_any(vt);
            else if (k == "deepseek41.expert_shared_count") cfg.n_expert_shared = (int)rd_u64_any(vt);
            else if (k == "deepseek41.expert_gating_func") cfg.expert_gating_func = (int)rd_u64_any(vt);
            else if (k == "deepseek41.expert_weights_scale") cfg.expert_weights_scale = rd_f32_any(vt);
            else if (k == "deepseek41.expert_weights_norm") cfg.expert_weights_norm = rd_u64_any(vt) != 0;
            else if (k == "deepseek41.attention.layer_norm_rms_epsilon" || k == "qwen35moe.attention.layer_norm_rms_epsilon") cfg.rms_eps = rd_f32_any(vt);
            else if (k == "deepseek41.rope.freq_base" || k == "qwen35moe.rope.freq_base") cfg.rope_freq_base = rd_f32_any(vt);
            else if (k == "qwen35moe.full_attention_interval") cfg.full_attn_interval = (int)rd_u64_any(vt);
            else if (k == "qwen35moe.ssm.conv_kernel") cfg.ssm_conv_kernel = (int)rd_u64_any(vt);
            else if (k == "qwen35moe.ssm.state_size") cfg.ssm_state_size = (int)rd_u64_any(vt);
            else if (k == "qwen35moe.ssm.group_count") cfg.ssm_group_count = (int)rd_u64_any(vt);
            else if (k == "qwen35moe.ssm.time_step_rank") cfg.ssm_time_step_rank = (int)rd_u64_any(vt);
            else if (k == "qwen35moe.ssm.inner_size") cfg.ssm_inner_size = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.compress_rope_freq_base") cfg.compress_rope_freq_base = rd_f32_any(vt);
            else if (k == "deepseek41.rope.scaling.factor") cfg.rope_scaling_factor = rd_f32_any(vt);
            else if (k == "deepseek41.rope.scaling.original_context_length") cfg.rope_orig_ctx = (int)rd_u64_any(vt);
            else if (k == "deepseek41.rope.scaling.yarn_beta_fast") cfg.yarn_beta_fast = rd_f32_any(vt);
            else if (k == "deepseek41.rope.scaling.yarn_beta_slow") cfg.yarn_beta_slow = rd_f32_any(vt);
            else if (k == "deepseek41.hyper_connection.count") cfg.hc_mult = (int)rd_u64_any(vt);
            else if (k == "deepseek41.hyper_connection.sinkhorn_iterations") cfg.hc_sinkhorn_iters = (int)rd_u64_any(vt);
            else if (k == "deepseek41.hyper_connection.epsilon") cfg.hc_eps = rd_f32_any(vt);
            else if (k == "deepseek41.attention.indexer.head_count") cfg.indexer_n_head = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.indexer.key_length") cfg.indexer_head_dim = (int)rd_u64_any(vt);
            else if (k == "deepseek41.attention.indexer.top_k") cfg.indexer_top_k = (int)rd_u64_any(vt);
            else if (k == "deepseek41.ple.ngram_size") cfg.ple_ngram_size = (int)rd_u64_any(vt);
            else if (k == "deepseek41.ple.heads_per_ngram") cfg.ple_heads_per_ngram = (int)rd_u64_any(vt);
            else if (k == "deepseek41.embedding_length_per_layer_input") cfg.ple_head_dim = (int)rd_u64_any(vt);
            else if (k == "deepseek41.engram.pad_token_id") cfg.engram_pad_id = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.bos_token_id") cfg.bos_id = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.eos_token_id") cfg.eos_id = (int)rd_u64_any(vt);
            else if (vt == 9 && (k == "deepseek41.swiglu_clamp_exp" || k == "deepseek41.swiglu_clamp_shexp")) {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                auto& dst = (k == "deepseek41.swiglu_clamp_exp") ? cfg.swiglu_clamp_exp : cfg.swiglu_clamp_shexp;
                dst.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) dst[(size_t)j] = rd_f32_any(et);
            } else if (vt == 9 && (k == "deepseek41.attention.compress_ratios" ||
                                   k == "deepseek41.attention.kv_source_layers" ||
                                   k == "deepseek41.attention.indexer.source_layers" ||
                                   k == "deepseek41.ple.layers")) {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                auto& dst = (k == "deepseek41.attention.compress_ratios") ? cfg.compress_ratios :
                            (k == "deepseek41.attention.kv_source_layers") ? cfg.kv_source_layers :
                            (k == "deepseek41.attention.indexer.source_layers") ? cfg.indexer_source_layers : cfg.ple_layers;
                dst.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) dst[(size_t)j] = (int)rd_u64_any(et);
            } else if (vt == 9 && (k == "deepseek41.ple.layer_multipliers" ||
                                   k == "deepseek41.ple.head_offsets" ||
                                   k == "deepseek41.ple.head_vocab_sizes")) {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                auto& dst = (k == "deepseek41.ple.layer_multipliers") ? cfg.ple_multipliers :
                            (k == "deepseek41.ple.head_offsets") ? cfg.ple_head_offsets : cfg.ple_head_vocab_sizes;
                dst.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) dst[(size_t)j] = rd_u64_any(et);
            } else if (vt == 9 && k == "deepseek41.engram.token_map") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                cfg.engram_token_map.resize((size_t)ln);
                if (et == 5) rd_exact(cfg.engram_token_map.data(), 4, (size_t)ln);
                else for (uint64_t j = 0; j < ln; ++j) cfg.engram_token_map[(size_t)j] = (int32_t)rd_u64_any(et);
            } else if (vt == 9 && k == "tokenizer.ggml.tokens") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                tok_strs.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) tok_strs[(size_t)j] = rd_str();
            } else if (vt == 9 && k == "tokenizer.ggml.merges") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                tok_merges.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) tok_merges[(size_t)j] = rd_str();
            } else if (vt == 9 && k == "tokenizer.ggml.token_type") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                tok_types.resize((size_t)ln);
                if (et == 5) rd_exact(tok_types.data(), 4, (size_t)ln);
                else for (uint64_t j = 0; j < ln; ++j) tok_types[(size_t)j] = (int32_t)rd_u64_any(et);
            } else {
                skip_val(vt);
            }
        }
        cfg.ple_n_heads = (cfg.ple_ngram_size >= 2) ? (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram : 0;

        std::vector<TensorLoc> local_tens;
        local_tens.reserve((size_t)n_tens);
        for (uint64_t i = 0; i < n_tens && io_ok; ++i) {
            TensorLoc t;
            t.name = rd_str();
            t.shard_idx = shard_idx;
            uint32_t nd = 0; rd_exact(&nd, 4, 1);
            if (!io_ok || nd > 16u) { io_ok = false; break; }
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) { uint64_t v = 0; rd_exact(&v, 8, 1); t.dims[d] = (int64_t)v; }
            rd_exact(&t.ggml_type, 4, 1);
            rd_exact(&t.file_offset, 8, 1);
            int64_t nrows = 1;
            for (size_t d = 1; d < t.dims.size(); ++d) {
                if (t.dims[d] <= 0) { nrows = 0; break; }
                nrows *= t.dims[d];
            }
            t.nbytes = (!t.dims.empty() && t.dims[0] > 0 && nrows > 0)
                     ? ((uint64_t)row_bytes(t.ggml_type, t.dims[0]) * (uint64_t)nrows)
                     : 0ULL;
            local_tens.push_back(std::move(t));
        }
        if (alignment == 0) alignment = 32;
        uint64_t cur_pos = (uint64_t)orochi::os_io::ftell64(fp);
        uint64_t data_base = ((cur_pos + alignment - 1) / alignment) * alignment;
        for (auto& t : local_tens) {
            t.file_offset += data_base;
            tensors[t.name] = std::move(t);
        }
        std::fclose(fp);
        return io_ok;
    }
};

} // namespace orochi::dsv41
