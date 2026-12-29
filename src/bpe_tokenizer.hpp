#pragma once
// bpe_tokenizer.hpp — Zero-dependency Pure C++17 Hugging Face `tokenizer.json` BPE Tokenizer
// ZERO Python! Supports Qwen2.5, Qwen3, Qwen3.5, Llama-3, DeepSeek, Mistral byte-level BPE.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi {

class BpeTokenizer {
public:
    std::unordered_map<std::string, int> vocab;
    std::vector<std::string> id_to_tok;
    std::unordered_map<std::string, int> merges; // "tokA\x01tokB" -> rank
    std::vector<std::pair<std::string, int>> added_tokens; // sorted longest-first

    std::string byte_to_u8[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte;
    bool use_tekken_pretok = false;
    bool use_metaspace = false;

    BpeTokenizer() { init_byte_table(); }

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) { s.push_back((char)cp); }
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init_byte_table() {
        bool printable[256]{};
        for (int b = 33; b <= 126; ++b) printable[b] = true;
        for (int b = 161; b <= 172; ++b) printable[b] = true;
        for (int b = 174; b <= 255; ++b) printable[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = printable[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            byte_to_u8[b] = cp_to_utf8(cp);
            u8_to_byte[byte_to_u8[b]] = (uint8_t)b;
        }
    }

    // Minimal fast JSON string decoder starting at opening '"'
    static bool parse_json_str(const std::string& s, size_t& pos, std::string& out) {
        if (pos >= s.size() || s[pos] != '"') return false;
        out.clear();
        ++pos;
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < s.size()) {
                char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'u' && pos + 4 <= s.size()) {
                    uint32_t cp = (uint32_t)std::strtoul(s.substr(pos, 4).c_str(), nullptr, 16);
                    pos += 4;
                    // Handle surrogate pair
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t lo = (uint32_t)std::strtoul(s.substr(pos + 2, 4).c_str(), nullptr, 16);
                        pos += 6;
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        out.push_back((char)(0xF0 | (cp >> 18)));
                        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out += cp_to_utf8(cp);
                    }
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static void skip_ws(const std::string& s, size_t& p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }

    bool load(const std::string& model_dir) {
        std::ifstream f(model_dir + "/tokenizer.json", std::ios::binary);
        if (!f) { fprintf(stderr, "[OROCHI ERR] Missing %s/tokenizer.json\n", model_dir.c_str()); return false; }
        std::string js((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        {
            size_t pt = js.find("\"pre_tokenizer\"");
            if (pt != std::string::npos) {
                std::string head = js.substr(pt, std::min<size_t>(1024, js.size() - pt));
                use_tekken_pretok = (head.find("p{Lu}") != std::string::npos);
            }
            size_t dc = js.find("\"decoder\"");
            if (dc != std::string::npos) {
                // Scope strictly to the "decoder" JSON value (never spill into post_processor/added_tokens containing "▁"!)
                size_t d_colon = js.find(':', dc + 9);
                std::string dhead;
                if (d_colon != std::string::npos) {
                    size_t p = d_colon + 1;
                    skip_ws(js, p);
                    if (p < js.size() && js[p] == '{') {
                        int depth = 0;
                        bool in_s = false;
                        size_t start = p;
                        while (p < js.size() && p - start < 2048) {
                            char c = js[p];
                            if (in_s) {
                                if (c == '\\' && p + 1 < js.size()) { p += 2; continue; }
                                if (c == '"') in_s = false;
                            } else {
                                if (c == '"') in_s = true;
                                else if (c == '{') ++depth;
                                else if (c == '}') { if (--depth == 0) { ++p; break; } }
                            }
                            ++p;
                        }
                        dhead = js.substr(start, p - start);
                    }
                }
                if (dhead.find("ByteFallback") != std::string::npos || dhead.find("Metaspace") != std::string::npos) {
                    use_metaspace = true;
                } else if (dhead.find("ByteLevel") != std::string::npos) {
                    use_metaspace = false;
                } else if (dhead.find("\xE2\x96\x81") != std::string::npos || dhead.find("\\u2581") != std::string::npos) {
                    use_metaspace = true;
                }
            }
        }

        // 1. Parse added_tokens array
        size_t at = js.find("\"added_tokens\"");
        if (at != std::string::npos) {
            size_t lb = js.find('[', at);
            if (lb != std::string::npos) {
                size_t p = lb + 1;
                int depth = 1;
                while (p < js.size() && depth > 0) {
                    if (js[p] == '[') depth++;
                    else if (js[p] == ']') { depth--; if (depth == 0) break; }
                    else if (js[p] == '{') {
                        size_t oend = js.find('}', p);
                        if (oend == std::string::npos) break;
                        std::string obj = js.substr(p, oend - p + 1);
                        size_t idp = obj.find("\"id\"");
                        size_t ctp = obj.find("\"content\"");
                        if (idp != std::string::npos && ctp != std::string::npos) {
                            size_t c1 = obj.find(':', idp) + 1;
                            int id = (int)std::strtol(obj.c_str() + c1, nullptr, 10);
                            size_t c2 = obj.find('"', obj.find(':', ctp) + 1);
                            std::string tok;
                            if (c2 != std::string::npos && parse_json_str(obj, c2, tok) && !tok.empty()) {
                                added_tokens.push_back({tok, id});
                                vocab[tok] = id;
                                if ((size_t)id >= id_to_tok.size()) id_to_tok.resize(id + 1);
                                id_to_tok[id] = tok;
                            }
                        }
                        p = oend;
                    }
                    ++p;
                }
            }
        }
        std::sort(added_tokens.begin(), added_tokens.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        // 2. Parse model.vocab object
        size_t mp = js.find("\"model\"");
        size_t vp = (mp != std::string::npos) ? js.find("\"vocab\"", mp) : js.find("\"vocab\"");
        if (vp == std::string::npos) return false;
        size_t p = js.find('{', vp);
        if (p == std::string::npos) return false;
        ++p;
        std::string key;
        while (p < js.size()) {
            skip_ws(js, p);
            if (p >= js.size() || js[p] == '}') { ++p; break; }
            if (js[p] == ',') { ++p; continue; }
            if (!parse_json_str(js, p, key)) break;
            skip_ws(js, p);
            if (p < js.size() && js[p] == ':') ++p;
            skip_ws(js, p);
            char* ep = nullptr;
            int id = (int)std::strtol(js.c_str() + p, &ep, 10);
            p = (size_t)(ep - js.c_str());
            vocab[key] = id;
            if ((size_t)id >= id_to_tok.size()) id_to_tok.resize(id + 1);
            id_to_tok[id] = key;
        }

        // 3. Parse model.merges array (supports both "a b" strings and ["a", "b"] pairs!)
        size_t mg = js.find("\"merges\"", p);
        if (mg != std::string::npos) {
            size_t q = js.find('[', mg);
            if (q != std::string::npos) {
                ++q;
                int rank = 0;
                std::string a, b, ab;
                while (q < js.size()) {
                    skip_ws(js, q);
                    if (q >= js.size() || js[q] == ']') break;
                    if (js[q] == ',') { ++q; continue; }
                    if (js[q] == '"') {
                        if (!parse_json_str(js, q, ab)) break;
                        size_t sp = ab.find(' ');
                        if (sp != std::string::npos) {
                            std::string k = ab.substr(0, sp);
                            k.push_back('\x01');
                            k += ab.substr(sp + 1);
                            merges[k] = rank++;
                        }
                    } else if (js[q] == '[') {
                        ++q; skip_ws(js, q);
                        if (!parse_json_str(js, q, a)) break;
                        skip_ws(js, q); if (q < js.size() && js[q] == ',') ++q;
                        skip_ws(js, q);
                        if (!parse_json_str(js, q, b)) break;
                        skip_ws(js, q); if (q < js.size() && js[q] == ']') ++q;
                        std::string k = a; k.push_back('\x01'); k += b;
                        merges[k] = rank++;
                    } else {
                        ++q;
                    }
                }
            }
        }
        printf("[OROCHI BPE] Loaded native C++ tokenizer: %zu vocab, %zu merges, %zu special tokens (0%% Python!)\n",
               vocab.size(), merges.size(), added_tokens.size());
        return !vocab.empty();
    }

    int token_to_id(const std::string& t) const {
        auto it = vocab.find(t);
        return (it != vocab.end()) ? it->second : -1;
    }

    void bpe_encode_chunk(const std::string& raw, std::vector<int>& out) const {
        if (raw.empty()) return;
        // Guard against O(N^2) blowup on pathological long runs (e.g., thousands of spaces/symbols)
        if (raw.size() > 128) {
            for (size_t off = 0; off < raw.size(); off += 128) {
                bpe_encode_chunk(raw.substr(off, std::min<size_t>(128, raw.size() - off)), out);
            }
            return;
        }
        std::vector<std::string> syms;
        syms.reserve(raw.size());
        for (unsigned char b : raw) syms.push_back(byte_to_u8[b]);

        while (syms.size() >= 2) {
            int best_rank = std::numeric_limits<int>::max();
            int best_idx = -1;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string k = syms[i]; k.push_back('\x01'); k += syms[i + 1];
                auto it = merges.find(k);
                if (it != merges.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = (int)i;
                }
            }
            if (best_idx < 0) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }
        for (const auto& s : syms) {
            auto it = vocab.find(s);
            if (it != vocab.end()) out.push_back(it->second);
        }
    }

    // GPT-4 / Qwen cl100k-compatible & Mistral/Tekken pre-tokenizer splitters
    static bool is_letter(unsigned char c) { return std::isalpha(c) != 0 || c >= 0x80; }
    static bool is_upper(unsigned char c)  { return std::isupper(c) != 0; }
    static bool is_lower(unsigned char c)  { return std::islower(c) != 0 || c >= 0x80; }
    static bool is_ws(unsigned char c)     { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

    void encode_plain_tekken(const std::string& text, std::vector<int>& out) const {
        size_t i = 0, n = text.size();
        while (i < n) {
            size_t start = i;
            unsigned char c = (unsigned char)text[i];

            // Branches 1 & 2: [^\r\n\p{L}\p{N}]?[\p{Lu}]*[\p{Ll}]+ | [^\r\n\p{L}\p{N}]?[\p{Lu}]+[\p{Ll}]*
            if (is_letter(c)) {
                while (i < n && is_upper((unsigned char)text[i])) ++i;
                while (i < n && is_lower((unsigned char)text[i])) ++i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }
            if (c != '\r' && c != '\n' && !std::isdigit(c) && i + 1 < n && is_letter((unsigned char)text[i + 1])) {
                ++i;
                while (i < n && is_upper((unsigned char)text[i])) ++i;
                while (i < n && is_lower((unsigned char)text[i])) ++i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }

            // Branch 3: \p{N} (single digit)
            if (std::isdigit(c)) {
                ++i;
                bpe_encode_chunk(text.substr(start, 1), out);
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (!is_ws(c) || (c == ' ' && i + 1 < n && !is_ws((unsigned char)text[i + 1]) && !is_letter((unsigned char)text[i + 1]) && !std::isdigit((unsigned char)text[i + 1]))) {
                if (c == ' ') ++i;
                while (i < n && !is_ws((unsigned char)text[i]) && !is_letter((unsigned char)text[i]) && !std::isdigit((unsigned char)text[i])) ++i;
                while (i < n && (text[i] == '\r' || text[i] == '\n' || text[i] == '/')) ++i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }

            // Branch 5: \s*[\r\n]+
            {
                size_t j = i;
                while (j < n && (text[j] == ' ' || text[j] == '\t')) ++j;
                if (j < n && (text[j] == '\r' || text[j] == '\n')) {
                    while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                    i = j;
                    bpe_encode_chunk(text.substr(start, i - start), out);
                    continue;
                }
            }

            // Branches 6 & 7: \s+(?!\S) | \s+
            while (i < n && is_ws((unsigned char)text[i])) ++i;
            if (i - start > 1 && i < n && !is_ws((unsigned char)text[i])) --i;
            bpe_encode_chunk(text.substr(start, i - start), out);
        }
    }

    void bpe_encode_metaspace_chunk(const std::string& raw, std::vector<int>& out) const {
        if (raw.empty()) return;
        std::vector<std::string> syms;
        size_t i = 0;
        while (i < raw.size()) {
            unsigned char c = (unsigned char)raw[i];
            if (c == ' ') {
                syms.push_back("\xE2\x96\x81");
                ++i;
                continue;
            }
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > raw.size()) len = 1;
            std::string ch = raw.substr(i, len);
            if (vocab.find(ch) != vocab.end()) {
                syms.push_back(std::move(ch));
            } else {
                for (size_t k = 0; k < len; ++k) {
                    char hb[8];
                    std::snprintf(hb, sizeof(hb), "<0x%02X>", (unsigned char)raw[i + k]);
                    syms.push_back(hb);
                }
            }
            i += len;
        }
        while (syms.size() >= 2) {
            int best_rank = std::numeric_limits<int>::max();
            int best_idx = -1;
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                std::string key = syms[k]; key.push_back('\x01'); key += syms[k + 1];
                auto it = merges.find(key);
                if (it != merges.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = (int)k;
                }
            }
            if (best_idx < 0) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }
        for (const auto& s : syms) {
            auto it = vocab.find(s);
            if (it != vocab.end()) out.push_back(it->second);
        }
    }

    void encode_plain_metaspace(const std::string& text, std::vector<int>& out) const {
        // Split gently on newlines & space-boundaries (keeping single space attached to next word, or runs of spaces together)
        size_t i = 0, n = text.size();
        while (i < n) {
            size_t start = i;
            if (text[i] == '\n' || text[i] == '\r') {
                while (i < n && (text[i] == '\n' || text[i] == '\r')) ++i;
                bpe_encode_metaspace_chunk(text.substr(start, i - start), out);
                continue;
            }
            if (text[i] == ' ') {
                while (i < n && text[i] == ' ') ++i;
                if (i - start == 1 && i < n && text[i] != '\n' && text[i] != '\r') {
                    while (i < n && text[i] != ' ' && text[i] != '\n' && text[i] != '\r') ++i;
                } else if (i - start > 1 && i < n && text[i] != '\n' && text[i] != '\r') {
                    --i;
                }
                bpe_encode_metaspace_chunk(text.substr(start, i - start), out);
                continue;
            }
            while (i < n && text[i] != ' ' && text[i] != '\n' && text[i] != '\r') ++i;
            bpe_encode_metaspace_chunk(text.substr(start, i - start), out);
        }
    }

    void encode_plain(const std::string& text, std::vector<int>& out) const {
        if (use_metaspace) { encode_plain_metaspace(text, out); return; }
        if (use_tekken_pretok) { encode_plain_tekken(text, out); return; }
        size_t i = 0, n = text.size();
        while (i < n) {
            size_t start = i;
            unsigned char c = (unsigned char)text[i];

            // 1. English contractions ('s, 't, 're, 've, 'm, 'll, 'd)
            if (c == '\'' && i + 1 < n) {
                char c1 = (char)std::tolower((unsigned char)text[i + 1]);
                char c2 = (i + 2 < n) ? (char)std::tolower((unsigned char)text[i + 2]) : 0;
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    i += 2; bpe_encode_chunk(text.substr(start, i - start), out); continue;
                }
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    i += 3; bpe_encode_chunk(text.substr(start, i - start), out); continue;
                }
            }

            // 2. Single digit (Qwen splits digits individually)
            if (std::isdigit(c)) {
                ++i;
                bpe_encode_chunk(text.substr(start, 1), out);
                continue;
            }

            // 3. Newline runs (with any immediately preceding spaces already consumed in branch 5)
            if (c == '\n' || c == '\r') {
                while (i < n && (text[i] == '\n' || text[i] == '\r')) ++i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }

            // 4. Optional single leading non-letter/non-digit/non-newline (space or symbol) + letter run
            if (is_letter(c)) {
                while (i < n && is_letter((unsigned char)text[i])) ++i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }
            if (!is_ws(c) && i + 1 < n && is_letter((unsigned char)text[i + 1])) {
                // Keep symbol+word together only if it isn't part of a multi-symbol operator
                ++i;
                while (i < n && is_letter((unsigned char)text[i])) ++i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }

            // 5. Space(s): attach single space to following word OR punctuation run, keep indent runs grouped!
            if (c == ' ' || c == '\t') {
                if (c == ' ' && i + 1 < n && is_letter((unsigned char)text[i + 1])) {
                    i += 2;
                    while (i < n && is_letter((unsigned char)text[i])) ++i;
                    bpe_encode_chunk(text.substr(start, i - start), out);
                    continue;
                }
                if (c == ' ' && i + 1 < n && !is_ws((unsigned char)text[i + 1]) && !std::isdigit((unsigned char)text[i + 1])) {
                    i += 2;
                    while (i < n && !is_ws((unsigned char)text[i]) && !is_letter((unsigned char)text[i]) && !std::isdigit((unsigned char)text[i])) ++i;
                    while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
                    bpe_encode_chunk(text.substr(start, i - start), out);
                    continue;
                }
                while (i < n && (text[i] == ' ' || text[i] == '\t')) ++i;
                // Keep last space attached to next word/punct if multiple spaces
                if (i - start > 1 && i < n && text[i] != '\n' && text[i] != '\r') --i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }

            // 6. Punctuation / symbol run + trailing newlines (groups ===, ->, ```, (), etc. cleanly!)
            while (i < n && !is_ws((unsigned char)text[i]) && !is_letter((unsigned char)text[i]) && !std::isdigit((unsigned char)text[i])) ++i;
            while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
            bpe_encode_chunk(text.substr(start, i - start), out);
        }
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out;
        size_t pos = 0, n = text.size();
        std::string plain;
        while (pos < n) {
            int matched_id = -1;
            size_t matched_len = 0;
            for (const auto& at : added_tokens) {
                if (at.first.size() <= n - pos && text.compare(pos, at.first.size(), at.first) == 0) {
                    matched_id = at.second;
                    matched_len = at.first.size();
                    break;
                }
            }
            if (matched_id >= 0) {
                if (!plain.empty()) { encode_plain(plain, out); plain.clear(); }
                out.push_back(matched_id);
                pos += matched_len;
            } else {
                plain.push_back(text[pos++]);
            }
        }
        if (!plain.empty()) encode_plain(plain, out);
        return out;
    }

    std::string decode_token(int id) const {
        if (id < 0 || (size_t)id >= id_to_tok.size()) return "";
        const std::string& tok = id_to_tok[id];
        for (const auto& at : added_tokens) if (at.second == id) return tok;
        if (use_metaspace) {
            if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
                char b = (char)std::strtoul(tok.c_str() + 3, nullptr, 16);
                return std::string(1, b);
            }
            std::string out;
            out.reserve(tok.size());
            for (size_t i = 0; i < tok.size();) {
                if (i + 3 <= tok.size() && (unsigned char)tok[i] == 0xE2 &&
                    (unsigned char)tok[i + 1] == 0x96 && (unsigned char)tok[i + 2] == 0x81) {
                    out.push_back(' ');
                    i += 3;
                } else {
                    out.push_back(tok[i++]);
                }
            }
            return out;
        }
        std::string bytes;
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = (unsigned char)tok[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > tok.size()) len = 1;
            std::string ch = tok.substr(i, len);
            auto it = u8_to_byte.find(ch);
            if (it != u8_to_byte.end()) bytes.push_back((char)it->second);
            else bytes += ch;
            i += len;
        }
        return bytes;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string s;
        for (int id : ids) s += decode_token(id);
        return s;
    }
};

} // namespace orochi
