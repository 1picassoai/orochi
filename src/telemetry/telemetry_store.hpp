#pragma once
// telemetry_store.hpp — Air-Gapped Observability Store & Evidence Indexer (ORO-11)
// Pure C++17, zero third-party dependencies, cross-platform (macOS / Linux / Windows).
// Provides:
//   - Self-contained FIPS 180-4 SHA-256 (sha256_hex)
//   - Deterministic regex-free PII Masker (mask_pii)
//   - Strict RFC 8259 JSON DOM Parser for multi-MB OTLP payloads
//   - Native OTLP/HTTP JSON Ingestors (/v1/logs, /v1/traces, /v1/metrics)
//   - Prometheus Exposition Text Parser
//   - Massive Raw Log / NDJSON / Multi-line Stack Trace Ingestor + Streaming Disk Indexer (>32 MB)
//   - Drain-Style Streaming Template Miner & Error Clustering
//   - Query-Ranked Evidence Pack Builder with exact [source:line] & [trace:id] anchors
//   - Deterministic Citation Verifier & JSON API Serialization

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace orochi::telemetry {

// ============================================================================
// 1. Self-Contained Pure C++17 SHA-256 (FIPS 180-4)
// ============================================================================

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        bit_count_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        if (!p || len == 0) return;
        bit_count_ += static_cast<uint64_t>(len) * 8ULL;

        if (buf_len_ > 0) {
            const size_t take = std::min(len, static_cast<size_t>(64 - buf_len_));
            std::memcpy(buf_.data() + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                transform(buf_.data());
                buf_len_ = 0;
            }
        }
        while (len >= 64) {
            transform(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf_.data(), p, len);
            buf_len_ = len;
        }
    }

    void update(const std::string& s) {
        update(s.data(), s.size());
    }

    std::array<uint8_t, 32> final_bytes() {
        std::array<uint8_t, 64> pad{};
        const size_t rem = buf_len_;
        if (rem > 0) std::memcpy(pad.data(), buf_.data(), rem);
        pad[rem] = 0x80u;

        if (rem >= 56) {
            transform(pad.data());
            pad.fill(0);
        }
        for (int i = 0; i < 8; ++i) {
            pad[63 - i] = static_cast<uint8_t>((bit_count_ >> (i * 8)) & 0xFFu);
        }
        transform(pad.data());

        std::array<uint8_t, 32> digest{};
        for (size_t i = 0; i < 8; ++i) {
            digest[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
            digest[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
            digest[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
            digest[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return digest;
    }

    std::string final_hex() {
        static constexpr char kHex[] = "0123456789abcdef";
        auto d = final_bytes();
        std::string out;
        out.resize(64);
        for (size_t i = 0; i < 32; ++i) {
            out[i * 2 + 0] = kHex[(d[i] >> 4) & 0x0Fu];
            out[i * 2 + 1] = kHex[d[i] & 0x0Fu];
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];

        for (size_t i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    uint64_t bit_count_ = 0;
    size_t buf_len_ = 0;
};

inline std::string sha256_hex(const void* data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.final_hex();
}

inline std::string sha256_hex(const std::string& s) {
    return sha256_hex(s.data(), s.size());
}

// ============================================================================
// 2. Formatting & JSON String Helpers
// ============================================================================

inline std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string fmt_double_json(double v, int prec = 3) {
    if (!std::isfinite(v)) return "0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return std::string(buf);
}

inline std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

inline std::string trim_ascii(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// ============================================================================
// 3. Deterministic Regex-Free PII Masker
// ============================================================================

namespace pii_detail {

inline bool is_token_char(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '_' || c == '-' || c == '.' || c == '+' || c == '/' || c == '=';
}

inline bool is_b64url_char(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '_' || c == '-';
}

inline bool is_email_local_char(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '.' || c == '_' || c == '%' || c == '+' || c == '-';
}

inline bool is_domain_char(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '-' || c == '.';
}

inline bool is_hex_char(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline bool iequals_at(const std::string& s, size_t pos, const char* lit, size_t len) {
    if (pos + len > s.size()) return false;
    for (size_t i = 0; i < len; ++i) {
        if (std::tolower(static_cast<unsigned char>(s[pos + i])) !=
            std::tolower(static_cast<unsigned char>(lit[i]))) {
            return false;
        }
    }
    return true;
}

inline bool luhn_valid_16(const char digits[16]) {
    int sum = 0;
    for (int i = 0; i < 16; ++i) {
        int d = digits[15 - i] - '0';
        if (d < 0 || d > 9) return false;
        if ((i & 1) == 1) {
            d *= 2;
            if (d > 9) d -= 9;
        }
        sum += d;
    }
    return (sum % 10) == 0;
}

// Match an IPv4 address starting at pos; returns end offset or 0 on no match.
inline size_t match_ipv4(const std::string& s, size_t pos) {
    const size_t n = s.size();
    if (pos > 0 && (std::isdigit(static_cast<unsigned char>(s[pos - 1])) || s[pos - 1] == '.')) {
        return 0;
    }
    size_t i = pos;
    for (int oct = 0; oct < 4; ++oct) {
        if (oct > 0) {
            if (i >= n || s[i] != '.') return 0;
            ++i;
        }
        size_t d0 = i;
        int val = 0;
        while (i < n && std::isdigit(static_cast<unsigned char>(s[i])) && (i - d0) < 3) {
            val = val * 10 + (s[i] - '0');
            ++i;
        }
        if (i == d0 || val > 255) return 0;
        if (i < n && std::isdigit(static_cast<unsigned char>(s[i]))) return 0;
    }
    if (i < n && (s[i] == '.' || std::isdigit(static_cast<unsigned char>(s[i])))) return 0;
    return i;
}

} // namespace pii_detail

// Fast single-pass regex-free PII masker.
// Masks: Bearer/Basic auth tokens, JWTs (eyJ...), API keys (sk-..., ghp_..., AKIA..., xoxb-..., AIza...),
// email addresses, 16-digit credit card / PAN sequences, and optionally IPv4 addresses.
// Preserves: 32-hex trace IDs, 16-hex span IDs, stack traces, error codes, timestamps, [source:line] citations.
inline std::string mask_pii(const std::string& input, bool mask_ipv4 = false) {
    if (input.empty()) return input;
    const size_t n = input.size();
    std::string out;
    out.reserve(n + 32);

    size_t i = 0;
    while (i < n) {
        // 1. Bearer / Basic tokens
        if ((i == 0 || !std::isalnum(static_cast<unsigned char>(input[i - 1]))) &&
            (pii_detail::iequals_at(input, i, "bearer ", 7) ||
             pii_detail::iequals_at(input, i, "basic ", 6))) {
            const bool is_bearer = (input[i] == 'B' || input[i] == 'b') && (input[i + 1] == 'e' || input[i + 1] == 'E');
            const size_t kw_len = is_bearer ? 7 : 6;
            size_t t0 = i + kw_len;
            while (t0 < n && input[t0] == ' ') ++t0;
            size_t t1 = t0;
            while (t1 < n && pii_detail::is_token_char(input[t1])) ++t1;
            if (t1 - t0 >= 12) {
                out.append(input, i, t0 - i);
                out += "[REDACTED_TOKEN]";
                i = t1;
                continue;
            }
        }

        // 2. JWT: eyJ<b64>.eyJ<b64>.<b64>
        if (i + 30 < n && input[i] == 'e' && input[i + 1] == 'y' && input[i + 2] == 'J' &&
            (i == 0 || !pii_detail::is_b64url_char(input[i - 1]))) {
            size_t p = i + 3;
            while (p < n && pii_detail::is_b64url_char(input[p])) ++p;
            if (p - i >= 10 && p + 4 < n && input[p] == '.' &&
                input[p + 1] == 'e' && input[p + 2] == 'y' && input[p + 3] == 'J') {
                size_t p2 = p + 4;
                while (p2 < n && pii_detail::is_b64url_char(input[p2])) ++p2;
                if (p2 - (p + 1) >= 10 && p2 + 1 < n && input[p2] == '.') {
                    size_t p3 = p2 + 1;
                    while (p3 < n && pii_detail::is_b64url_char(input[p3])) ++p3;
                    if (p3 - (p2 + 1) >= 8) {
                        out += "[REDACTED_JWT]";
                        i = p3;
                        continue;
                    }
                }
            }
        }

        // 3. API keys & cloud secrets at token boundary
        if (i == 0 || !std::isalnum(static_cast<unsigned char>(input[i - 1]))) {
            auto match_key_prefix = [&](const char* pref, size_t plen, size_t min_tail) -> size_t {
                if (i + plen + min_tail > n) return 0;
                if (std::memcmp(input.data() + i, pref, plen) != 0) return 0;
                size_t p = i + plen;
                while (p < n && pii_detail::is_b64url_char(input[p])) ++p;
                return (p - (i + plen) >= min_tail) ? p : 0;
            };

            size_t end_k = 0;
            if (input[i] == 's') {
                end_k = match_key_prefix("sk-ant-", 7, 16);
                if (!end_k) end_k = match_key_prefix("sk-proj-", 8, 16);
                if (!end_k) end_k = match_key_prefix("sk-", 3, 16);
                if (!end_k) end_k = match_key_prefix("sk_live_", 8, 12);
                if (!end_k) end_k = match_key_prefix("sk_test_", 8, 12);
            } else if (input[i] == 'g') {
                end_k = match_key_prefix("ghp_", 4, 16);
                if (!end_k) end_k = match_key_prefix("gho_", 4, 16);
                if (!end_k) end_k = match_key_prefix("ghu_", 4, 16);
                if (!end_k) end_k = match_key_prefix("ghs_", 4, 16);
                if (!end_k) end_k = match_key_prefix("ghr_", 4, 16);
                if (!end_k) end_k = match_key_prefix("github_pat_", 11, 16);
            } else if (input[i] == 'x') {
                end_k = match_key_prefix("xoxb-", 5, 12);
                if (!end_k) end_k = match_key_prefix("xoxp-", 5, 12);
                if (!end_k) end_k = match_key_prefix("xoxa-", 5, 12);
                if (!end_k) end_k = match_key_prefix("xoxr-", 5, 12);
            } else if (input[i] == 'p' || input[i] == 'r') {
                end_k = match_key_prefix("pk_live_", 8, 12);
                if (!end_k) end_k = match_key_prefix("pk_test_", 8, 12);
                if (!end_k) end_k = match_key_prefix("rk_live_", 8, 12);
            } else if (input[i] == 'A') {
                if (i + 20 <= n &&
                    (std::memcmp(input.data() + i, "AKIA", 4) == 0 ||
                     std::memcmp(input.data() + i, "ASIA", 4) == 0)) {
                    bool ok = true;
                    for (size_t k = 4; k < 20; ++k) {
                        char ch = input[i + k];
                        if (!((ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9'))) { ok = false; break; }
                    }
                    if (ok && (i + 20 == n || !std::isalnum(static_cast<unsigned char>(input[i + 20])))) {
                        out += "[REDACTED_API_KEY]";
                        i += 20;
                        continue;
                    }
                }
                end_k = match_key_prefix("AIza", 4, 20);
            }
            if (end_k > 0) {
                out += "[REDACTED_API_KEY]";
                i = end_k;
                continue;
            }
        }

        // 4. Email address: backtrack local-part only when '@' is encountered
        if (input[i] == '@' && !out.empty()) {
            size_t d = i + 1;
            size_t last_dot = std::string::npos;
            while (d < n && pii_detail::is_domain_char(input[d])) {
                if (input[d] == '.') last_dot = d;
                ++d;
            }
            // Strip trailing dot if sentence punctuation
            while (d > i + 1 && input[d - 1] == '.') {
                --d;
                if (last_dot >= d) {
                    last_dot = input.rfind('.', d - 1);
                    if (last_dot != std::string::npos && last_dot <= i) last_dot = std::string::npos;
                }
            }
            if (last_dot != std::string::npos && last_dot > i + 1 && d > last_dot + 2 && (d - last_dot - 1) <= 12) {
                bool tld_alpha = true;
                for (size_t k = last_dot + 1; k < d; ++k) {
                    if (!std::isalpha(static_cast<unsigned char>(input[k]))) { tld_alpha = false; break; }
                }
                if (tld_alpha) {
                    // Find start of local-part in `out`
                    size_t lp = out.size();
                    while (lp > 0 && pii_detail::is_email_local_char(out[lp - 1])) --lp;
                    if (lp < out.size()) {
                        out.erase(lp);
                        out += "[REDACTED_EMAIL]";
                        i = d;
                        continue;
                    }
                }
            }
        }

        // 5. 16-digit PAN / Credit Card pattern (never matches 16-hex span IDs or unix nanos)
        if (input[i] >= '3' && input[i] <= '6' &&
            (i == 0 || !pii_detail::is_hex_char(input[i - 1]))) {
            // Pattern A: 4-4-4-4 separated by '-' or ' '
            if (i + 19 <= n &&
                (input[i + 4] == '-' || input[i + 4] == ' ') &&
                input[i + 9] == input[i + 4] &&
                input[i + 14] == input[i + 4]) {
                char dig[16];
                bool ok = true;
                int idx = 0;
                for (int g = 0; g < 4 && ok; ++g) {
                    for (int k = 0; k < 4; ++k) {
                        char ch = input[i + static_cast<size_t>(g * 5 + k)];
                        if (ch < '0' || ch > '9') { ok = false; break; }
                        dig[idx++] = ch;
                    }
                }
                if (ok && (i + 19 == n || !pii_detail::is_hex_char(input[i + 19]))) {
                    out += "[REDACTED_PAN]";
                    i += 19;
                    continue;
                }
            }
            // Pattern B: contiguous 16 decimal digits bounded by non-hex and Luhn-valid
            if (i + 16 <= n) {
                char dig[16];
                bool ok = true;
                for (size_t k = 0; k < 16; ++k) {
                    char ch = input[i + k];
                    if (ch < '0' || ch > '9') { ok = false; break; }
                    dig[k] = ch;
                }
                if (ok && (i + 16 == n || !pii_detail::is_hex_char(input[i + 16])) &&
                    pii_detail::luhn_valid_16(dig)) {
                    out += "[REDACTED_PAN]";
                    i += 16;
                    continue;
                }
            }
        }

        // 6. Optional IPv4 masking
        if (mask_ipv4 && std::isdigit(static_cast<unsigned char>(input[i]))) {
            size_t ip_end = pii_detail::match_ipv4(input, i);
            if (ip_end > i) {
                out += "[REDACTED_IP]";
                i = ip_end;
                continue;
            }
        }

        out.push_back(input[i++]);
    }
    return out;
}

// ============================================================================
// 4. Minimal Strict RFC 8259 JSON DOM Parser (Zero External Deps)
// ============================================================================

struct JsonValue {
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    int64_t int_val = 0;
    bool is_int = false;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::vector<std::pair<std::string, JsonValue>> obj_val;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const JsonValue* find(const char* key) const {
        if (type != Type::Object || !key) return nullptr;
        const size_t klen = std::strlen(key);
        for (const auto& kv : obj_val) {
            if (kv.first.size() == klen && std::memcmp(kv.first.data(), key, klen) == 0) {
                return &kv.second;
            }
        }
        return nullptr;
    }

    std::string as_string(const std::string& def = "") const {
        if (type == Type::String) return str_val;
        if (type == Type::Bool) return bool_val ? "true" : "false";
        if (type == Type::Number) {
            if (is_int) return std::to_string(int_val);
            std::ostringstream oss;
            oss << num_val;
            return oss.str();
        }
        return def;
    }

    double as_double(double def = 0.0) const {
        if (type == Type::Number) return num_val;
        if (type == Type::String && !str_val.empty()) {
            char* end = nullptr;
            double v = std::strtod(str_val.c_str(), &end);
            if (end && end != str_val.c_str() && std::isfinite(v)) return v;
        }
        return def;
    }

    int64_t as_int64(int64_t def = 0) const {
        if (type == Type::Number) return is_int ? int_val : static_cast<int64_t>(num_val);
        if (type == Type::String && !str_val.empty()) {
            char* end = nullptr;
            long long v = std::strtoll(str_val.c_str(), &end, 10);
            if (end && end != str_val.c_str()) return static_cast<int64_t>(v);
        }
        return def;
    }

    uint64_t as_uint64(uint64_t def = 0) const {
        if (type == Type::Number) {
            if (is_int && int_val >= 0) return static_cast<uint64_t>(int_val);
            if (num_val >= 0.0) return static_cast<uint64_t>(num_val);
            return def;
        }
        if (type == Type::String && !str_val.empty()) {
            char* end = nullptr;
            unsigned long long v = std::strtoull(str_val.c_str(), &end, 10);
            if (end && end != str_val.c_str()) return static_cast<uint64_t>(v);
        }
        return def;
    }

    bool as_bool(bool def = false) const {
        if (type == Type::Bool) return bool_val;
        if (type == Type::String) return (str_val == "true" || str_val == "1");
        if (type == Type::Number) return (num_val != 0.0);
        return def;
    }
};

class JsonParser {
public:
    static bool parse(const std::string& input, JsonValue& out, std::string* err = nullptr) {
        JsonParser p(input.data(), input.size(), err);
        p.skip_ws();
        if (!p.parse_value(out, 0)) return false;
        p.skip_ws();
        if (p.pos_ != p.len_) {
            p.set_err("trailing characters after JSON root");
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 256;

    JsonParser(const char* data, size_t len, std::string* err)
        : data_(data), len_(len), pos_(0), err_(err) {}

    void set_err(const char* msg) {
        if (err_) {
            *err_ = std::string(msg) + " at byte " + std::to_string(pos_);
        }
    }

    void skip_ws() {
        while (pos_ < len_) {
            const char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    static bool parse_hex4(const char* p, uint32_t& out) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= len_ || data_[pos_] != '"') {
            set_err("expected '\"'");
            return false;
        }
        ++pos_;
        out.clear();
        size_t chunk_start = pos_;
        while (pos_ < len_) {
            const unsigned char c = static_cast<unsigned char>(data_[pos_]);
            if (c == '"') {
                if (pos_ > chunk_start) out.append(data_ + chunk_start, pos_ - chunk_start);
                ++pos_;
                return true;
            }
            if (c == '\\') {
                if (pos_ > chunk_start) out.append(data_ + chunk_start, pos_ - chunk_start);
                ++pos_;
                if (pos_ >= len_) {
                    set_err("unterminated escape");
                    return false;
                }
                const char e = data_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > len_) {
                            set_err("incomplete unicode escape");
                            return false;
                        }
                        uint32_t cp = 0;
                        if (!parse_hex4(data_ + pos_, cp)) {
                            set_err("invalid hex in unicode escape");
                            return false;
                        }
                        pos_ += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu &&
                            pos_ + 6 <= len_ && data_[pos_] == '\\' && data_[pos_ + 1] == 'u') {
                            uint32_t lo = 0;
                            if (parse_hex4(data_ + pos_ + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                pos_ += 6;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        set_err("invalid escape sequence");
                        return false;
                }
                chunk_start = pos_;
            } else if (c < 0x20u) {
                set_err("unescaped control character in string");
                return false;
            } else {
                ++pos_;
            }
        }
        set_err("unterminated string");
        return false;
    }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        if (pos_ < len_ && data_[pos_] == '-') ++pos_;
        if (pos_ >= len_) { set_err("invalid number"); return false; }

        if (data_[pos_] == '0') {
            ++pos_;
        } else if (data_[pos_] >= '1' && data_[pos_] <= '9') {
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        } else {
            set_err("invalid number digit");
            return false;
        }

        bool is_float = false;
        if (pos_ < len_ && data_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= len_ || data_[pos_] < '0' || data_[pos_] > '9') {
                set_err("invalid fraction");
                return false;
            }
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
        if (pos_ < len_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < len_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
            if (pos_ >= len_ || data_[pos_] < '0' || data_[pos_] > '9') {
                set_err("invalid exponent");
                return false;
            }
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }

        std::string tmp(data_ + start, pos_ - start);
        out.type = JsonValue::Type::Number;
        if (!is_float) {
            char* end = nullptr;
            long long iv = std::strtoll(tmp.c_str(), &end, 10);
            if (end && *end == '\0') {
                out.is_int = true;
                out.int_val = static_cast<int64_t>(iv);
                out.num_val = static_cast<double>(iv);
                return true;
            }
        }
        char* end = nullptr;
        double dv = std::strtod(tmp.c_str(), &end);
        if (!end || *end != '\0' || !std::isfinite(dv)) {
            set_err("number out of range");
            return false;
        }
        out.is_int = false;
        out.num_val = dv;
        out.int_val = static_cast<int64_t>(dv);
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > kMaxDepth) {
            set_err("maximum JSON nesting depth exceeded");
            return false;
        }
        skip_ws();
        if (pos_ >= len_) {
            set_err("unexpected end of JSON");
            return false;
        }
        const char c = data_[pos_];
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val);
        }
        if (c == '{') {
            ++pos_;
            out.type = JsonValue::Type::Object;
            skip_ws();
            if (pos_ < len_ && data_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (pos_ < len_) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos_ >= len_ || data_[pos_] != ':') {
                    set_err("expected ':'");
                    return false;
                }
                ++pos_;
                JsonValue val;
                if (!parse_value(val, depth + 1)) return false;
                out.obj_val.emplace_back(std::move(key), std::move(val));
                skip_ws();
                if (pos_ < len_ && data_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < len_ && data_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                set_err("expected ',' or '}'");
                return false;
            }
            set_err("unterminated object");
            return false;
        }
        if (c == '[') {
            ++pos_;
            out.type = JsonValue::Type::Array;
            skip_ws();
            if (pos_ < len_ && data_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (pos_ < len_) {
                JsonValue elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.arr_val.push_back(std::move(elem));
                skip_ws();
                if (pos_ < len_ && data_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < len_ && data_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                set_err("expected ',' or ']'");
                return false;
            }
            set_err("unterminated array");
            return false;
        }
        if (c == 't' && pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Bool;
            out.bool_val = true;
            return true;
        }
        if (c == 'f' && pos_ + 5 <= len_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            out.type = JsonValue::Type::Bool;
            out.bool_val = false;
            return true;
        }
        if (c == 'n' && pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        set_err("unexpected token");
        return false;
    }

    const char* data_;
    size_t len_;
    size_t pos_;
    std::string* err_;
};

// ============================================================================
// 5. Core Telemetry Data Models
// ============================================================================

enum class Severity : uint8_t {
    Unknown = 0,
    Trace   = 1,
    Debug   = 2,
    Info    = 3,
    Warn    = 4,
    Error   = 5,
    Fatal   = 6
};

inline const char* severity_name(Severity s) {
    switch (s) {
        case Severity::Trace: return "TRACE";
        case Severity::Debug: return "DEBUG";
        case Severity::Info:  return "INFO";
        case Severity::Warn:  return "WARN";
        case Severity::Error: return "ERROR";
        case Severity::Fatal: return "FATAL";
        default:              return "INFO";
    }
}

inline Severity severity_from_otlp_number(int num) {
    if (num >= 21) return Severity::Fatal;
    if (num >= 17) return Severity::Error;
    if (num >= 13) return Severity::Warn;
    if (num >= 9)  return Severity::Info;
    if (num >= 5)  return Severity::Debug;
    if (num >= 1)  return Severity::Trace;
    return Severity::Unknown;
}

inline Severity parse_severity_str(const std::string& raw) {
    const std::string s = to_lower_ascii(trim_ascii(raw));
    if (s.empty()) return Severity::Unknown;
    if (s == "fatal" || s == "crit" || s == "critical" || s == "emerg" || s == "emergency" ||
        s == "alert" || s == "panic") return Severity::Fatal;
    if (s == "error" || s == "err" || s == "severe" || s == "fail" || s == "failed" ||
        s == "exception") return Severity::Error;
    if (s == "warn" || s == "warning" || s == "wrn") return Severity::Warn;
    if (s == "info" || s == "inf" || s == "notice") return Severity::Info;
    if (s == "debug" || s == "dbg") return Severity::Debug;
    if (s == "trace" || s == "trc" || s == "verbose") return Severity::Trace;
    return Severity::Unknown;
}

struct IngestStats {
    uint64_t lines = 0;
    uint64_t errors = 0;
    uint64_t warnings = 0;
    uint64_t traces = 0;
    uint64_t spans = 0;
    uint64_t metrics = 0;
    uint64_t alerts = 0;
    uint64_t bytes = 0;
    std::string source_label;
    std::string sha256;
    std::string error_message;
    bool ok = true;
};

struct AlertEvent {
    std::string status;      // "firing" or "resolved"
    std::string alertname;
    std::string service;
    std::string ns;          // kubernetes / env namespace
    std::string severity;    // "critical", "warning", "error", "info"
    std::string summary;
    std::string description;
    std::string starts_at;
    std::string ends_at;
    std::string fingerprint;
    std::string generator_url;
    std::string dashboard_url;
    std::string panel_url;
    std::string trace_id;
    std::string source;
    uint64_t line = 0;
    std::vector<std::pair<std::string, std::string>> labels;
    std::vector<std::pair<std::string, std::string>> annotations;
    std::vector<std::pair<std::string, double>> values;
    std::vector<std::string> extracted_keywords;
};

struct LineCitation {
    std::string source;
    uint64_t line = 0; // 1-based physical line number
    std::string preview;
    std::string stack_preview; // attached multi-line stack trace excerpt (if any)
};

struct LogCluster {
    uint32_t cluster_id = 0;
    std::string template_str;
    std::vector<std::string> template_tokens;
    Severity severity = Severity::Info;
    std::string service;
    uint64_t count = 0;
    std::string first_ts;
    std::string last_ts;
    std::vector<LineCitation> sample_citations;
    std::vector<std::string> sample_trace_ids;
};

struct SpanEvent {
    std::string name;
    uint64_t time_ns = 0;
    bool is_exception = false;
    std::string exception_type;
    std::string exception_message;
    std::string exception_stacktrace;
    std::vector<std::pair<std::string, std::string>> attributes;
};

struct SpanRecord {
    std::string trace_id;
    std::string span_id;
    std::string parent_span_id;
    std::string name;
    std::string service;
    int kind = 0;
    uint64_t start_time_ns = 0;
    uint64_t end_time_ns = 0;
    double duration_ms = 0.0;
    int status_code = 0; // 0=UNSET, 1=OK, 2=ERROR
    std::string status_message;
    std::vector<std::pair<std::string, std::string>> attributes;
    std::vector<SpanEvent> events;
};

struct CorrelatedLogRef {
    std::string source;
    uint64_t line = 0;
    Severity severity = Severity::Info;
    std::string service;
    std::string timestamp;
    std::string message;
};

struct TraceRecord {
    std::string trace_id;
    std::string root_service;
    std::string root_span_name;
    uint64_t min_start_ns = std::numeric_limits<uint64_t>::max();
    uint64_t max_end_ns = 0;
    double total_duration_ms = 0.0;
    bool has_error = false;
    uint32_t error_span_count = 0;
    std::vector<SpanRecord> spans;
    std::vector<CorrelatedLogRef> correlated_logs;
};

struct MetricSeries {
    std::string key; // name + sorted labels
    std::string name;
    std::string type; // gauge, sum, histogram, counter, summary
    std::string unit;
    std::string service;
    std::string labels_str;
    std::string source;
    uint64_t last_line = 0;
    uint64_t count = 0;
    double min_val = std::numeric_limits<double>::infinity();
    double max_val = -std::numeric_limits<double>::infinity();
    double last_val = 0.0;
    double sum_val = 0.0;
    double mean = 0.0;
    double m2 = 0.0;
    bool anomalous = false;
    std::string anomaly_reason;

    void observe(double v) {
        ++count;
        if (v < min_val) min_val = v;
        if (v > max_val) max_val = v;
        const double prev_mean = mean;
        const double prev_var = (count > 2) ? (m2 / static_cast<double>(count - 2)) : 0.0;
        const double prev_sd = std::sqrt(std::max(0.0, prev_var));
        last_val = v;
        sum_val += v;
        const double delta = v - mean;
        mean += delta / static_cast<double>(count);
        const double delta2 = v - mean;
        m2 += delta * delta2;

        // Statistical spike check (Welford z-score or 3x jump over baseline)
        if (count >= 4 && prev_sd > 1e-9 && std::fabs(v - prev_mean) > 3.0 * prev_sd) {
            anomalous = true;
            std::ostringstream oss;
            oss << "spike (" << fmt_double_json(v, 2) << " vs mean " << fmt_double_json(prev_mean, 2) << ")";
            anomaly_reason = oss.str();
        } else if (count >= 3 && prev_mean > 1e-6 && v >= prev_mean * 3.0) {
            anomalous = true;
            std::ostringstream oss;
            oss << "3x jump (" << fmt_double_json(v, 2) << " vs mean " << fmt_double_json(prev_mean, 2) << ")";
            anomaly_reason = oss.str();
        } else if (!anomalous) {
            // Semantic threshold hints for single-point snapshots
            const std::string lname = to_lower_ascii(name);
            if ((lname.find("error_rate") != std::string::npos || lname.find("err_rate") != std::string::npos) && v > 0.05) {
                anomalous = true;
                anomaly_reason = "elevated error rate (" + fmt_double_json(v, 3) + ")";
            } else if ((lname.find("error") != std::string::npos || lname.find("fail") != std::string::npos ||
                        lname.find("5xx") != std::string::npos || lname.find("timeout") != std::string::npos ||
                        lname.find("oom") != std::string::npos || lname.find("exhaust") != std::string::npos) &&
                       v >= 1.0 && (lname.find("total") != std::string::npos || lname.find("count") != std::string::npos ||
                                    lname.find("rate") != std::string::npos || lname.find("errors") != std::string::npos)) {
                anomalous = true;
                anomaly_reason = "non-zero error counter (" + fmt_double_json(v, 2) + ")";
            } else if ((lname.find("cpu_util") != std::string::npos || lname.find("mem_util") != std::string::npos ||
                        lname.find("memory_usage_pct") != std::string::npos || lname.find("pool_utilization") != std::string::npos ||
                        lname.find("saturation") != std::string::npos) &&
                       ((v > 0.90 && v <= 1.0) || v > 90.0)) {
                anomalous = true;
                anomaly_reason = "high saturation (" + fmt_double_json(v, 2) + ")";
            } else if ((lname.find("latency") != std::string::npos || lname.find("duration") != std::string::npos) &&
                       ((unit == "ms" && v >= 1000.0) || (lname.find("_ms") != std::string::npos && v >= 1000.0) ||
                        (lname.find("p99") != std::string::npos && v >= 1000.0))) {
                anomalous = true;
                anomaly_reason = "high latency (" + fmt_double_json(v, 1) + (unit.empty() ? "" : (" " + unit)) + ")";
            }
        }
    }
};

struct EvidencePack {
    std::string text;
    std::string evidence_sha256;
    size_t included_traces = 0;
    size_t included_clusters = 0;
    size_t included_metrics = 0;
    size_t included_lines = 0;
};

struct ResolvedCitation {
    std::string raw_tag;
    std::string kind; // "line" or "trace"
    std::string source;
    uint64_t line = 0;
    bool verified = false;
    std::string snippet;
};

struct CitationAudit {
    size_t total_citations = 0;
    size_t verified_citations = 0;
    std::vector<std::string> unverified_list;
    std::vector<ResolvedCitation> resolved_snippets;

    std::string to_json() const {
        std::string out = "{\"total_citations\":" + std::to_string(total_citations) +
                          ",\"verified_citations\":" + std::to_string(verified_citations) +
                          ",\"unverified\":[";
        for (size_t i = 0; i < unverified_list.size(); ++i) {
            if (i) out.push_back(',');
            out += "\"" + json_escape_str(unverified_list[i]) + "\"";
        }
        out += "],\"resolved\":[";
        for (size_t i = 0; i < resolved_snippets.size(); ++i) {
            if (i) out.push_back(',');
            const auto& r = resolved_snippets[i];
            out += "{\"tag\":\"" + json_escape_str(r.raw_tag) +
                   "\",\"kind\":\"" + json_escape_str(r.kind) +
                   "\",\"source\":\"" + json_escape_str(r.source) +
                   "\",\"line\":" + std::to_string(r.line) +
                   ",\"verified\":" + (r.verified ? "true" : "false") +
                   ",\"snippet\":\"" + json_escape_str(r.snippet) + "\"}";
        }
        out += "]}";
        return out;
    }
};

// ============================================================================
// 6. TelemetryStore — Thread-Safe Air-Gapped Observability Engine
// ============================================================================

class TelemetryStore {
public:
    static constexpr size_t kInMemoryThresholdBytes = 32ULL * 1024 * 1024; // >32 MB streams via byte-offset index
    bool mask_pii_enabled = true;
    bool mask_ipv4_enabled = false;

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        sources_.clear();
        source_index_.clear();
        clusters_.clear();
        exact_template_map_.clear();
        drain_buckets_.clear();
        traces_.clear();
        metrics_.clear();
        metric_order_.clear();
        alerts_.clear();
        services_.clear();
        total_lines_ = 0;
        total_errors_ = 0;
        total_warnings_ = 0;
        total_bytes_ = 0;
        corpus_hasher_.reset();
    }

    // ------------------------------------------------------------------------
    // OTLP /v1/logs JSON Ingestor
    // ------------------------------------------------------------------------
    IngestStats ingest_otlp_logs(const std::string& json_body, const std::string& source_label = "otlp_logs") {
        IngestStats st{};
        st.source_label = sanitize_source_label(source_label, "otlp_logs");
        st.bytes = json_body.size();
        st.sha256 = sha256_hex(json_body);

        JsonValue root;
        std::string parse_err;
        if (!JsonParser::parse(json_body, root, &parse_err) || !root.is_object()) {
            st.ok = false;
            st.error_message = parse_err.empty() ? "OTLP logs root must be JSON object" : parse_err;
            return st;
        }

        const JsonValue* rlogs = root.find("resourceLogs");
        if (!rlogs || !rlogs->is_array()) {
            st.ok = false;
            st.error_message = "Missing resourceLogs array";
            return st;
        }

        std::lock_guard<std::mutex> lk(mu_);
        LogSource& src = get_or_create_source_locked(st.source_label, "otlp_logs");
        src.sha256 = st.sha256;
        src.total_bytes += json_body.size();
        total_bytes_ += json_body.size();
        corpus_hasher_.update(st.sha256);

        for (const auto& rl : rlogs->arr_val) {
            if (!rl.is_object()) continue;
            std::string service = "unknown";
            if (const JsonValue* res = rl.find("resource")) {
                if (const JsonValue* attrs = res->find("attributes")) {
                    auto kv = extract_otlp_attributes(*attrs);
                    std::string sname = find_attr(kv, "service.name");
                    if (!sname.empty()) service = sname;
                }
            }
            services_.insert(service);

            const JsonValue* slogs = rl.find("scopeLogs");
            if (!slogs || !slogs->is_array()) continue;
            for (const auto& sl : slogs->arr_val) {
                if (!sl.is_object()) continue;
                const JsonValue* recs = sl.find("logRecords");
                if (!recs || !recs->is_array()) continue;
                for (const auto& rec : recs->arr_val) {
                    if (!rec.is_object()) continue;

                    std::string ts;
                    if (const JsonValue* t = rec.find("timeUnixNano")) {
                        ts = format_unix_nano_iso(t->as_uint64(0));
                    } else if (const JsonValue* t2 = rec.find("observedTimeUnixNano")) {
                        ts = format_unix_nano_iso(t2->as_uint64(0));
                    }

                    Severity sev = Severity::Unknown;
                    if (const JsonValue* sn = rec.find("severityNumber")) {
                        sev = severity_from_otlp_number(static_cast<int>(sn->as_int64(0)));
                    }
                    if (const JsonValue* stxt = rec.find("severityText")) {
                        Severity parsed = parse_severity_str(stxt->as_string());
                        if (parsed != Severity::Unknown) sev = parsed;
                    }
                    if (sev == Severity::Unknown) sev = Severity::Info;

                    std::string body;
                    if (const JsonValue* b = rec.find("body")) {
                        body = extract_otlp_any_value(*b);
                    }
                    std::string trace_id;
                    if (const JsonValue* tid = rec.find("traceId")) trace_id = to_lower_ascii(tid->as_string());
                    std::string span_id;
                    if (const JsonValue* sid = rec.find("spanId")) span_id = to_lower_ascii(sid->as_string());

                    std::string extra_attrs;
                    if (const JsonValue* lattrs = rec.find("attributes")) {
                        auto kv = extract_otlp_attributes(*lattrs);
                        for (const auto& p : kv) {
                            if (p.first == "service.name" && service == "unknown" && !p.second.empty()) {
                                service = p.second;
                                services_.insert(service);
                            }
                            if (extra_attrs.size() < 256) {
                                if (!extra_attrs.empty()) extra_attrs += " ";
                                extra_attrs += p.first + "=" + p.second;
                            }
                        }
                    }

                    // Canonical single-line record stored verbatim for exact [source:line] citation
                    std::string line_text;
                    line_text.reserve(ts.size() + service.size() + body.size() + 64);
                    if (!ts.empty()) { line_text += ts; line_text.push_back(' '); }
                    line_text += severity_name(sev);
                    line_text += " [" + service + "]";
                    if (!trace_id.empty()) line_text += " trace_id=" + trace_id;
                    if (!span_id.empty())  line_text += " span_id=" + span_id;
                    line_text += " " + flatten_newlines(body);
                    if (!extra_attrs.empty()) line_text += " {" + extra_attrs + "}";

                    const uint64_t line_no = append_in_memory_line_locked(src, line_text);
                    ++st.lines;
                    ++total_lines_;
                    if (sev >= Severity::Error) { ++st.errors; ++src.error_count; ++total_errors_; }
                    else if (sev == Severity::Warn) { ++st.warnings; ++src.warn_count; ++total_warnings_; }

                    cluster_line_locked(src.label, line_no, sev, service, ts, body.empty() ? line_text : body, trace_id);
                    if (!trace_id.empty()) {
                        link_log_to_trace_locked(trace_id, src.label, line_no, sev, service, ts, body.empty() ? line_text : body);
                    }
                }
            }
        }
        return st;
    }

    // ------------------------------------------------------------------------
    // OTLP /v1/traces JSON Ingestor
    // ------------------------------------------------------------------------
    IngestStats ingest_otlp_traces(const std::string& json_body, const std::string& source_label = "otlp_traces") {
        IngestStats st{};
        st.source_label = sanitize_source_label(source_label, "otlp_traces");
        st.bytes = json_body.size();
        st.sha256 = sha256_hex(json_body);

        JsonValue root;
        std::string parse_err;
        if (!JsonParser::parse(json_body, root, &parse_err) || !root.is_object()) {
            st.ok = false;
            st.error_message = parse_err.empty() ? "OTLP traces root must be JSON object" : parse_err;
            return st;
        }

        const JsonValue* rspans = root.find("resourceSpans");
        if (!rspans || !rspans->is_array()) {
            st.ok = false;
            st.error_message = "Missing resourceSpans array";
            return st;
        }

        std::lock_guard<std::mutex> lk(mu_);
        LogSource& src = get_or_create_source_locked(st.source_label, "otlp_traces");
        src.sha256 = st.sha256;
        src.total_bytes += json_body.size();
        total_bytes_ += json_body.size();
        corpus_hasher_.update(st.sha256);

        ingest_otlp_resource_spans_array_locked(*rspans, src, st);
        return st;
    }

    // ------------------------------------------------------------------------
    // Grafana Unified Alerting & Alertmanager Webhook Parser
    // ------------------------------------------------------------------------
    IngestStats ingest_grafana_webhook(
        const std::string& json_body,
        const std::string& source_label = "grafana_alerts") {
        IngestStats st{};
        st.source_label = sanitize_source_label(source_label, "grafana_alerts");
        st.bytes = json_body.size();
        st.sha256 = sha256_hex(json_body);

        JsonValue root;
        std::string parse_err;
        if (!JsonParser::parse(json_body, root, &parse_err) || !root.is_object()) {
            st.ok = false;
            st.error_message = parse_err.empty() ? "Grafana webhook root must be JSON object" : parse_err;
            return st;
        }

        const JsonValue* alerts_arr = root.find("alerts");
        if (!alerts_arr || !alerts_arr->is_array()) {
            st.ok = false;
            st.error_message = "Missing alerts array in Grafana/Alertmanager webhook payload";
            return st;
        }

        const std::string top_status = root.find("status") ? to_lower_ascii(root.find("status")->as_string()) : "firing";

        std::lock_guard<std::mutex> lk(mu_);
        LogSource& src = get_or_create_source_locked(st.source_label, "grafana_alerts");
        src.sha256 = st.sha256;
        src.total_bytes += json_body.size();
        total_bytes_ += json_body.size();
        corpus_hasher_.update(st.sha256);

        auto get_kv_map = [](const JsonValue* obj) -> std::vector<std::pair<std::string, std::string>> {
            std::vector<std::pair<std::string, std::string>> out;
            if (!obj || !obj->is_object()) return out;
            out.reserve(obj->obj_val.size());
            for (const auto& kv : obj->obj_val) {
                out.emplace_back(kv.first, kv.second.as_string());
            }
            return out;
        };
        auto find_kv = [](const std::vector<std::pair<std::string, std::string>>& m,
                          std::initializer_list<const char*> keys) -> std::string {
            for (const char* k : keys) {
                for (const auto& kv : m) {
                    if (kv.first == k && !kv.second.empty()) return kv.second;
                }
            }
            return "";
        };

        for (const auto& item : alerts_arr->arr_val) {
            if (!item.is_object()) continue;
            AlertEvent ev{};
            ev.status = item.find("status") ? to_lower_ascii(item.find("status")->as_string()) : top_status;
            if (ev.status.empty()) ev.status = "firing";
            ev.labels = get_kv_map(item.find("labels"));
            ev.annotations = get_kv_map(item.find("annotations"));

            ev.alertname = find_kv(ev.labels, {"alertname", "rule_name", "name"});
            if (ev.alertname.empty() && root.find("title")) ev.alertname = root.find("title")->as_string();
            if (ev.alertname.empty()) ev.alertname = "GrafanaAlert";

            ev.service = find_kv(ev.labels, {"service", "service_name", "app", "job", "container", "deployment", "component"});
            if (ev.service.empty()) ev.service = "grafana";
            ev.ns = find_kv(ev.labels, {"namespace", "kube_namespace", "env", "cluster"});
            ev.severity = to_lower_ascii(find_kv(ev.labels, {"severity", "priority", "level"}));
            if (ev.severity.empty()) ev.severity = (ev.status == "firing") ? "error" : "info";
            ev.trace_id = to_lower_ascii(find_kv(ev.labels, {"trace_id", "traceId", "traceID"}));

            ev.summary = find_kv(ev.annotations, {"summary", "title", "message"});
            ev.description = find_kv(ev.annotations, {"description", "details", "text"});
            if (ev.summary.empty() && root.find("message")) ev.summary = root.find("message")->as_string();
            if (ev.starts_at.empty() && item.find("startsAt")) ev.starts_at = item.find("startsAt")->as_string();
            if (ev.ends_at.empty() && item.find("endsAt")) ev.ends_at = item.find("endsAt")->as_string();
            if (item.find("fingerprint")) ev.fingerprint = item.find("fingerprint")->as_string();
            if (item.find("generatorURL")) ev.generator_url = item.find("generatorURL")->as_string();
            if (item.find("dashboardURL")) ev.dashboard_url = item.find("dashboardURL")->as_string();
            if (item.find("panelURL")) ev.panel_url = item.find("panelURL")->as_string();

            if (const JsonValue* vals = item.find("values"); vals && vals->is_object()) {
                for (const auto& kv : vals->obj_val) {
                    if (kv.second.is_number() || kv.second.is_string()) {
                        double dv = kv.second.as_double(std::numeric_limits<double>::quiet_NaN());
                        if (std::isfinite(dv)) {
                            ev.values.emplace_back(kv.first, dv);
                        }
                    }
                }
            }

            // Automatically extract search keywords (service, namespace, alertname, error terms)
            {
                std::unordered_set<std::string> kw_seen;
                auto add_kw = [&](const std::string& w) {
                    std::string low = to_lower_ascii(trim_ascii(w));
                    if (low.size() >= 2 && kw_seen.insert(low).second) ev.extracted_keywords.push_back(low);
                };
                add_kw(ev.alertname);
                if (ev.service != "grafana") add_kw(ev.service);
                if (!ev.ns.empty()) add_kw(ev.ns);
                for (const auto& kv : tokenize_query(ev.summary + " " + ev.description)) {
                    if (kv.second >= 8.0) add_kw(kv.first);
                }
            }

            services_.insert(ev.service);

            Severity sev = Severity::Info;
            if (ev.status == "firing") {
                if (ev.severity == "critical" || ev.severity == "fatal" || ev.severity == "page" || ev.severity == "p1") {
                    sev = Severity::Fatal;
                } else if (ev.severity == "warning" || ev.severity == "warn") {
                    sev = Severity::Warn;
                } else {
                    sev = Severity::Error;
                }
            }

            std::string line_text;
            line_text.reserve(256);
            if (!ev.starts_at.empty()) { line_text += ev.starts_at; line_text.push_back(' '); }
            line_text += "ALERT[" + to_lower_ascii(ev.status) + "] " + severity_name(sev) +
                         " [" + ev.service + "]";
            if (!ev.ns.empty()) line_text += " ns=" + ev.ns;
            line_text += " alert=" + ev.alertname;
            if (!ev.summary.empty()) line_text += " summary=\"" + flatten_newlines(ev.summary) + "\"";
            if (!ev.description.empty()) line_text += " desc=\"" + flatten_newlines(ev.description) + "\"";
            if (!ev.values.empty()) {
                line_text += " values={";
                for (size_t vi = 0; vi < ev.values.size(); ++vi) {
                    if (vi) line_text += ",";
                    line_text += ev.values[vi].first + "=" + fmt_double_json(ev.values[vi].second, 4);
                }
                line_text += "}";
            }
            if (!ev.fingerprint.empty()) line_text += " fp=" + ev.fingerprint;

            const uint64_t lno = append_in_memory_line_locked(src, line_text);
            ev.source = src.label;
            ev.line = lno;
            ++st.lines;
            ++st.alerts;
            ++total_lines_;
            if (sev >= Severity::Error) { ++st.errors; ++src.error_count; ++total_errors_; }
            else if (sev == Severity::Warn) { ++st.warnings; ++src.warn_count; ++total_warnings_; }

            cluster_line_locked(src.label, lno, sev, ev.service, ev.starts_at, line_text, ev.trace_id);
            if (!ev.trace_id.empty()) {
                link_log_to_trace_locked(ev.trace_id, src.label, lno, sev, ev.service, ev.starts_at, line_text);
            }

            // Record firing alert metric values as anomalous metric observations
            for (const auto& vkv : ev.values) {
                const std::string mname = "grafana_alert_" + ev.alertname + "_" + vkv.first;
                const std::string lstr = "service=\"" + ev.service + "\",alertname=\"" + ev.alertname + "\"";
                observe_metric_locked(mname, "gauge", "", ev.service, lstr, src.label, lno, vkv.second);
                if (ev.status == "firing") {
                    const std::string mkey = mname + "|" + lstr;
                    auto mit = metrics_.find(mkey);
                    if (mit != metrics_.end()) {
                        mit->second.anomalous = true;
                        mit->second.anomaly_reason = "firing Grafana alert (" + ev.alertname + ")";
                    }
                }
                ++st.metrics;
            }

            alerts_.push_back(std::move(ev));
        }
        return st;
    }

    // ------------------------------------------------------------------------
    // Grafana Loki Query Response Parser (/loki/api/v1/query_range & push)
    // ------------------------------------------------------------------------
    IngestStats ingest_loki_json(
        const std::string& json_body,
        const std::string& source_label = "loki_logs") {
        IngestStats st{};
        st.source_label = sanitize_source_label(source_label, "loki_logs");
        st.bytes = json_body.size();
        st.sha256 = sha256_hex(json_body);

        JsonValue root;
        std::string parse_err;
        if (!JsonParser::parse(json_body, root, &parse_err) || !root.is_object()) {
            st.ok = false;
            st.error_message = parse_err.empty() ? "Loki JSON root must be object" : parse_err;
            return st;
        }

        const JsonValue* streams_arr = nullptr;
        if (const JsonValue* data = root.find("data"); data && data->is_object()) {
            streams_arr = data->find("result");
        }
        if (!streams_arr) {
            streams_arr = root.find("streams"); // Also accept Loki push payload
        }
        if (!streams_arr || !streams_arr->is_array()) {
            st.ok = false;
            st.error_message = "Missing Loki data.result[] or streams[] array";
            return st;
        }

        std::lock_guard<std::mutex> lk(mu_);
        LogSource& src = get_or_create_source_locked(st.source_label, "loki_logs");
        src.sha256 = st.sha256;
        src.total_bytes += json_body.size();
        total_bytes_ += json_body.size();
        corpus_hasher_.update(st.sha256);

        IngestLineState line_state{};
        for (const auto& entry : streams_arr->arr_val) {
            if (!entry.is_object()) continue;
            const JsonValue* stream_obj = entry.find("stream");
            std::string stream_svc;
            Severity stream_sev = Severity::Unknown;
            std::string stream_trace;
            if (stream_obj && stream_obj->is_object()) {
                auto pick = [&](std::initializer_list<const char*> keys) -> std::string {
                    for (const char* k : keys) {
                        if (const JsonValue* v = stream_obj->find(k)) {
                            std::string s = v->as_string();
                            if (!s.empty()) return s;
                        }
                    }
                    return "";
                };
                stream_svc = pick({"service_name", "service", "app", "container", "job", "component", "pod"});
                std::string lvl = pick({"level", "severity", "detected_level", "lvl"});
                stream_sev = parse_severity_str(lvl);
                stream_trace = to_lower_ascii(pick({"trace_id", "traceId", "traceID"}));
            }
            if (!stream_svc.empty()) services_.insert(stream_svc);

            const JsonValue* values = entry.find("values");
            if (!values || !values->is_array()) continue;
            for (const auto& pair : values->arr_val) {
                if (!pair.is_array() || pair.arr_val.size() < 2) continue;
                const uint64_t ts_ns = pair.arr_val[0].as_uint64(0);
                const std::string raw_line = pair.arr_val[1].as_string();
                const std::string ts_iso = format_unix_nano_iso(ts_ns);

                // Store canonical line with Loki timestamp + service context for verbatim [source:line] citation
                std::string stored_line;
                stored_line.reserve(ts_iso.size() + stream_svc.size() + raw_line.size() + 16);
                if (!ts_iso.empty() && raw_line.find(ts_iso.substr(0, 10)) == std::string::npos) {
                    stored_line += ts_iso;
                    stored_line.push_back(' ');
                }
                if (!stream_svc.empty() && raw_line.find("[" + stream_svc + "]") == std::string::npos &&
                    raw_line.find("service=" + stream_svc) == std::string::npos) {
                    stored_line += "[" + stream_svc + "] ";
                }
                stored_line += flatten_newlines(raw_line);

                const uint64_t lno = append_in_memory_line_locked(src, stored_line);

                // Parse severity / service / trace_id from the raw line (handles NDJSON inside Loki too!)
                Severity sev = Severity::Unknown;
                std::string svc = stream_svc;
                std::string ts = ts_iso;
                std::string msg = raw_line;
                std::string tid = stream_trace;

                const std::string trimmed = trim_ascii(raw_line);
                if (trimmed.size() >= 2 && trimmed.front() == '{' && trimmed.back() == '}') {
                    JsonValue jobj;
                    if (JsonParser::parse(trimmed, jobj) && jobj.is_object()) {
                        auto jpick = [&](std::initializer_list<const char*> keys) -> std::string {
                            for (const char* k : keys) {
                                if (const JsonValue* v = jobj.find(k)) {
                                    std::string s = v->as_string();
                                    if (!s.empty()) return s;
                                }
                            }
                            return "";
                        };
                        Severity jsev = parse_severity_str(jpick({"level", "severity", "lvl"}));
                        if (jsev != Severity::Unknown) sev = jsev;
                        std::string jsvc = jpick({"service", "service.name", "logger", "app"});
                        if (!jsvc.empty()) svc = jsvc;
                        std::string jmsg = jpick({"msg", "message", "error", "err"});
                        if (!jmsg.empty()) msg = jmsg;
                        std::string jtid = to_lower_ascii(jpick({"trace_id", "traceId", "traceID"}));
                        if (!jtid.empty()) tid = jtid;
                    }
                } else {
                    std::string extracted_svc, extracted_ts, extracted_tid;
                    extract_raw_metadata(raw_line, sev, extracted_svc, extracted_ts, extracted_tid);
                    if (svc.empty() && !extracted_svc.empty()) svc = extracted_svc;
                    if (ts.empty() && !extracted_ts.empty()) ts = extracted_ts;
                    if (tid.empty() && !extracted_tid.empty()) tid = extracted_tid;
                }

                if (sev == Severity::Unknown) sev = (stream_sev != Severity::Unknown) ? stream_sev : Severity::Info;
                if (svc.empty()) svc = src.label;
                services_.insert(svc);

                ++st.lines;
                ++total_lines_;
                if (sev >= Severity::Error) { ++st.errors; ++src.error_count; ++total_errors_; }
                else if (sev == Severity::Warn) { ++st.warnings; ++src.warn_count; ++total_warnings_; }

                line_state.last_cluster_idx = static_cast<int32_t>(
                    cluster_line_locked(src.label, lno, sev, svc, ts, msg, tid));
                line_state.last_severity = sev;
                if (!tid.empty()) {
                    link_log_to_trace_locked(tid, src.label, lno, sev, svc, ts, msg);
                }
            }
        }
        return st;
    }

    // ------------------------------------------------------------------------
    // Prometheus /api/v1/query & /api/v1/query_range JSON Parser
    // ------------------------------------------------------------------------
    IngestStats ingest_prometheus_json(
        const std::string& json_body,
        const std::string& source_label = "prom_query") {
        IngestStats st{};
        st.source_label = sanitize_source_label(source_label, "prom_query");
        st.bytes = json_body.size();
        st.sha256 = sha256_hex(json_body);

        JsonValue root;
        std::string parse_err;
        if (!JsonParser::parse(json_body, root, &parse_err) || !root.is_object()) {
            st.ok = false;
            st.error_message = parse_err.empty() ? "Prometheus JSON root must be object" : parse_err;
            return st;
        }

        const JsonValue* data = root.find("data");
        if (!data || !data->is_object()) {
            st.ok = false;
            st.error_message = "Missing Prometheus data object";
            return st;
        }
        const JsonValue* result = data->find("result");
        if (!result || !result->is_array()) {
            st.ok = false;
            st.error_message = "Missing Prometheus data.result array";
            return st;
        }
        const std::string rtype = data->find("resultType") ? data->find("resultType")->as_string() : "vector";

        std::lock_guard<std::mutex> lk(mu_);
        LogSource& src = get_or_create_source_locked(st.source_label, "prom_query");
        src.sha256 = st.sha256;
        src.total_bytes += json_body.size();
        total_bytes_ += json_body.size();
        corpus_hasher_.update(st.sha256);

        // Handle scalar resultType: [unix_ts, "value"]
        if (rtype == "scalar" && result->arr_val.size() >= 2 && !result->arr_val[0].is_object()) {
            double val = result->arr_val[1].as_double(std::numeric_limits<double>::quiet_NaN());
            if (std::isfinite(val)) {
                const uint64_t lno = append_in_memory_line_locked(src, "scalar " + fmt_double_json(val, 4));
                observe_metric_locked("scalar", "gauge", "", "prometheus", "", src.label, lno, val);
                ++st.lines;
                ++st.metrics;
            }
            return st;
        }

        for (const auto& series : result->arr_val) {
            if (!series.is_object()) continue;
            std::string mname = "prom_metric";
            std::string svc;
            std::vector<std::pair<std::string, std::string>> labels;
            if (const JsonValue* mobj = series.find("metric"); mobj && mobj->is_object()) {
                for (const auto& kv : mobj->obj_val) {
                    const std::string v = kv.second.as_string();
                    if (kv.first == "__name__") {
                        mname = v;
                    } else {
                        labels.emplace_back(kv.first, v);
                        if ((kv.first == "service" || kv.first == "app" || kv.first == "job") && svc.empty()) {
                            svc = v;
                        }
                    }
                }
            }
            if (svc.empty()) svc = "prometheus";
            services_.insert(svc);
            std::sort(labels.begin(), labels.end());
            std::string lstr;
            for (size_t i = 0; i < labels.size(); ++i) {
                if (i) lstr.push_back(',');
                lstr += labels[i].first + "=\"" + labels[i].second + "\"";
            }

            auto ingest_sample = [&](const JsonValue& pair) {
                if (!pair.is_array() || pair.arr_val.size() < 2) return;
                double val = pair.arr_val[1].as_double(std::numeric_limits<double>::quiet_NaN());
                if (!std::isfinite(val)) return;
                const std::string ts_str = pair.arr_val[0].as_string();
                const std::string mline = mname + (lstr.empty() ? "" : ("{" + lstr + "}")) +
                                          " " + fmt_double_json(val, 4) + " @" + ts_str;
                const uint64_t lno = append_in_memory_line_locked(src, mline);
                observe_metric_locked(mname, (rtype == "matrix" ? "range" : "gauge"), "", svc, lstr, src.label, lno, val);
                ++st.lines;
                ++st.metrics;
            };

            if (const JsonValue* val_pair = series.find("value"); val_pair && val_pair->is_array()) {
                ingest_sample(*val_pair);
            }
            if (const JsonValue* vals = series.find("values"); vals && vals->is_array()) {
                for (const auto& pair : vals->arr_val) {
                    ingest_sample(pair);
                }
            }
        }
        return st;
    }

    // ------------------------------------------------------------------------
    // Grafana Tempo / Jaeger Trace JSON Parser
    // ------------------------------------------------------------------------
    IngestStats ingest_tempo_json(
        const std::string& json_body,
        const std::string& source_label = "tempo_traces") {
        IngestStats st{};
        st.source_label = sanitize_source_label(source_label, "tempo_traces");
        st.bytes = json_body.size();
        st.sha256 = sha256_hex(json_body);

        JsonValue root;
        std::string parse_err;
        if (!JsonParser::parse(json_body, root, &parse_err) || !root.is_object()) {
            st.ok = false;
            st.error_message = parse_err.empty() ? "Tempo JSON root must be object" : parse_err;
            return st;
        }

        // Shape 1: Tempo OTLP `batches[]` or standard `resourceSpans[]`
        const JsonValue* batches = root.find("batches");
        if (!batches) batches = root.find("resourceSpans");
        if (batches && batches->is_array()) {
            std::lock_guard<std::mutex> lk(mu_);
            LogSource& src = get_or_create_source_locked(st.source_label, "tempo_traces");
            src.sha256 = st.sha256;
            src.total_bytes += json_body.size();
            total_bytes_ += json_body.size();
            corpus_hasher_.update(st.sha256);
            ingest_otlp_resource_spans_array_locked(*batches, src, st);
            return st;
        }

        // Shape 2: Tempo `/api/search` response `{ "traces": [ { "traceID", "rootServiceName", "rootTraceName", ... } ] }`
        if (const JsonValue* trs = root.find("traces"); trs && trs->is_array()) {
            std::lock_guard<std::mutex> lk(mu_);
            LogSource& src = get_or_create_source_locked(st.source_label, "tempo_traces");
            src.sha256 = st.sha256;
            src.total_bytes += json_body.size();
            total_bytes_ += json_body.size();
            corpus_hasher_.update(st.sha256);

            for (const auto& t : trs->arr_val) {
                if (!t.is_object()) continue;
                std::string tid = t.find("traceID") ? to_lower_ascii(t.find("traceID")->as_string()) : "";
                if (tid.empty() && t.find("traceId")) tid = to_lower_ascii(t.find("traceId")->as_string());
                if (tid.empty()) continue;

                TraceRecord& tr = traces_[tid];
                if (tr.trace_id.empty()) tr.trace_id = tid;
                if (t.find("rootServiceName")) tr.root_service = t.find("rootServiceName")->as_string();
                if (t.find("rootTraceName")) tr.root_span_name = t.find("rootTraceName")->as_string();
                if (t.find("durationMs")) tr.total_duration_ms = t.find("durationMs")->as_double(0.0);
                if (t.find("startTimeUnixNano")) tr.min_start_ns = t.find("startTimeUnixNano")->as_uint64(0);
                if (!tr.root_service.empty()) services_.insert(tr.root_service);

                std::string sum_line = "TEMPO_TRACE trace=" + tid + " root=" + tr.root_service + ":" +
                                       tr.root_span_name + " dur_ms=" + fmt_double_json(tr.total_duration_ms, 2);
                append_in_memory_line_locked(src, sum_line);
                ++st.lines;
                ++st.traces;
            }
            return st;
        }

        // Shape 3: Jaeger JSON `{ "data": [ { "traceID", "spans": [...], "processes": { "p1": {"serviceName": ...} } } ] }`
        if (const JsonValue* jdata = root.find("data"); jdata && jdata->is_array()) {
            std::lock_guard<std::mutex> lk(mu_);
            LogSource& src = get_or_create_source_locked(st.source_label, "tempo_traces");
            src.sha256 = st.sha256;
            src.total_bytes += json_body.size();
            total_bytes_ += json_body.size();
            corpus_hasher_.update(st.sha256);

            std::unordered_set<std::string> touched;
            for (const auto& jt : jdata->arr_val) {
                if (!jt.is_object()) continue;
                std::unordered_map<std::string, std::string> proc_svc;
                if (const JsonValue* procs = jt.find("processes"); procs && procs->is_object()) {
                    for (const auto& kv : procs->obj_val) {
                        if (kv.second.is_object() && kv.second.find("serviceName")) {
                            proc_svc[kv.first] = kv.second.find("serviceName")->as_string();
                        }
                    }
                }
                const JsonValue* spans = jt.find("spans");
                if (!spans || !spans->is_array()) continue;
                for (const auto& sp : spans->arr_val) {
                    if (!sp.is_object()) continue;
                    SpanRecord rec{};
                    rec.trace_id = sp.find("traceID") ? to_lower_ascii(sp.find("traceID")->as_string()) : "";
                    rec.span_id = sp.find("spanID") ? to_lower_ascii(sp.find("spanID")->as_string()) : "";
                    rec.name = sp.find("operationName") ? sp.find("operationName")->as_string() : "";
                    if (const JsonValue* pid = sp.find("processID")) {
                        auto pit = proc_svc.find(pid->as_string());
                        if (pit != proc_svc.end()) rec.service = pit->second;
                    }
                    if (rec.service.empty()) rec.service = "unknown";
                    services_.insert(rec.service);

                    const uint64_t start_us = sp.find("startTime") ? sp.find("startTime")->as_uint64(0) : 0;
                    const uint64_t dur_us = sp.find("duration") ? sp.find("duration")->as_uint64(0) : 0;
                    rec.start_time_ns = start_us * 1000ULL;
                    rec.end_time_ns = (start_us + dur_us) * 1000ULL;
                    rec.duration_ms = static_cast<double>(dur_us) / 1000.0;

                    if (const JsonValue* refs = sp.find("references"); refs && refs->is_array()) {
                        for (const auto& rf : refs->arr_val) {
                            if (rf.is_object() && rf.find("refType") &&
                                rf.find("refType")->as_string() == "CHILD_OF" && rf.find("spanID")) {
                                rec.parent_span_id = to_lower_ascii(rf.find("spanID")->as_string());
                                break;
                            }
                        }
                    }
                    if (const JsonValue* tags = sp.find("tags"); tags && tags->is_array()) {
                        for (const auto& tg : tags->arr_val) {
                            if (!tg.is_object() || !tg.find("key") || !tg.find("value")) continue;
                            std::string k = tg.find("key")->as_string();
                            std::string v = tg.find("value")->as_string();
                            rec.attributes.emplace_back(k, v);
                            if (k == "error" && (v == "true" || v == "1")) rec.status_code = 2;
                            if (k == "otel.status_code" && to_lower_ascii(v) == "error") rec.status_code = 2;
                            if (k == "otel.status_description") rec.status_message = v;
                        }
                    }
                    if (rec.trace_id.empty()) continue;

                    TraceRecord& tr = traces_[rec.trace_id];
                    if (tr.trace_id.empty()) tr.trace_id = rec.trace_id;
                    if (rec.start_time_ns > 0 && rec.start_time_ns < tr.min_start_ns) tr.min_start_ns = rec.start_time_ns;
                    if (rec.end_time_ns > tr.max_end_ns) tr.max_end_ns = rec.end_time_ns;
                    if (tr.max_end_ns >= tr.min_start_ns && tr.min_start_ns != std::numeric_limits<uint64_t>::max()) {
                        tr.total_duration_ms = static_cast<double>(tr.max_end_ns - tr.min_start_ns) / 1e6;
                    }
                    if (rec.parent_span_id.empty() || tr.root_span_name.empty()) {
                        tr.root_service = rec.service;
                        tr.root_span_name = rec.name;
                    }
                    if (rec.status_code == 2) {
                        tr.has_error = true;
                        ++tr.error_span_count;
                        ++st.errors;
                        ++src.error_count;
                    }
                    tr.spans.push_back(std::move(rec));
                    touched.insert(tr.trace_id);
                    ++st.spans;
                }
            }
            st.traces = touched.size();
            return st;
        }

        st.ok = false;
        st.error_message = "Unrecognized Tempo/Jaeger trace JSON schema";
        return st;
    }

    // ------------------------------------------------------------------------
    // OTLP /v1/metrics JSON Ingestor
    // ------------------------------------------------------------------------
    IngestStats ingest_otlp_metrics(const std::string& json_body, const std::string& source_label = "otlp_metrics") {
        IngestStats st{};
        st.source_label = sanitize_source_label(source_label, "otlp_metrics");
        st.bytes = json_body.size();
        st.sha256 = sha256_hex(json_body);

        JsonValue root;
        std::string parse_err;
        if (!JsonParser::parse(json_body, root, &parse_err) || !root.is_object()) {
            st.ok = false;
            st.error_message = parse_err.empty() ? "OTLP metrics root must be JSON object" : parse_err;
            return st;
        }

        const JsonValue* rmetrics = root.find("resourceMetrics");
        if (!rmetrics || !rmetrics->is_array()) {
            st.ok = false;
            st.error_message = "Missing resourceMetrics array";
            return st;
        }

        std::lock_guard<std::mutex> lk(mu_);
        LogSource& src = get_or_create_source_locked(st.source_label, "otlp_metrics");
        src.sha256 = st.sha256;
        src.total_bytes += json_body.size();
        total_bytes_ += json_body.size();
        corpus_hasher_.update(st.sha256);

        auto record_dp = [&](const std::string& mname, const std::string& mtype, const std::string& munit,
                             const std::string& svc, const JsonValue& dp, bool is_hist) {
            double val = 0.0;
            bool has_val = false;
            if (is_hist) {
                const JsonValue* cnt = dp.find("count");
                const JsonValue* sum = dp.find("sum");
                const JsonValue* mx = dp.find("max");
                if (mx) { val = mx->as_double(0.0); has_val = true; }
                else if (sum && cnt && cnt->as_double(0.0) > 0.0) {
                    val = sum->as_double(0.0) / cnt->as_double(1.0);
                    has_val = true;
                } else if (sum) { val = sum->as_double(0.0); has_val = true; }
                else if (cnt) { val = cnt->as_double(0.0); has_val = true; }
            } else {
                if (const JsonValue* d = dp.find("asDouble")) { val = d->as_double(0.0); has_val = true; }
                else if (const JsonValue* iv = dp.find("asInt")) { val = static_cast<double>(iv->as_int64(0)); has_val = true; }
            }
            if (!has_val) return;

            std::string labels_str;
            if (const JsonValue* attrs = dp.find("attributes")) {
                auto kv = extract_otlp_attributes(*attrs);
                std::sort(kv.begin(), kv.end());
                for (size_t i = 0; i < kv.size(); ++i) {
                    if (i) labels_str += ",";
                    labels_str += kv[i].first + "=\"" + kv[i].second + "\"";
                }
            }
            const std::string mline = mname + (labels_str.empty() ? "" : ("{" + labels_str + "}")) +
                                      " " + fmt_double_json(val, 4) + (munit.empty() ? "" : (" " + munit));
            const uint64_t lno = append_in_memory_line_locked(src, mline);
            observe_metric_locked(mname, mtype, munit, svc, labels_str, src.label, lno, val);
            ++st.metrics;
        };

        for (const auto& rm : rmetrics->arr_val) {
            if (!rm.is_object()) continue;
            std::string service = "unknown";
            if (const JsonValue* res = rm.find("resource")) {
                if (const JsonValue* attrs = res->find("attributes")) {
                    auto kv = extract_otlp_attributes(*attrs);
                    std::string sname = find_attr(kv, "service.name");
                    if (!sname.empty()) service = sname;
                }
            }
            services_.insert(service);

            const JsonValue* smetrics = rm.find("scopeMetrics");
            if (!smetrics || !smetrics->is_array()) continue;
            for (const auto& sm : smetrics->arr_val) {
                if (!sm.is_object()) continue;
                const JsonValue* mets = sm.find("metrics");
                if (!mets || !mets->is_array()) continue;
                for (const auto& m : mets->arr_val) {
                    if (!m.is_object()) continue;
                    std::string mname = m.find("name") ? m.find("name")->as_string() : "";
                    std::string munit = m.find("unit") ? m.find("unit")->as_string() : "";
                    if (mname.empty()) continue;

                    auto process_kind = [&](const char* field, const char* type_label, bool is_hist) {
                        const JsonValue* obj = m.find(field);
                        if (!obj || !obj->is_object()) return;
                        const JsonValue* dps = obj->find("dataPoints");
                        if (!dps || !dps->is_array()) return;
                        for (const auto& dp : dps->arr_val) {
                            if (dp.is_object()) record_dp(mname, type_label, munit, service, dp, is_hist);
                        }
                    };
                    process_kind("gauge", "gauge", false);
                    process_kind("sum", "sum", false);
                    process_kind("histogram", "histogram", true);
                    process_kind("exponentialHistogram", "histogram", true);
                }
            }
        }
        return st;
    }

    // ------------------------------------------------------------------------
    // Prometheus Exposition Text Parser
    // ------------------------------------------------------------------------
    IngestStats ingest_prometheus_text(const std::string& prom_text, const std::string& source_label = "prometheus") {
        IngestStats st{};
        st.source_label = sanitize_source_label(source_label, "prometheus");
        st.bytes = prom_text.size();
        st.sha256 = sha256_hex(prom_text);

        std::lock_guard<std::mutex> lk(mu_);
        LogSource& src = get_or_create_source_locked(st.source_label, "prometheus");
        src.sha256 = st.sha256;
        src.total_bytes += prom_text.size();
        total_bytes_ += prom_text.size();
        corpus_hasher_.update(st.sha256);

        std::unordered_map<std::string, std::string> type_map;
        size_t pos = 0;
        const size_t n = prom_text.size();

        while (pos < n) {
            size_t nl = prom_text.find('\n', pos);
            size_t end = (nl == std::string::npos) ? n : nl;
            if (end > pos && prom_text[end - 1] == '\r') --end;
            std::string raw_line(prom_text.data() + pos, end - pos);
            const uint64_t lno = append_in_memory_line_locked(src, raw_line);
            ++st.lines;

            std::string line = trim_ascii(raw_line);
            if (!line.empty()) {
                if (line[0] == '#') {
                    // # TYPE metric_name counter
                    if (line.rfind("# TYPE ", 0) == 0) {
                        std::istringstream iss(line.substr(7));
                        std::string mname, mtype;
                        if (iss >> mname >> mtype) {
                            type_map[mname] = mtype;
                        }
                    }
                } else {
                    // metric_name{k="v",...} value [timestamp]
                    size_t i = 0;
                    while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i])) && line[i] != '{') ++i;
                    std::string mname = line.substr(0, i);
                    std::string labels_str;
                    if (i < line.size() && line[i] == '{') {
                        size_t lb = i + 1;
                        bool in_q = false;
                        size_t le = lb;
                        while (le < line.size()) {
                            if (line[le] == '\\' && in_q && le + 1 < line.size()) { le += 2; continue; }
                            if (line[le] == '"') in_q = !in_q;
                            else if (line[le] == '}' && !in_q) break;
                            ++le;
                        }
                        if (le < line.size() && line[le] == '}') {
                            labels_str = line.substr(lb, le - lb);
                            i = le + 1;
                        }
                    }
                    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
                    if (!mname.empty() && i < line.size()) {
                        char* endp = nullptr;
                        double val = std::strtod(line.c_str() + i, &endp);
                        if (endp && endp != line.c_str() + i && std::isfinite(val)) {
                            std::string mtype = "gauge";
                            auto it = type_map.find(mname);
                            if (it != type_map.end()) mtype = it->second;
                            std::string svc = extract_prom_label(labels_str, "service");
                            if (svc.empty()) svc = extract_prom_label(labels_str, "job");
                            if (svc.empty()) svc = "prometheus";
                            services_.insert(svc);
                            observe_metric_locked(mname, mtype, "", svc, labels_str, src.label, lno, val);
                            ++st.metrics;
                        }
                    }
                }
            }

            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        return st;
    }

    // ------------------------------------------------------------------------
    // Raw Massive Log Ingestor (In-Memory)
    // ------------------------------------------------------------------------
    IngestStats ingest_raw_logs(const std::string& raw_text, const std::string& source_label = "raw.log") {
        IngestStats st{};
        st.source_label = sanitize_source_label(source_label, "raw.log");
        st.bytes = raw_text.size();
        st.sha256 = sha256_hex(raw_text);

        std::lock_guard<std::mutex> lk(mu_);
        LogSource& src = get_or_create_source_locked(st.source_label, "raw");
        src.sha256 = st.sha256;
        src.total_bytes += raw_text.size();
        total_bytes_ += raw_text.size();
        corpus_hasher_.update(st.sha256);

        // Pre-reserve contiguous arena & offset index for high throughput
        src.text_arena.reserve(src.text_arena.size() + raw_text.size() + 64);
        const size_t est_lines = std::max<size_t>(64, raw_text.size() / 96);
        src.line_offsets.reserve(src.line_offsets.size() + est_lines);

        IngestLineState line_state{};
        size_t pos = 0;
        const size_t n = raw_text.size();
        while (pos < n) {
            size_t nl = raw_text.find('\n', pos);
            size_t end = (nl == std::string::npos) ? n : nl;
            if (end > pos && raw_text[end - 1] == '\r') --end;

            const uint64_t lno = append_in_memory_line_view_locked(src, raw_text.data() + pos, end - pos);
            process_raw_line_locked(src, lno, raw_text.data() + pos, end - pos, line_state, st);

            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        return st;
    }

    // ------------------------------------------------------------------------
    // Streaming File Path Ingestor (Supports >32 MB via Disk Byte-Offset Index)
    // ------------------------------------------------------------------------
    IngestStats ingest_file_path(const std::string& file_path, size_t max_bytes = 256ULL * 1024 * 1024) {
        IngestStats st{};
        // Extract clean basename generically (zero static extension whitelist!)
        std::string base = file_path;
        size_t slash = base.find_last_of("/\\");
        if (slash != std::string::npos && slash + 1 < base.size()) base = base.substr(slash + 1);
        st.source_label = sanitize_source_label(base, "file.log");

        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs.is_open()) {
            st.ok = false;
            st.error_message = "Failed to open file: " + file_path;
            return st;
        }

        ifs.seekg(0, std::ios::end);
        const std::streamoff fsize_off = ifs.tellg();
        const uint64_t fsize = (fsize_off > 0) ? static_cast<uint64_t>(fsize_off) : 0ULL;
        ifs.seekg(0, std::ios::beg);

        const uint64_t bytes_limit = std::min<uint64_t>(fsize, static_cast<uint64_t>(max_bytes));
        const bool use_disk_index = (bytes_limit > kInMemoryThresholdBytes);

        // Quick peek for OTLP JSON payload (starts with '{' and contains resourceLogs/resourceSpans/resourceMetrics)
        if (!use_disk_index && bytes_limit > 0) {
            std::string whole(static_cast<size_t>(bytes_limit), '\0');
            ifs.read(&whole[0], static_cast<std::streamsize>(bytes_limit));
            whole.resize(static_cast<size_t>(ifs.gcount()));
            size_t first_nb = 0;
            while (first_nb < whole.size() && std::isspace(static_cast<unsigned char>(whole[first_nb]))) ++first_nb;
            if (first_nb < whole.size() && whole[first_nb] == '{') {
                const size_t probe_len = std::min<size_t>(whole.size(), 4096);
                std::string head = whole.substr(0, probe_len);
                if (head.find("\"resourceLogs\"") != std::string::npos) {
                    return ingest_otlp_logs(whole, st.source_label);
                }
                if (head.find("\"resourceSpans\"") != std::string::npos) {
                    return ingest_otlp_traces(whole, st.source_label);
                }
                if (head.find("\"resourceMetrics\"") != std::string::npos) {
                    return ingest_otlp_metrics(whole, st.source_label);
                }
                if (head.find("\"batches\"") != std::string::npos &&
                    (head.find("\"scopeSpans\"") != std::string::npos ||
                     head.find("\"instrumentationLibrarySpans\"") != std::string::npos)) {
                    return ingest_tempo_json(whole, st.source_label);
                }
                if (head.find("\"alerts\"") != std::string::npos &&
                    (head.find("\"startsAt\"") != std::string::npos ||
                     head.find("\"alertname\"") != std::string::npos ||
                     head.find("\"fingerprint\"") != std::string::npos)) {
                    return ingest_grafana_webhook(whole, st.source_label);
                }
                if (head.find("\"resultType\"") != std::string::npos &&
                    head.find("\"streams\"") != std::string::npos) {
                    return ingest_loki_json(whole, st.source_label);
                }
                if (head.find("\"resultType\"") != std::string::npos &&
                    (head.find("\"matrix\"") != std::string::npos ||
                     head.find("\"vector\"") != std::string::npos)) {
                    return ingest_prometheus_json(whole, st.source_label);
                }
            }
            return ingest_raw_logs(whole, st.source_label);
        }

        // Streaming chunked reader for large files (>32 MB) — never holds full file in RAM!
        std::lock_guard<std::mutex> lk(mu_);
        LogSource& src = get_or_create_source_locked(st.source_label, "file");
        src.disk_backed = true;
        src.disk_path = file_path;
        src.line_offsets.clear();
        src.line_offsets.reserve(static_cast<size_t>(std::min<uint64_t>(bytes_limit / 80ULL + 64ULL, 4000000ULL)));

        Sha256 file_hash;
        IngestLineState line_state{};
        constexpr size_t kBufSize = 1ULL << 20; // 1 MiB streaming buffer
        std::string buf(kBufSize, '\0');
        std::string carry;
        carry.reserve(4096);

        uint64_t total_read = 0;
        uint64_t cur_line_offset = 0;

        while (total_read < bytes_limit && ifs) {
            const size_t to_read = static_cast<size_t>(std::min<uint64_t>(kBufSize, bytes_limit - total_read));
            ifs.read(&buf[0], static_cast<std::streamsize>(to_read));
            const size_t got = static_cast<size_t>(ifs.gcount());
            if (got == 0) break;

            file_hash.update(buf.data(), got);
            total_read += got;

            size_t pos = 0;
            while (pos < got) {
                const void* nl_ptr = std::memchr(buf.data() + pos, '\n', got - pos);
                if (!nl_ptr) {
                    carry.append(buf.data() + pos, got - pos);
                    break;
                }
                const size_t nl = static_cast<size_t>(static_cast<const char*>(nl_ptr) - buf.data());
                const size_t seg_len = nl - pos;

                src.line_offsets.push_back(cur_line_offset);
                const uint64_t lno = src.line_offsets.size();
                src.line_count = lno;

                if (carry.empty()) {
                    size_t clean_len = seg_len;
                    if (clean_len > 0 && buf[pos + clean_len - 1] == '\r') --clean_len;
                    process_raw_line_locked(src, lno, buf.data() + pos, clean_len, line_state, st);
                    cur_line_offset += seg_len + 1;
                } else {
                    carry.append(buf.data() + pos, seg_len);
                    size_t raw_bytes = carry.size() + 1;
                    if (!carry.empty() && carry.back() == '\r') carry.pop_back();
                    process_raw_line_locked(src, lno, carry.data(), carry.size(), line_state, st);
                    carry.clear();
                    cur_line_offset += raw_bytes;
                }
                pos = nl + 1;
            }
        }
        if (!carry.empty()) {
            src.line_offsets.push_back(cur_line_offset);
            const uint64_t lno = src.line_offsets.size();
            src.line_count = lno;
            if (carry.back() == '\r') carry.pop_back();
            process_raw_line_locked(src, lno, carry.data(), carry.size(), line_state, st);
            carry.clear();
        }

        st.bytes = total_read;
        st.sha256 = file_hash.final_hex();
        src.sha256 = st.sha256;
        src.total_bytes = total_read;
        total_bytes_ += total_read;
        corpus_hasher_.update(st.sha256);
        return st;
    }

    // ------------------------------------------------------------------------
    // Verbatim Line Retrieval (Supports both In-Memory & Disk-Backed Sources)
    // ------------------------------------------------------------------------
    bool get_line(const std::string& source, uint64_t line_1based, std::string& out_line) const {
        std::lock_guard<std::mutex> lk(mu_);
        return get_line_locked(source, line_1based, out_line);
    }

    // ------------------------------------------------------------------------
    // Query-Ranked Evidence Pack Builder
    // ------------------------------------------------------------------------
    EvidencePack build_evidence_pack(
        const std::string& user_query,
        size_t max_chars = 24000,
        bool apply_pii_mask = true,
        const std::string& source_filter = "",
        const std::string& trace_id_focus = "") const {
        std::lock_guard<std::mutex> lk(mu_);
        EvidencePack pack{};
        const bool do_mask = apply_pii_mask && mask_pii_enabled;
        auto maybe_mask = [&](const std::string& s) -> std::string {
            return do_mask ? mask_pii(s, mask_ipv4_enabled) : s;
        };

        auto qtokens = tokenize_query(user_query);
        const std::string qlow = to_lower_ascii(user_query);
        const std::string focus_trace_low = to_lower_ascii(trim_ascii(trace_id_focus));

        // Count failing traces
        size_t failing_traces = 0;
        for (const auto& kv : traces_) {
            if (kv.second.has_error) ++failing_traces;
        }

        std::ostringstream oss;
        oss << "=== TELEMETRY CORPUS SUMMARY ===\n";
        oss << "Sources: " << sources_.size()
            << " | Total Lines: " << total_lines_
            << " | Errors: " << total_errors_
            << " | Warnings: " << total_warnings_
            << " | Unique Signatures: " << clusters_.size()
            << " | Traces: " << traces_.size() << " (failing: " << failing_traces << ")"
            << " | Metrics: " << metrics_.size() << "\n";
        oss << "Services: ";
        {
            size_t si = 0;
            for (const auto& s : services_) {
                if (si++) oss << ", ";
                oss << s;
                if (si >= 24) { oss << ", ..."; break; }
            }
            if (services_.empty()) oss << "(none)";
            oss << "\n";
        }
        oss << "Ingested Sources:\n";
        for (const auto& src : sources_) {
            if (!source_filter.empty() && src.label != source_filter) continue;
            oss << "  - " << src.label << " (" << src.kind << ", lines=" << src.line_count
                << ", errors=" << src.error_count << ", warns=" << src.warn_count
                << ", sha256=" << src.sha256.substr(0, 12) << ")\n";
        }
        oss << "\n";

        // ---- Section 1.5: Firing Grafana / Alertmanager Alerts ----
        if (!alerts_.empty()) {
            oss << "=== GRAFANA / ALERTMANAGER ALERTS ===\n";
            size_t emitted_a = 0;
            // Prioritize firing alerts first
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& al : alerts_) {
                    const bool is_firing = (al.status == "firing");
                    if ((pass == 0 && !is_firing) || (pass == 1 && is_firing)) continue;
                    oss << "  - [" << al.source << ":" << al.line << "] "
                        << (is_firing ? "[FIRING] " : "[RESOLVED] ")
                        << al.alertname << " (svc=" << al.service;
                    if (!al.ns.empty()) oss << ", ns=" << al.ns;
                    oss << ", sev=" << al.severity << ")";
                    if (!al.summary.empty()) oss << " — " << maybe_mask(al.summary);
                    if (!al.description.empty() && al.description != al.summary) {
                        std::string d = al.description;
                        if (d.size() > 220) d = d.substr(0, 220) + "...";
                        oss << " | " << maybe_mask(d);
                    }
                    if (!al.values.empty()) {
                        oss << " | values=";
                        for (size_t vi = 0; vi < al.values.size() && vi < 6; ++vi) {
                            if (vi) oss << ",";
                            oss << al.values[vi].first << ":" << fmt_double_json(al.values[vi].second, 3);
                        }
                    }
                    oss << "\n";
                    if (++emitted_a >= 12) break;
                }
                if (emitted_a >= 12) break;
            }
            oss << "\n";
        }

        // Reserve budgets across sections cleanly
        const size_t trace_budget   = (max_chars * 35) / 100;
        const size_t cluster_budget = (max_chars * 48) / 100;
        const size_t metric_budget  = max_chars - trace_budget - cluster_budget;

        // ---- Section 2: Ranked Failing / Relevant OTLP Trace Waterfalls ----
        if (!traces_.empty()) {
            struct ScoredTrace {
                const TraceRecord* tr;
                double score;
            };
            std::vector<ScoredTrace> ranked_traces;
            ranked_traces.reserve(traces_.size());
            for (const auto& kv : traces_) {
                const TraceRecord& tr = kv.second;
                double sc = 0.0;
                if (!focus_trace_low.empty() && tr.trace_id.rfind(focus_trace_low, 0) == 0) sc += 1000.0;
                if (qlow.find(tr.trace_id) != std::string::npos ||
                    (tr.trace_id.size() >= 8 && qlow.find(tr.trace_id.substr(0, 8)) != std::string::npos)) {
                    sc += 500.0;
                }
                if (tr.has_error) sc += 80.0 + std::min<double>(tr.error_span_count * 12.0, 60.0);
                sc += std::min<double>(std::log2(1.0 + std::max(0.0, tr.total_duration_ms)) * 4.0, 65.0);
                sc += std::min<double>(static_cast<double>(tr.spans.size()) * 3.0, 24.0);
                if (!tr.correlated_logs.empty()) sc += 15.0;

                // Keyword match against span names, services, error messages, exceptions
                std::string bag = to_lower_ascii(tr.root_service + " " + tr.root_span_name);
                bool has_exc = false;
                for (const auto& sp : tr.spans) {
                    bag += " " + to_lower_ascii(sp.service + " " + sp.name + " " + sp.status_message);
                    for (const auto& ev : sp.events) {
                        if (ev.is_exception) {
                            has_exc = true;
                            bag += " " + to_lower_ascii(ev.exception_type + " " + ev.exception_message + " " + ev.exception_stacktrace);
                        }
                    }
                }
                if (has_exc) sc += 30.0;
                sc += score_query_overlap(qtokens, bag);
                ranked_traces.push_back({&tr, sc});
            }
            std::sort(ranked_traces.begin(), ranked_traces.end(),
                      [](const ScoredTrace& a, const ScoredTrace& b) { return a.score > b.score; });

            std::ostringstream toss;
            toss << "=== CORRELATED OTLP TRACE WATERFALLS ===\n";
            std::unordered_map<std::string, int> topo_counts;
            for (const auto& st : ranked_traces) {
                std::string topo_key = st.tr->root_service + "|" + st.tr->root_span_name;
                for (const auto& sp : st.tr->spans) {
                    if (sp.status_code == 2) {
                        topo_key += ">" + sp.service + ":" + sp.name;
                    }
                }
                if (topo_counts[topo_key] >= 2 && pack.included_traces > 0) continue;
                std::string wf = format_trace_waterfall_locked(*st.tr, maybe_mask);
                if (toss.str().size() + wf.size() > trace_budget && pack.included_traces > 0) break;
                toss << wf << "\n";
                topo_counts[topo_key]++;
                ++pack.included_traces;
                if (pack.included_traces >= 6) break;
            }
            if (pack.included_traces > 0) oss << toss.str();
        }

        // ---- Section 3: Ranked Error/Warn Signatures & Verbatim Lines (±2 Context) ----
        if (!clusters_.empty()) {
            struct ScoredCluster {
                const LogCluster* cl;
                double score;
            };
            std::vector<ScoredCluster> ranked;
            ranked.reserve(clusters_.size());
            for (const auto& cl : clusters_) {
                if (!source_filter.empty()) {
                    bool match_src = false;
                    for (const auto& c : cl.sample_citations) {
                        if (c.source == source_filter) { match_src = true; break; }
                    }
                    if (!match_src) continue;
                }
                double sc = 0.0;
                switch (cl.severity) {
                    case Severity::Fatal: sc += 120.0; break;
                    case Severity::Error: sc += 90.0; break;
                    case Severity::Warn:  sc += 40.0; break;
                    case Severity::Info:  sc += 5.0; break;
                    default:              sc += 1.0; break;
                }
                sc += std::log2(static_cast<double>(cl.count) + 1.0) * 6.0;
                std::string bag = to_lower_ascii(cl.service + " " + cl.template_str);
                if (!cl.sample_citations.empty()) {
                    bag += " " + to_lower_ascii(cl.sample_citations[0].preview + " " + cl.sample_citations[0].stack_preview);
                }
                sc += score_query_overlap(qtokens, bag) * 2.5;
                if (!focus_trace_low.empty()) {
                    for (const auto& tid : cl.sample_trace_ids) {
                        if (tid.rfind(focus_trace_low, 0) == 0) sc += 150.0;
                    }
                }
                ranked.push_back({&cl, sc});
            }
            std::sort(ranked.begin(), ranked.end(),
                      [](const ScoredCluster& a, const ScoredCluster& b) { return a.score > b.score; });

            std::ostringstream coss;
            coss << "=== RANKED LOG SIGNATURES & VERBATIM EVIDENCE ===\n";
            for (size_t idx = 0; idx < ranked.size(); ++idx) {
                const LogCluster& cl = *ranked[idx].cl;
                std::ostringstream entry;
                entry << "[Cluster #" << cl.cluster_id << "] " << severity_name(cl.severity)
                      << " | svc=" << (cl.service.empty() ? "unknown" : cl.service)
                      << " | count=" << cl.count;
                if (!cl.first_ts.empty()) {
                    entry << " | window=" << cl.first_ts;
                    if (!cl.last_ts.empty() && cl.last_ts != cl.first_ts) entry << ".." << cl.last_ts;
                }
                entry << "\n  Template: " << maybe_mask(cl.template_str) << "\n";
                if (!cl.sample_trace_ids.empty()) {
                    entry << "  Traces: ";
                    for (size_t ti = 0; ti < cl.sample_trace_ids.size() && ti < 4; ++ti) {
                        if (ti) entry << ", ";
                        entry << "[trace:" << cl.sample_trace_ids[ti] << "]";
                    }
                    entry << "\n";
                }
                // Include verbatim citation + ±2 context lines for top 8 clusters
                const bool with_context = (idx < 8);
                const size_t max_samples = with_context ? 2 : 1;
                for (size_t si = 0; si < cl.sample_citations.size() && si < max_samples; ++si) {
                    const auto& cit = cl.sample_citations[si];
                    if (with_context && si == 0) {
                        uint64_t lstart = (cit.line > 2) ? (cit.line - 2) : 1;
                        uint64_t lend = cit.line + 2;
                        for (uint64_t ln = lstart; ln <= lend; ++ln) {
                            std::string ltxt;
                            if (get_line_locked(cit.source, ln, ltxt)) {
                                if (ltxt.size() > 640) ltxt = ltxt.substr(0, 640) + "...";
                                entry << (ln == cit.line ? "  >> " : "     ")
                                      << "[" << cit.source << ":" << ln << "] "
                                      << maybe_mask(ltxt) << "\n";
                                ++pack.included_lines;
                            }
                        }
                    } else {
                        std::string prev = cit.preview;
                        if (prev.size() > 640) prev = prev.substr(0, 640) + "...";
                        entry << "  >> [" << cit.source << ":" << cit.line << "] "
                              << maybe_mask(prev) << "\n";
                        ++pack.included_lines;
                    }
                    if (!cit.stack_preview.empty() && si == 0) {
                        entry << "  Stack Excerpt:\n";
                        std::istringstream ss(cit.stack_preview);
                        std::string sl;
                        int scnt = 0;
                        while (std::getline(ss, sl) && scnt < 6) {
                            entry << "    " << maybe_mask(sl) << "\n";
                            ++scnt;
                        }
                    }
                }
                const std::string estr = entry.str();
                if (coss.str().size() + estr.size() > cluster_budget && pack.included_clusters > 0) break;
                coss << estr << "\n";
                ++pack.included_clusters;
                if (pack.included_clusters >= 24) break;
            }
            if (pack.included_clusters > 0) oss << coss.str();
        }

        // ---- Section 4: Relevant Metric Anomalies & Key Counters ----
        if (!metrics_.empty()) {
            struct ScoredMetric {
                const MetricSeries* m;
                double score;
            };
            std::vector<ScoredMetric> ranked_m;
            ranked_m.reserve(metrics_.size());
            for (const auto& kv : metrics_) {
                const MetricSeries& m = kv.second;
                double sc = m.anomalous ? 100.0 : 10.0;
                std::string bag = to_lower_ascii(m.name + " " + m.service + " " + m.labels_str + " " + m.anomaly_reason);
                sc += score_query_overlap(qtokens, bag) * 3.0;
                ranked_m.push_back({&m, sc});
            }
            std::sort(ranked_m.begin(), ranked_m.end(),
                      [](const ScoredMetric& a, const ScoredMetric& b) { return a.score > b.score; });

            std::ostringstream moss;
            moss << "=== METRIC ANOMALIES & KEY TELEMETRY ===\n";
            for (const auto& sm : ranked_m) {
                const MetricSeries& m = *sm.m;
                std::ostringstream line;
                line << "  - ";
                if (m.last_line > 0 && !m.source.empty()) {
                    line << "[" << m.source << ":" << m.last_line << "] ";
                }
                line << m.name;
                if (!m.labels_str.empty()) line << "{" << maybe_mask(m.labels_str) << "}";
                line << " (" << m.type << (m.unit.empty() ? "" : (", " + m.unit)) << "): "
                     << "last=" << fmt_double_json(m.last_val, 3)
                     << " min=" << fmt_double_json(m.min_val, 3)
                     << " max=" << fmt_double_json(m.max_val, 3)
                     << " mean=" << fmt_double_json(m.mean, 3)
                     << " n=" << m.count;
                if (m.anomalous) line << " [ANOMALY: " << m.anomaly_reason << "]";
                line << "\n";
                const std::string lstr = line.str();
                if (moss.str().size() + lstr.size() > metric_budget && pack.included_metrics > 0) break;
                moss << lstr;
                ++pack.included_metrics;
                if (pack.included_metrics >= 30) break;
            }
            if (pack.included_metrics > 0) oss << moss.str();
        }

        pack.text = oss.str();
        if (pack.text.size() > max_chars) {
            pack.text.resize(max_chars);
            pack.text += "\n... [evidence pack clipped to budget] ...\n";
        }
        pack.evidence_sha256 = sha256_hex(pack.text);
        return pack;
    }

    // ------------------------------------------------------------------------
    // Deterministic Citation Verifier
    // ------------------------------------------------------------------------
    CitationAudit verify_citations(const std::string& text, bool apply_pii_mask = true) const {
        std::lock_guard<std::mutex> lk(mu_);
        CitationAudit audit{};
        const bool do_mask = apply_pii_mask && mask_pii_enabled;
        auto maybe_mask = [&](const std::string& s) -> std::string {
            return do_mask ? mask_pii(s, mask_ipv4_enabled) : s;
        };

        std::unordered_set<std::string> seen_tags;
        const size_t n = text.size();
        size_t i = 0;
        while (i < n) {
            if (text[i] != '[') { ++i; continue; }
            size_t close = text.find(']', i + 1);
            if (close == std::string::npos || close - i > 160) { ++i; continue; }

            // Skip markdown links like [label](url) if not a real citation format
            std::string inner = text.substr(i + 1, close - (i + 1));
            if (inner.find('\n') != std::string::npos || inner.find('\r') != std::string::npos ||
                inner.find('[') != std::string::npos) {
                ++i;
                continue;
            }

            // Case 1: [trace:<hex_id>]
            if (inner.size() > 6 &&
                pii_detail::iequals_at(inner, 0, "trace:", 6)) {
                std::string tid = to_lower_ascii(trim_ascii(inner.substr(6)));
                if (!tid.empty() && is_hex_or_alnum_token(tid)) {
                    std::string tag = "[trace:" + tid + "]";
                    if (seen_tags.insert(tag).second) {
                        ResolvedCitation rc{};
                        rc.raw_tag = tag;
                        rc.kind = "trace";
                        rc.source = tid;
                        const TraceRecord* tr = find_trace_by_id_or_prefix_locked(tid);
                        if (tr) {
                            rc.verified = true;
                            rc.source = tr->trace_id;
                            rc.snippet = "root=" + tr->root_service + ":" + tr->root_span_name +
                                         " spans=" + std::to_string(tr->spans.size()) +
                                         " dur_ms=" + fmt_double_json(tr->total_duration_ms, 2) +
                                         (tr->has_error ? " [ERROR]" : " [OK]");
                            ++audit.verified_citations;
                        } else {
                            rc.verified = false;
                            audit.unverified_list.push_back(tag);
                        }
                        ++audit.total_citations;
                        audit.resolved_snippets.push_back(std::move(rc));
                    }
                    i = close + 1;
                    continue;
                }
            }

            // Case 2: [source:line] or [source:line1-line2]
            size_t colon = inner.rfind(':');
            if (colon != std::string::npos && colon > 0 && colon + 1 < inner.size()) {
                std::string src_part = inner.substr(0, colon);
                std::string line_part = inner.substr(colon + 1);

                // Parse line number or range
                uint64_t l1 = 0, l2 = 0;
                bool is_range = false;
                bool valid_num = false;
                size_t dash = line_part.find('-');
                if (dash == std::string::npos) {
                    valid_num = parse_positive_u64(line_part, l1);
                    l2 = l1;
                } else {
                    is_range = true;
                    valid_num = parse_positive_u64(line_part.substr(0, dash), l1) &&
                                parse_positive_u64(line_part.substr(dash + 1), l2) &&
                                l2 >= l1;
                }

                // Filter out clock timestamps like [12:34] or [2026-12-29 12:34:56] or [ANOMALY: 5]
                if (valid_num && src_part.find(' ') == std::string::npos &&
                    !looks_like_timestamp_prefix(src_part) &&
                    !pii_detail::iequals_at(src_part, 0, "cluster", 7) &&
                    !pii_detail::iequals_at(src_part, 0, "http", 4)) {
                    const std::string tag = "[" + inner + "]";
                    if (seen_tags.insert(tag).second) {
                        ResolvedCitation rc{};
                        rc.raw_tag = tag;
                        rc.kind = "line";
                        rc.source = src_part;
                        rc.line = l1;

                        std::string line_txt;
                        bool ok = get_line_locked(src_part, l1, line_txt);
                        if (ok && is_range) {
                            std::string l2_txt;
                            ok = get_line_locked(src_part, l2, l2_txt);
                        }
                        if (ok) {
                            rc.verified = true;
                            if (line_txt.size() > 300) line_txt = line_txt.substr(0, 300) + "...";
                            rc.snippet = maybe_mask(line_txt);
                            ++audit.verified_citations;
                        } else {
                            rc.verified = false;
                            audit.unverified_list.push_back(tag);
                        }
                        ++audit.total_citations;
                        audit.resolved_snippets.push_back(std::move(rc));
                    }
                    i = close + 1;
                    continue;
                }
            }

            ++i;
        }
        return audit;
    }

    // ------------------------------------------------------------------------
    // JSON Serialization APIs for UI & HTTP Server
    // ------------------------------------------------------------------------
    std::string summary_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t failing_traces = 0;
        for (const auto& kv : traces_) if (kv.second.has_error) ++failing_traces;
        size_t anom_metrics = 0;
        for (const auto& kv : metrics_) if (kv.second.anomalous) ++anom_metrics;
        size_t firing_alerts = 0;
        for (const auto& a : alerts_) if (a.status == "firing") ++firing_alerts;

        Sha256 hcopy = corpus_hasher_;
        const std::string corpus_sha = hcopy.final_hex();

        std::string out = "{";
        out += "\"sources\":" + std::to_string(sources_.size());
        out += ",\"total_lines\":" + std::to_string(total_lines_);
        out += ",\"total_errors\":" + std::to_string(total_errors_);
        out += ",\"total_warnings\":" + std::to_string(total_warnings_);
        out += ",\"total_bytes\":" + std::to_string(total_bytes_);
        out += ",\"clusters\":" + std::to_string(clusters_.size());
        out += ",\"traces\":" + std::to_string(traces_.size());
        out += ",\"failing_traces\":" + std::to_string(failing_traces);
        out += ",\"metrics\":" + std::to_string(metrics_.size());
        out += ",\"anomalous_metrics\":" + std::to_string(anom_metrics);
        out += ",\"alerts\":" + std::to_string(alerts_.size());
        out += ",\"firing_alerts\":" + std::to_string(firing_alerts);
        out += ",\"mask_pii_enabled\":" + std::string(mask_pii_enabled ? "true" : "false");
        out += ",\"corpus_sha256\":\"" + corpus_sha + "\"";
        out += ",\"services\":[";
        bool first = true;
        for (const auto& s : services_) {
            if (!first) out.push_back(',');
            first = false;
            out += "\"" + json_escape_str(s) + "\"";
        }
        out += "]}";
        return out;
    }

    std::string sources_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::string out = "{\"sources\":[";
        for (size_t i = 0; i < sources_.size(); ++i) {
            if (i) out.push_back(',');
            const auto& s = sources_[i];
            out += "{\"label\":\"" + json_escape_str(s.label) +
                   "\",\"kind\":\"" + json_escape_str(s.kind) +
                   "\",\"disk_backed\":" + (s.disk_backed ? "true" : "false") +
                   ",\"bytes\":" + std::to_string(s.total_bytes) +
                   ",\"lines\":" + std::to_string(s.line_count) +
                   ",\"errors\":" + std::to_string(s.error_count) +
                   ",\"warnings\":" + std::to_string(s.warn_count) +
                   ",\"sha256\":\"" + json_escape_str(s.sha256) + "\"}";
        }
        out += "]}";
        return out;
    }

    std::string clusters_json(
        size_t limit = 50,
        const std::string& severity_filter = "",
        const std::string& query_filter = "") const {
        std::lock_guard<std::mutex> lk(mu_);
        const Severity min_sev = severity_filter.empty() ? Severity::Unknown : parse_severity_str(severity_filter);
        const std::string qlow = to_lower_ascii(trim_ascii(query_filter));

        std::vector<const LogCluster*> list;
        list.reserve(clusters_.size());
        for (const auto& cl : clusters_) {
            if (min_sev != Severity::Unknown && cl.severity < min_sev) continue;
            if (!qlow.empty()) {
                std::string hay = to_lower_ascii(cl.template_str + " " + cl.service);
                if (!cl.sample_citations.empty()) hay += " " + to_lower_ascii(cl.sample_citations[0].preview);
                if (hay.find(qlow) == std::string::npos) continue;
            }
            list.push_back(&cl);
        }
        std::sort(list.begin(), list.end(), [](const LogCluster* a, const LogCluster* b) {
            if (a->severity != b->severity) return a->severity > b->severity;
            return a->count > b->count;
        });
        if (list.size() > limit) list.resize(limit);

        auto maybe_mask = [&](const std::string& s) -> std::string {
            return mask_pii_enabled ? mask_pii(s, mask_ipv4_enabled) : s;
        };

        std::string out = "{\"total\":" + std::to_string(clusters_.size()) + ",\"clusters\":[";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i) out.push_back(',');
            const LogCluster& cl = *list[i];
            out += "{\"cluster_id\":" + std::to_string(cl.cluster_id) +
                   ",\"severity\":\"" + severity_name(cl.severity) +
                   "\",\"service\":\"" + json_escape_str(cl.service) +
                   "\",\"count\":" + std::to_string(cl.count) +
                   ",\"first_ts\":\"" + json_escape_str(cl.first_ts) +
                   "\",\"last_ts\":\"" + json_escape_str(cl.last_ts) +
                   "\",\"template\":\"" + json_escape_str(maybe_mask(cl.template_str)) +
                   "\",\"sample_citations\":[";
            for (size_t j = 0; j < cl.sample_citations.size(); ++j) {
                if (j) out.push_back(',');
                const auto& c = cl.sample_citations[j];
                out += "{\"source\":\"" + json_escape_str(c.source) +
                       "\",\"line\":" + std::to_string(c.line) +
                       ",\"preview\":\"" + json_escape_str(maybe_mask(c.preview)) + "\"}";
            }
            out += "],\"sample_trace_ids\":[";
            for (size_t j = 0; j < cl.sample_trace_ids.size(); ++j) {
                if (j) out.push_back(',');
                out += "\"" + json_escape_str(cl.sample_trace_ids[j]) + "\"";
            }
            out += "]}";
        }
        out += "]}";
        return out;
    }

    std::string traces_json(size_t limit = 50, bool errors_only = false) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<const TraceRecord*> list;
        list.reserve(traces_.size());
        for (const auto& kv : traces_) {
            if (errors_only && !kv.second.has_error) continue;
            list.push_back(&kv.second);
        }
        std::sort(list.begin(), list.end(), [](const TraceRecord* a, const TraceRecord* b) {
            if (a->has_error != b->has_error) return a->has_error > b->has_error;
            return a->total_duration_ms > b->total_duration_ms;
        });
        if (list.size() > limit) list.resize(limit);

        std::string out = "{\"total\":" + std::to_string(traces_.size()) + ",\"traces\":[";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i) out.push_back(',');
            const TraceRecord& tr = *list[i];
            out += "{\"trace_id\":\"" + json_escape_str(tr.trace_id) +
                   "\",\"root_service\":\"" + json_escape_str(tr.root_service) +
                   "\",\"root_span\":\"" + json_escape_str(tr.root_span_name) +
                   "\",\"duration_ms\":" + fmt_double_json(tr.total_duration_ms, 2) +
                   ",\"span_count\":" + std::to_string(tr.spans.size()) +
                   ",\"error_span_count\":" + std::to_string(tr.error_span_count) +
                   ",\"has_error\":" + (tr.has_error ? "true" : "false") +
                   ",\"correlated_log_count\":" + std::to_string(tr.correlated_logs.size()) + "}";
        }
        out += "]}";
        return out;
    }

    std::string trace_detail_json(const std::string& trace_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        const TraceRecord* tr = find_trace_by_id_or_prefix_locked(to_lower_ascii(trim_ascii(trace_id)));
        if (!tr) return "{\"error\":\"trace_not_found\"}";

        auto maybe_mask = [&](const std::string& s) -> std::string {
            return mask_pii_enabled ? mask_pii(s, mask_ipv4_enabled) : s;
        };

        std::string out = "{\"trace_id\":\"" + json_escape_str(tr->trace_id) +
                          "\",\"root_service\":\"" + json_escape_str(tr->root_service) +
                          "\",\"root_span\":\"" + json_escape_str(tr->root_span_name) +
                          "\",\"duration_ms\":" + fmt_double_json(tr->total_duration_ms, 2) +
                          ",\"has_error\":" + (tr->has_error ? "true" : "false") +
                          ",\"spans\":[";
        for (size_t i = 0; i < tr->spans.size(); ++i) {
            if (i) out.push_back(',');
            const auto& sp = tr->spans[i];
            out += "{\"span_id\":\"" + json_escape_str(sp.span_id) +
                   "\",\"parent_span_id\":\"" + json_escape_str(sp.parent_span_id) +
                   "\",\"service\":\"" + json_escape_str(sp.service) +
                   "\",\"name\":\"" + json_escape_str(sp.name) +
                   "\",\"duration_ms\":" + fmt_double_json(sp.duration_ms, 2) +
                   ",\"status_code\":" + std::to_string(sp.status_code) +
                   ",\"status_message\":\"" + json_escape_str(maybe_mask(sp.status_message)) +
                   "\",\"events\":[";
            for (size_t j = 0; j < sp.events.size(); ++j) {
                if (j) out.push_back(',');
                const auto& ev = sp.events[j];
                out += "{\"name\":\"" + json_escape_str(ev.name) +
                       "\",\"is_exception\":" + (ev.is_exception ? "true" : "false") +
                       ",\"exception_type\":\"" + json_escape_str(ev.exception_type) +
                       "\",\"exception_message\":\"" + json_escape_str(maybe_mask(ev.exception_message)) + "\"}";
            }
            out += "]}";
        }
        out += "],\"correlated_logs\":[";
        for (size_t i = 0; i < tr->correlated_logs.size(); ++i) {
            if (i) out.push_back(',');
            const auto& lg = tr->correlated_logs[i];
            out += "{\"source\":\"" + json_escape_str(lg.source) +
                   "\",\"line\":" + std::to_string(lg.line) +
                   ",\"severity\":\"" + severity_name(lg.severity) +
                   "\",\"service\":\"" + json_escape_str(lg.service) +
                   "\",\"timestamp\":\"" + json_escape_str(lg.timestamp) +
                   "\",\"message\":\"" + json_escape_str(maybe_mask(lg.message)) + "\"}";
        }
        out += "]}";
        return out;
    }

    std::string lines_json(const std::string& source, uint64_t start_line = 1, size_t count = 100) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = source_index_.find(source);
        if (it == source_index_.end()) return "{\"error\":\"source_not_found\",\"lines\":[]}";
        const LogSource& src = sources_[it->second];
        if (start_line == 0) start_line = 1;
        if (count > 2000) count = 2000;

        auto maybe_mask = [&](const std::string& s) -> std::string {
            return mask_pii_enabled ? mask_pii(s, mask_ipv4_enabled) : s;
        };

        std::string out = "{\"source\":\"" + json_escape_str(src.label) +
                          "\",\"total_lines\":" + std::to_string(src.line_count) +
                          ",\"start_line\":" + std::to_string(start_line) +
                          ",\"lines\":[";
        size_t emitted = 0;
        for (uint64_t ln = start_line; ln <= src.line_count && emitted < count; ++ln, ++emitted) {
            std::string txt;
            get_line_from_source_locked(src, ln, txt);
            if (emitted) out.push_back(',');
            out += "{\"line\":" + std::to_string(ln) +
                   ",\"text\":\"" + json_escape_str(maybe_mask(txt)) + "\"}";
        }
        out += "]}";
        return out;
    }

    std::string metrics_json(size_t limit = 100) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<const MetricSeries*> list;
        list.reserve(metrics_.size());
        for (const auto& kv : metrics_) list.push_back(&kv.second);
        std::sort(list.begin(), list.end(), [](const MetricSeries* a, const MetricSeries* b) {
            if (a->anomalous != b->anomalous) return a->anomalous > b->anomalous;
            return a->name < b->name;
        });
        if (list.size() > limit) list.resize(limit);

        std::string out = "{\"total\":" + std::to_string(metrics_.size()) + ",\"metrics\":[";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i) out.push_back(',');
            const MetricSeries& m = *list[i];
            out += "{\"name\":\"" + json_escape_str(m.name) +
                   "\",\"type\":\"" + json_escape_str(m.type) +
                   "\",\"unit\":\"" + json_escape_str(m.unit) +
                   "\",\"service\":\"" + json_escape_str(m.service) +
                   "\",\"labels\":\"" + json_escape_str(m.labels_str) +
                   "\",\"count\":" + std::to_string(m.count) +
                   ",\"min\":" + fmt_double_json(m.min_val, 4) +
                   ",\"max\":" + fmt_double_json(m.max_val, 4) +
                   ",\"last\":" + fmt_double_json(m.last_val, 4) +
                   ",\"mean\":" + fmt_double_json(m.mean, 4) +
                   ",\"anomalous\":" + (m.anomalous ? "true" : "false") +
                   ",\"anomaly_reason\":\"" + json_escape_str(m.anomaly_reason) + "\"}";
        }
        out += "]}";
        return out;
    }

    std::string alerts_json(size_t limit = 50, bool firing_only = false) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto maybe_mask = [&](const std::string& s) -> std::string {
            return mask_pii_enabled ? mask_pii(s, mask_ipv4_enabled) : s;
        };

        std::vector<const AlertEvent*> list;
        list.reserve(alerts_.size());
        for (const auto& a : alerts_) {
            if (firing_only && a.status != "firing") continue;
            list.push_back(&a);
        }
        std::sort(list.begin(), list.end(), [](const AlertEvent* a, const AlertEvent* b) {
            const bool af = (a->status == "firing");
            const bool bf = (b->status == "firing");
            if (af != bf) return af > bf;
            return a->starts_at > b->starts_at;
        });
        if (list.size() > limit) list.resize(limit);

        std::string out = "{\"total\":" + std::to_string(alerts_.size()) + ",\"alerts\":[";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i) out.push_back(',');
            const AlertEvent& a = *list[i];
            out += "{\"status\":\"" + json_escape_str(a.status) +
                   "\",\"alertname\":\"" + json_escape_str(a.alertname) +
                   "\",\"service\":\"" + json_escape_str(a.service) +
                   "\",\"namespace\":\"" + json_escape_str(a.ns) +
                   "\",\"severity\":\"" + json_escape_str(a.severity) +
                   "\",\"summary\":\"" + json_escape_str(maybe_mask(a.summary)) +
                   "\",\"description\":\"" + json_escape_str(maybe_mask(a.description)) +
                   "\",\"starts_at\":\"" + json_escape_str(a.starts_at) +
                   "\",\"ends_at\":\"" + json_escape_str(a.ends_at) +
                   "\",\"fingerprint\":\"" + json_escape_str(a.fingerprint) +
                   "\",\"source\":\"" + json_escape_str(a.source) +
                   "\",\"line\":" + std::to_string(a.line) +
                   ",\"dashboard_url\":\"" + json_escape_str(a.dashboard_url) +
                   "\",\"panel_url\":\"" + json_escape_str(a.panel_url) +
                   "\",\"keywords\":[";
            for (size_t k = 0; k < a.extracted_keywords.size(); ++k) {
                if (k) out.push_back(',');
                out += "\"" + json_escape_str(a.extracted_keywords[k]) + "\"";
            }
            out += "]}";
        }
        out += "]}";
        return out;
    }

    // Convenience accessors for unit tests / callers
    size_t cluster_count() const { std::lock_guard<std::mutex> lk(mu_); return clusters_.size(); }
    size_t trace_count() const { std::lock_guard<std::mutex> lk(mu_); return traces_.size(); }
    size_t metric_count() const { std::lock_guard<std::mutex> lk(mu_); return metrics_.size(); }
    size_t alert_count() const { std::lock_guard<std::mutex> lk(mu_); return alerts_.size(); }
    uint64_t total_lines() const { std::lock_guard<std::mutex> lk(mu_); return total_lines_; }
    uint64_t total_errors() const { std::lock_guard<std::mutex> lk(mu_); return total_errors_; }

    std::vector<AlertEvent> snapshot_alerts() const {
        std::lock_guard<std::mutex> lk(mu_);
        return alerts_;
    }

private:
    struct LogSource {
        std::string label;
        std::string kind;
        std::string disk_path;
        bool disk_backed = false;
        uint64_t total_bytes = 0;
        uint64_t line_count = 0;
        uint64_t error_count = 0;
        uint64_t warn_count = 0;
        std::string sha256;
        // Contiguous text arena (for in-memory sources) + byte offset of every 1-based line
        std::string text_arena;
        std::vector<uint64_t> line_offsets;
    };

    struct IngestLineState {
        int32_t last_cluster_idx = -1;
        Severity last_severity = Severity::Info;
        uint32_t stack_lines_attached = 0;
    };

    mutable std::mutex mu_;
    std::vector<LogSource> sources_;
    std::unordered_map<std::string, size_t> source_index_;
    std::vector<LogCluster> clusters_;
    std::unordered_map<std::string, size_t> exact_template_map_;
    std::unordered_map<std::string, std::vector<size_t>> drain_buckets_;
    std::unordered_map<std::string, TraceRecord> traces_;
    std::unordered_map<std::string, MetricSeries> metrics_;
    std::vector<std::string> metric_order_;
    std::vector<AlertEvent> alerts_;
    std::unordered_set<std::string> services_;
    uint64_t total_lines_ = 0;
    uint64_t total_errors_ = 0;
    uint64_t total_warnings_ = 0;
    uint64_t total_bytes_ = 0;
    Sha256 corpus_hasher_;

    // ------------------------------------------------------------------------
    // Internal Helpers
    // ------------------------------------------------------------------------

    static std::string sanitize_source_label(const std::string& raw, const std::string& fallback) {
        std::string out;
        out.reserve(raw.size());
        for (unsigned char c : raw) {
            if (c == '[' || c == ']' || c == '\n' || c == '\r' || c == '\t' || c == ' ') {
                out.push_back('_');
            } else if (c >= 0x20u && c < 0x7Fu) {
                out.push_back(static_cast<char>(c));
            }
        }
        return out.empty() ? fallback : out;
    }

    static std::string flatten_newlines(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            if (c == '\n') out += " \\n ";
            else if (c != '\r') out.push_back(c);
        }
        return out;
    }

    LogSource& get_or_create_source_locked(const std::string& label, const std::string& kind) {
        auto it = source_index_.find(label);
        if (it != source_index_.end()) return sources_[it->second];
        size_t idx = sources_.size();
        sources_.push_back(LogSource{});
        sources_.back().label = label;
        sources_.back().kind = kind;
        source_index_[label] = idx;
        return sources_.back();
    }

    uint64_t append_in_memory_line_view_locked(LogSource& src, const char* data, size_t len) {
        src.line_offsets.push_back(static_cast<uint64_t>(src.text_arena.size()));
        if (len > 0) src.text_arena.append(data, len);
        src.text_arena.push_back('\n');
        src.line_count = src.line_offsets.size();
        return src.line_count;
    }

    uint64_t append_in_memory_line_locked(LogSource& src, const std::string& line) {
        return append_in_memory_line_view_locked(src, line.data(), line.size());
    }

    bool get_line_from_source_locked(const LogSource& src, uint64_t line_1based, std::string& out_line) const {
        if (line_1based == 0 || line_1based > src.line_offsets.size()) return false;
        const size_t idx = static_cast<size_t>(line_1based - 1);
        const uint64_t start = src.line_offsets[idx];
        if (!src.disk_backed) {
            uint64_t end = (idx + 1 < src.line_offsets.size())
                ? src.line_offsets[idx + 1]
                : static_cast<uint64_t>(src.text_arena.size());
            if (end > start && src.text_arena[static_cast<size_t>(end - 1)] == '\n') --end;
            out_line.assign(src.text_arena.data() + start, static_cast<size_t>(end - start));
            return true;
        }
        std::ifstream ifs(src.disk_path, std::ios::binary);
        if (!ifs.is_open()) return false;
        ifs.seekg(static_cast<std::streamoff>(start), std::ios::beg);
        if (!std::getline(ifs, out_line)) return false;
        if (!out_line.empty() && out_line.back() == '\r') out_line.pop_back();
        return true;
    }

    bool get_line_locked(const std::string& source, uint64_t line_1based, std::string& out_line) const {
        auto it = source_index_.find(source);
        if (it == source_index_.end()) return false;
        return get_line_from_source_locked(sources_[it->second], line_1based, out_line);
    }

    // ---- Shared OTLP resourceSpans / Tempo batches Ingestor ----
    void ingest_otlp_resource_spans_array_locked(
        const JsonValue& rspans, LogSource& src, IngestStats& st) {
        std::unordered_set<std::string> touched_traces;
        for (const auto& rs : rspans.arr_val) {
            if (!rs.is_object()) continue;
            std::string service = "unknown";
            if (const JsonValue* res = rs.find("resource")) {
                if (const JsonValue* attrs = res->find("attributes")) {
                    auto kv = extract_otlp_attributes(*attrs);
                    std::string sname = find_attr(kv, "service.name");
                    if (!sname.empty()) service = sname;
                }
            }
            services_.insert(service);

            const JsonValue* sspans = rs.find("scopeSpans");
            if (!sspans) sspans = rs.find("instrumentationLibrarySpans"); // Tempo / legacy OTLP compat
            if (!sspans || !sspans->is_array()) continue;
            for (const auto& ss : sspans->arr_val) {
                if (!ss.is_object()) continue;
                const JsonValue* spans = ss.find("spans");
                if (!spans || !spans->is_array()) continue;

                for (const auto& sp : spans->arr_val) {
                    if (!sp.is_object()) continue;
                    SpanRecord rec{};
                    rec.service = service;
                    if (const JsonValue* v = sp.find("traceId")) rec.trace_id = to_lower_ascii(v->as_string());
                    if (const JsonValue* v = sp.find("spanId")) rec.span_id = to_lower_ascii(v->as_string());
                    if (const JsonValue* v = sp.find("parentSpanId")) rec.parent_span_id = to_lower_ascii(v->as_string());
                    if (const JsonValue* v = sp.find("name")) rec.name = v->as_string();
                    if (const JsonValue* v = sp.find("kind")) rec.kind = static_cast<int>(v->as_int64(0));
                    if (const JsonValue* v = sp.find("startTimeUnixNano")) rec.start_time_ns = v->as_uint64(0);
                    if (const JsonValue* v = sp.find("endTimeUnixNano")) rec.end_time_ns = v->as_uint64(0);
                    if (rec.end_time_ns >= rec.start_time_ns && rec.start_time_ns > 0) {
                        rec.duration_ms = static_cast<double>(rec.end_time_ns - rec.start_time_ns) / 1e6;
                    }

                    if (const JsonValue* status = sp.find("status"); status && status->is_object()) {
                        if (const JsonValue* c = status->find("code")) {
                            if (c->is_number()) {
                                rec.status_code = static_cast<int>(c->as_int64(0));
                            } else if (c->is_string()) {
                                const std::string cs = to_lower_ascii(c->as_string());
                                if (cs.find("error") != std::string::npos) rec.status_code = 2;
                                else if (cs.find("ok") != std::string::npos) rec.status_code = 1;
                                else rec.status_code = 0;
                            }
                        }
                        if (const JsonValue* m = status->find("message")) {
                            rec.status_message = m->as_string();
                        }
                    }

                    if (const JsonValue* attrs = sp.find("attributes")) {
                        rec.attributes = extract_otlp_attributes(*attrs);
                    }

                    if (const JsonValue* evs = sp.find("events"); evs && evs->is_array()) {
                        for (const auto& ev : evs->arr_val) {
                            if (!ev.is_object()) continue;
                            SpanEvent se{};
                            if (const JsonValue* en = ev.find("name")) se.name = en->as_string();
                            if (const JsonValue* et = ev.find("timeUnixNano")) se.time_ns = et->as_uint64(0);
                            if (const JsonValue* ea = ev.find("attributes")) se.attributes = extract_otlp_attributes(*ea);
                            if (se.name == "exception" || !find_attr(se.attributes, "exception.type").empty() ||
                                !find_attr(se.attributes, "exception.message").empty()) {
                                se.is_exception = true;
                                se.exception_type = find_attr(se.attributes, "exception.type");
                                se.exception_message = find_attr(se.attributes, "exception.message");
                                se.exception_stacktrace = find_attr(se.attributes, "exception.stacktrace");
                                if (rec.status_code == 0) rec.status_code = 2;
                            }
                            rec.events.push_back(std::move(se));
                        }
                    }

                    if (rec.trace_id.empty()) continue;

                    TraceRecord& tr = traces_[rec.trace_id];
                    if (tr.trace_id.empty()) tr.trace_id = rec.trace_id;
                    if (rec.start_time_ns > 0 && rec.start_time_ns < tr.min_start_ns) tr.min_start_ns = rec.start_time_ns;
                    if (rec.end_time_ns > tr.max_end_ns) tr.max_end_ns = rec.end_time_ns;
                    if (tr.max_end_ns >= tr.min_start_ns && tr.min_start_ns != std::numeric_limits<uint64_t>::max()) {
                        tr.total_duration_ms = static_cast<double>(tr.max_end_ns - tr.min_start_ns) / 1e6;
                    }
                    if (rec.parent_span_id.empty() || tr.root_span_name.empty()) {
                        if (rec.parent_span_id.empty()) {
                            tr.root_service = rec.service;
                            tr.root_span_name = rec.name;
                        } else if (tr.root_span_name.empty()) {
                            tr.root_service = rec.service;
                            tr.root_span_name = rec.name;
                        }
                    }
                    if (rec.status_code == 2) {
                        tr.has_error = true;
                        ++tr.error_span_count;
                        ++st.errors;
                        ++src.error_count;
                    }

                    std::string sum_line = "SPAN trace=" + rec.trace_id + " span=" + rec.span_id +
                        (rec.parent_span_id.empty() ? "" : (" parent=" + rec.parent_span_id)) +
                        " svc=" + rec.service + " op=" + rec.name +
                        " dur_ms=" + fmt_double_json(rec.duration_ms, 2) +
                        " status=" + (rec.status_code == 2 ? "ERROR" : (rec.status_code == 1 ? "OK" : "UNSET"));
                    if (!rec.status_message.empty()) sum_line += " msg=\"" + flatten_newlines(rec.status_message) + "\"";
                    append_in_memory_line_locked(src, sum_line);
                    ++st.lines;

                    tr.spans.push_back(std::move(rec));
                    touched_traces.insert(tr.trace_id);
                    ++st.spans;
                }
            }
        }
        st.traces = touched_traces.size();
    }

    // ---- OTLP Attribute & AnyValue Helpers ----
    static std::string extract_otlp_any_value(const JsonValue& v) {
        if (v.is_string()) return v.str_val;
        if (!v.is_object()) return v.as_string();
        if (const JsonValue* s = v.find("stringValue")) return s->as_string();
        if (const JsonValue* iv = v.find("intValue")) return iv->as_string();
        if (const JsonValue* dv = v.find("doubleValue")) return dv->as_string();
        if (const JsonValue* bv = v.find("boolValue")) return bv->as_bool() ? "true" : "false";
        if (const JsonValue* by = v.find("bytesValue")) return by->as_string();
        if (const JsonValue* av = v.find("arrayValue"); av && av->is_object()) {
            if (const JsonValue* vals = av->find("values"); vals && vals->is_array()) {
                std::string out = "[";
                for (size_t i = 0; i < vals->arr_val.size(); ++i) {
                    if (i) out += ",";
                    out += extract_otlp_any_value(vals->arr_val[i]);
                }
                out += "]";
                return out;
            }
        }
        return "";
    }

    static std::vector<std::pair<std::string, std::string>> extract_otlp_attributes(const JsonValue& arr) {
        std::vector<std::pair<std::string, std::string>> out;
        if (!arr.is_array()) return out;
        out.reserve(arr.arr_val.size());
        for (const auto& item : arr.arr_val) {
            if (!item.is_object()) continue;
            const JsonValue* k = item.find("key");
            const JsonValue* v = item.find("value");
            if (k && k->is_string() && v) {
                out.emplace_back(k->str_val, extract_otlp_any_value(*v));
            }
        }
        return out;
    }

    static std::string find_attr(const std::vector<std::pair<std::string, std::string>>& attrs, const char* key) {
        for (const auto& kv : attrs) {
            if (kv.first == key) return kv.second;
        }
        return "";
    }

    static std::string format_unix_nano_iso(uint64_t ns) {
        if (ns == 0) return "";
        const uint64_t sec = ns / 1000000000ULL;
        const uint64_t ms = (ns / 1000000ULL) % 1000ULL;
        std::time_t tt = static_cast<std::time_t>(sec);
        std::tm tm_utc{};
#ifdef _WIN32
        gmtime_s(&tm_utc, &tt);
#else
        gmtime_r(&tt, &tm_utc);
#endif
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03uZ",
                      tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday,
                      tm_utc.tm_hour, tm_utc.tm_min, tm_utc.tm_sec,
                      static_cast<unsigned>(ms));
        return std::string(buf);
    }

    static std::string extract_prom_label(const std::string& labels, const char* key) {
        const std::string pat = std::string(key) + "=\"";
        size_t p = labels.find(pat);
        if (p == std::string::npos) return "";
        p += pat.size();
        size_t e = labels.find('"', p);
        if (e == std::string::npos) return "";
        return labels.substr(p, e - p);
    }

    void observe_metric_locked(
        const std::string& name, const std::string& type, const std::string& unit,
        const std::string& service, const std::string& labels_str,
        const std::string& source, uint64_t lno, double val) {
        const std::string key = name + "|" + labels_str;
        auto it = metrics_.find(key);
        if (it == metrics_.end()) {
            MetricSeries ms{};
            ms.key = key;
            ms.name = name;
            ms.type = type;
            ms.unit = unit;
            ms.service = service;
            ms.labels_str = labels_str;
            ms.source = source;
            ms.last_line = lno;
            ms.observe(val);
            metrics_.emplace(key, std::move(ms));
            metric_order_.push_back(key);
        } else {
            it->second.last_line = lno;
            if (it->second.unit.empty() && !unit.empty()) it->second.unit = unit;
            it->second.observe(val);
        }
    }

    void link_log_to_trace_locked(
        const std::string& trace_id, const std::string& source, uint64_t line,
        Severity sev, const std::string& service, const std::string& ts, const std::string& msg) {
        if (trace_id.empty()) return;
        TraceRecord& tr = traces_[trace_id];
        if (tr.trace_id.empty()) tr.trace_id = trace_id;
        if (tr.correlated_logs.size() < 64) {
            CorrelatedLogRef ref{};
            ref.source = source;
            ref.line = line;
            ref.severity = sev;
            ref.service = service;
            ref.timestamp = ts;
            ref.message = msg.size() > 300 ? (msg.substr(0, 300) + "...") : msg;
            tr.correlated_logs.push_back(std::move(ref));
        }
        if (sev >= Severity::Error) tr.has_error = true;
    }

    // ---- Raw Log & Multi-Line Stack Trace Parser ----
    static bool is_stack_continuation(const char* data, size_t len) {
        if (len == 0) return false;
        if (data[0] == '\t') return true;
        size_t sp = 0;
        while (sp < len && data[sp] == ' ') ++sp;
        if (sp >= 2 && sp < len) {
            // Indented line like "    at com.app..." or "  File \"x.py\", line 10" or "  ..."
            return true;
        }
        // Unindented known stack-frame / chained-exception starters
        auto starts_with = [&](const char* pref) -> bool {
            size_t pl = std::strlen(pref);
            return len >= pl && std::memcmp(data + sp, pref, pl) == 0;
        };
        if (starts_with("at ") || starts_with("Caused by:") || starts_with("Suppressed:") ||
            starts_with("Traceback (most recent call last):") || starts_with("... ") ||
            starts_with("--- End of") || starts_with("goroutine ") || starts_with("stack backtrace:")) {
            return true;
        }
        return false;
    }

    void process_raw_line_locked(
        LogSource& src, uint64_t lno, const char* data, size_t len,
        IngestLineState& state, IngestStats& st) {
        ++st.lines;
        ++total_lines_;
        if (len == 0) return;

        // Multi-line stack trace attachment to preceding event
        if (state.last_cluster_idx >= 0 && is_stack_continuation(data, len)) {
            LogCluster& cl = clusters_[static_cast<size_t>(state.last_cluster_idx)];
            if (!cl.sample_citations.empty() && state.stack_lines_attached < 8 &&
                cl.sample_citations.back().stack_preview.size() < 1200) {
                if (!cl.sample_citations.back().stack_preview.empty()) {
                    cl.sample_citations.back().stack_preview.push_back('\n');
                }
                const size_t take = std::min<size_t>(len, 240);
                cl.sample_citations.back().stack_preview.append(data, take);
                ++state.stack_lines_attached;
            }
            return;
        }
        state.stack_lines_attached = 0;

        Severity sev = Severity::Unknown;
        std::string service;
        std::string ts;
        std::string msg;
        std::string trace_id;

        // Fast-path NDJSON / JSON-lines check
        size_t a = 0, b = len;
        while (a < b && std::isspace(static_cast<unsigned char>(data[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(data[b - 1]))) --b;

        bool parsed_ndjson = false;
        if (b - a >= 2 && data[a] == '{' && data[b - 1] == '}') {
            JsonValue obj;
            std::string jstr(data + a, b - a);
            if (JsonParser::parse(jstr, obj) && obj.is_object()) {
                parsed_ndjson = true;
                auto first_str = [&](std::initializer_list<const char*> keys) -> std::string {
                    for (const char* k : keys) {
                        if (const JsonValue* v = obj.find(k)) {
                            std::string s = v->as_string();
                            if (!s.empty()) return s;
                        }
                    }
                    return "";
                };
                std::string lv = first_str({"level", "severity", "lvl", "log.level", "severityText"});
                sev = parse_severity_str(lv);
                service = first_str({"service", "service.name", "logger", "component", "app", "module"});
                ts = first_str({"timestamp", "ts", "time", "@timestamp", "datetime"});
                msg = first_str({"msg", "message", "error", "err", "body", "event"});
                trace_id = to_lower_ascii(first_str({"trace_id", "traceId", "trace.id", "traceID"}));
                if (msg.empty()) msg = jstr;
            }
        }

        if (!parsed_ndjson) {
            msg.assign(data + a, b - a);
            extract_raw_metadata(msg, sev, service, ts, trace_id);
        }

        if (sev == Severity::Unknown) sev = Severity::Info;
        if (service.empty()) service = src.label;
        services_.insert(service);

        if (sev >= Severity::Error) {
            ++st.errors;
            ++src.error_count;
            ++total_errors_;
        } else if (sev == Severity::Warn) {
            ++st.warnings;
            ++src.warn_count;
            ++total_warnings_;
        }

        state.last_cluster_idx = static_cast<int32_t>(
            cluster_line_locked(src.label, lno, sev, service, ts, msg, trace_id));
        state.last_severity = sev;

        if (!trace_id.empty()) {
            link_log_to_trace_locked(trace_id, src.label, lno, sev, service, ts, msg);
        }
    }

    static void extract_raw_metadata(
        const std::string& line, Severity& sev, std::string& service,
        std::string& ts, std::string& trace_id) {
        const size_t n = line.size();
        // 1. Leading timestamp detection: ISO-8601 (YYYY-MM-DD...) or syslog (Mon DD HH:MM:SS) or dmesg ([ 12.34])
        if (n >= 19 && std::isdigit(static_cast<unsigned char>(line[0])) &&
            std::isdigit(static_cast<unsigned char>(line[1])) &&
            std::isdigit(static_cast<unsigned char>(line[2])) &&
            std::isdigit(static_cast<unsigned char>(line[3])) &&
            (line[4] == '-' || line[4] == '/')) {
            size_t te = 10;
            while (te < n && te < 35 &&
                   (std::isdigit(static_cast<unsigned char>(line[te])) ||
                    line[te] == 'T' || line[te] == ' ' || line[te] == ':' ||
                    line[te] == '.' || line[te] == ',' || line[te] == 'Z' ||
                    line[te] == '+' || line[te] == '-')) {
                if (line[te] == ' ' && te > 12) break;
                ++te;
            }
            ts = line.substr(0, te);
        } else if (n >= 15 && std::isalpha(static_cast<unsigned char>(line[0])) &&
                   line[3] == ' ' && (line[6] == ' ' || line[5] == ' ') &&
                   line.find(':') < 16) {
            ts = line.substr(0, 15);
        }

        // 2. Severity detection (fast case-insensitive scan of first ~160 chars + exception keywords)
        const size_t scan_lim = std::min<size_t>(n, 240);
        auto contains_ci_word = [&](const char* w, size_t max_pos) -> bool {
            const size_t wl = std::strlen(w);
            if (max_pos < wl) return false;
            for (size_t i = 0; i + wl <= max_pos; ++i) {
                if (pii_detail::iequals_at(line, i, w, wl)) {
                    const bool left_ok = (i == 0) || !std::isalpha(static_cast<unsigned char>(line[i - 1]));
                    const bool right_ok = (i + wl == n) || !std::isalpha(static_cast<unsigned char>(line[i + wl]));
                    if (left_ok && right_ok) return true;
                }
            }
            return false;
        };

        if (contains_ci_word("fatal", scan_lim) || contains_ci_word("critical", scan_lim) ||
            contains_ci_word("panic", scan_lim) || contains_ci_word("oomkilled", scan_lim) ||
            contains_ci_word("segfault", scan_lim)) {
            sev = Severity::Fatal;
        } else if (contains_ci_word("error", scan_lim) || contains_ci_word("err", scan_lim) ||
                   contains_ci_word("severe", scan_lim) || contains_ci_word("exception", scan_lim) ||
                   contains_ci_word("traceback", scan_lim) || contains_ci_word("failed", scan_lim) ||
                   line.find(" 500 ") != std::string::npos || line.find(" 502 ") != std::string::npos ||
                   line.find(" 503 ") != std::string::npos || line.find(" 504 ") != std::string::npos ||
                   line.find("status=50") != std::string::npos) {
            sev = Severity::Error;
        } else if (contains_ci_word("warn", scan_lim) || contains_ci_word("warning", scan_lim) ||
                   line.find(" 429 ") != std::string::npos) {
            sev = Severity::Warn;
        } else if (contains_ci_word("debug", scan_lim)) {
            sev = Severity::Debug;
        } else if (contains_ci_word("trace", scan_lim)) {
            sev = Severity::Trace;
        } else if (contains_ci_word("info", scan_lim)) {
            sev = Severity::Info;
        }

        // 3. Service extraction: [service-name] or service=foo or svc=foo
        auto extract_kv_val = [&](const char* key) -> std::string {
            const size_t kl = std::strlen(key);
            size_t p = line.find(key);
            while (p != std::string::npos) {
                if (p == 0 || !std::isalnum(static_cast<unsigned char>(line[p - 1]))) {
                    size_t vs = p + kl;
                    if (vs < n && line[vs] == '"') ++vs;
                    size_t ve = vs;
                    while (ve < n && !std::isspace(static_cast<unsigned char>(line[ve])) &&
                           line[ve] != '"' && line[ve] != ',' && line[ve] != ';' &&
                           line[ve] != '}' && line[ve] != ']') {
                        ++ve;
                    }
                    if (ve > vs) return line.substr(vs, ve - vs);
                }
                p = line.find(key, p + 1);
            }
            return "";
        };

        service = extract_kv_val("service=");
        if (service.empty()) service = extract_kv_val("svc=");
        if (service.empty()) {
            // Check bracketed service tag like "[payment-svc]" after timestamp/severity
            size_t pos = ts.size();
            while (pos < scan_lim) {
                size_t lb = line.find('[', pos);
                if (lb == std::string::npos || lb >= scan_lim) break;
                size_t rb = line.find(']', lb + 1);
                if (rb == std::string::npos || rb - lb > 48) break;
                std::string cand = line.substr(lb + 1, rb - lb - 1);
                // Ignore pure severity brackets or numeric/timestamp brackets
                if (!cand.empty() && parse_severity_str(cand) == Severity::Unknown &&
                    std::isalpha(static_cast<unsigned char>(cand[0])) &&
                    cand.find(' ') == std::string::npos) {
                    service = cand;
                    break;
                }
                pos = rb + 1;
            }
        }

        // 4. Inline trace_id extraction
        trace_id = extract_kv_val("trace_id=");
        if (trace_id.empty()) trace_id = extract_kv_val("traceId=");
        if (trace_id.empty()) trace_id = extract_kv_val("trace-id=");
        if (!trace_id.empty()) trace_id = to_lower_ascii(trace_id);
    }

    // ---- Drain-Style Streaming Normalizer & Clustering ----
    static bool is_dynamic_token(const std::string& tok) {
        const size_t n = tok.size();
        if (n == 0) return false;

        // Pure number / float / negative / numeric-with-unit (e.g., 412ms, 8192B, 3.14s, #42)
        {
            size_t i = (tok[0] == '-' || tok[0] == '+' || tok[0] == '#') ? 1 : 0;
            size_t digits = 0;
            size_t dots = 0;
            while (i < n && (std::isdigit(static_cast<unsigned char>(tok[i])) || tok[i] == '.')) {
                if (tok[i] == '.') ++dots;
                else ++digits;
                ++i;
            }
            if (digits > 0 && dots <= 1) {
                if (i == n) return true;
                // Unit suffix: ms, s, us, ns, b, kb, mb, gb, %
                const size_t rem = n - i;
                if (rem <= 3) {
                    bool all_alpha_pct = true;
                    for (size_t k = i; k < n; ++k) {
                        if (!std::isalpha(static_cast<unsigned char>(tok[k])) && tok[k] != '%') {
                            all_alpha_pct = false;
                            break;
                        }
                    }
                    if (all_alpha_pct) return true;
                }
            }
        }

        // Hex address 0x...
        if (n >= 3 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
            bool all_h = true;
            for (size_t i = 2; i < n; ++i) if (!pii_detail::is_hex_char(tok[i])) { all_h = false; break; }
            if (all_h) return true;
        }

        // UUID: 8-4-4-4-12
        if (n == 36 && tok[8] == '-' && tok[13] == '-' && tok[18] == '-' && tok[23] == '-') {
            bool ok = true;
            for (size_t i = 0; i < 36; ++i) {
                if (i == 8 || i == 13 || i == 18 || i == 23) continue;
                if (!pii_detail::is_hex_char(tok[i])) { ok = false; break; }
            }
            if (ok) return true;
        }

        // Long hex hash / trace ID / container ID (>= 8 hex chars with at least 1 digit)
        if (n >= 8) {
            bool all_h = true;
            bool has_d = false;
            for (char c : tok) {
                if (!pii_detail::is_hex_char(c)) { all_h = false; break; }
                if (c >= '0' && c <= '9') has_d = true;
            }
            if (all_h && has_d) return true;
        }

        // IPv4 (with optional :port)
        if (std::isdigit(static_cast<unsigned char>(tok[0]))) {
            size_t ip_end = pii_detail::match_ipv4(tok, 0);
            if (ip_end == n) return true;
            if (ip_end > 0 && ip_end < n && tok[ip_end] == ':') return true;
        }

        // ISO timestamp or HH:MM:SS
        if (n >= 8 && std::isdigit(static_cast<unsigned char>(tok[0])) &&
            (tok.find(':') != std::string::npos || tok.find('-') != std::string::npos)) {
            size_t dcnt = 0;
            for (char c : tok) if (std::isdigit(static_cast<unsigned char>(c))) ++dcnt;
            if (dcnt >= 4) return true;
        }

        // Quoted dynamic literal ("..." or '...')
        if (n >= 4 && ((tok.front() == '"' && tok.back() == '"') || (tok.front() == '\'' && tok.back() == '\''))) {
            return true;
        }

        return false;
    }

    static std::vector<std::string> normalize_to_drain_tokens(const std::string& msg) {
        std::vector<std::string> toks;
        toks.reserve(24);
        const size_t n = msg.size();
        size_t i = 0;
        while (i < n && toks.size() < 28) {
            while (i < n && (std::isspace(static_cast<unsigned char>(msg[i])) || msg[i] == ',' || msg[i] == ';')) ++i;
            if (i >= n) break;
            size_t s = i;
            if (msg[i] == '"' || msg[i] == '\'') {
                char q = msg[i++];
                while (i < n && msg[i] != q) {
                    if (msg[i] == '\\' && i + 1 < n) i += 2;
                    else ++i;
                }
                if (i < n) ++i;
            } else {
                while (i < n && !std::isspace(static_cast<unsigned char>(msg[i])) &&
                       msg[i] != ',' && msg[i] != ';') ++i;
            }
            std::string raw(msg.data() + s, i - s);
            // Handle key=value pairs: preserve static key, normalize dynamic value
            size_t eq = raw.find('=');
            if (eq != std::string::npos && eq > 0 && eq + 1 < raw.size() && eq < 32) {
                std::string k = raw.substr(0, eq);
                std::string v = raw.substr(eq + 1);
                // Strip trailing punctuation on value
                while (!v.empty() && (v.back() == '}' || v.back() == ')' || v.back() == ']')) v.pop_back();
                // Preserve HTTP status codes like status=503 / code=500 so distinct failure classes don't merge!
                const std::string kl = to_lower_ascii(k);
                const bool keep_status = ((kl == "status" || kl == "code" || kl == "http_status" || kl == "status_code") &&
                                          v.size() == 3 && (v[0] == '4' || v[0] == '5'));
                if (!keep_status && (is_dynamic_token(v) || kl.find("id") != std::string::npos ||
                                     kl.find("ms") != std::string::npos || kl.find("time") != std::string::npos ||
                                     kl.find("ip") != std::string::npos || kl.find("user") != std::string::npos ||
                                     kl.find("req") != std::string::npos || kl.find("trace") != std::string::npos ||
                                     kl.find("span") != std::string::npos || kl.find("port") != std::string::npos)) {
                    toks.push_back(k + "=<*>");
                } else {
                    toks.push_back(std::move(raw));
                }
            } else {
                if (is_dynamic_token(raw)) {
                    // Collapse consecutive leading timestamps / wildcards cleanly
                    if (toks.empty() || toks.back() != "<*>") toks.push_back("<*>");
                } else {
                    toks.push_back(std::move(raw));
                }
            }
        }
        return toks;
    }

    static std::string join_tokens(const std::vector<std::string>& toks) {
        std::string out;
        for (size_t i = 0; i < toks.size(); ++i) {
            if (i) out.push_back(' ');
            out += toks[i];
        }
        return out;
    }

    size_t cluster_line_locked(
        const std::string& source, uint64_t line, Severity sev,
        const std::string& service, const std::string& ts,
        const std::string& msg, const std::string& trace_id) {
        std::vector<std::string> toks = normalize_to_drain_tokens(msg);
        if (toks.empty()) toks.push_back("<empty>");
        std::string tmpl = join_tokens(toks);

        // Fast-path O(1) exact normalized template match keyed by severity + template
        std::string exact_key;
        exact_key.reserve(tmpl.size() + 4);
        exact_key.push_back(static_cast<char>('0' + static_cast<int>(sev)));
        exact_key.push_back('|');
        exact_key += tmpl;

        auto eit = exact_template_map_.find(exact_key);
        size_t cidx = std::string::npos;
        if (eit != exact_template_map_.end()) {
            cidx = eit->second;
        } else {
            // Drain-style bucket lookup: (severity, token_len_bucket, first_static_token)
            std::string first_static = "<*>";
            for (const auto& t : toks) {
                if (t != "<*>" && !t.empty()) { first_static = t; break; }
            }
            const size_t len_bucket = toks.size();
            std::string bkey;
            bkey.reserve(first_static.size() + 12);
            bkey.push_back(static_cast<char>('0' + static_cast<int>(sev)));
            bkey.push_back('|');
            bkey += std::to_string(len_bucket);
            bkey.push_back('|');
            bkey += first_static;

            auto& bucket = drain_buckets_[bkey];
            double best_sim = 0.0;
            size_t best_idx = std::string::npos;
            const size_t probe_lim = std::min<size_t>(bucket.size(), 32);
            for (size_t bi = 0; bi < probe_lim; ++bi) {
                const LogCluster& cand = clusters_[bucket[bi]];
                if (cand.template_tokens.size() != toks.size()) continue;
                size_t matches = 0;
                size_t non_wild = 0;
                for (size_t k = 0; k < toks.size(); ++k) {
                    if (cand.template_tokens[k] == "<*>") {
                        ++matches;
                    } else {
                        ++non_wild;
                        if (cand.template_tokens[k] == toks[k]) ++matches;
                    }
                }
                const double sim = static_cast<double>(matches) / static_cast<double>(toks.size());
                if (sim >= 0.65 && non_wild > 0 && sim > best_sim) {
                    best_sim = sim;
                    best_idx = bucket[bi];
                }
            }

            if (best_idx != std::string::npos) {
                cidx = best_idx;
                // Generalize differing token positions to <*>
                LogCluster& cl = clusters_[cidx];
                bool changed = false;
                for (size_t k = 0; k < toks.size(); ++k) {
                    if (cl.template_tokens[k] != "<*>" && cl.template_tokens[k] != toks[k]) {
                        cl.template_tokens[k] = "<*>";
                        changed = true;
                    }
                }
                if (changed) cl.template_str = join_tokens(cl.template_tokens);
                exact_template_map_[exact_key] = cidx;
            } else {
                cidx = clusters_.size();
                LogCluster cl{};
                cl.cluster_id = static_cast<uint32_t>(cidx + 1);
                cl.template_str = tmpl;
                cl.template_tokens = std::move(toks);
                cl.severity = sev;
                cl.service = service;
                cl.first_ts = ts;
                cl.last_ts = ts;
                clusters_.push_back(std::move(cl));
                exact_template_map_[exact_key] = cidx;
                if (bucket.size() < 64) bucket.push_back(cidx);
            }
        }

        LogCluster& cl = clusters_[cidx];
        ++cl.count;
        if (cl.first_ts.empty() && !ts.empty()) cl.first_ts = ts;
        if (!ts.empty()) cl.last_ts = ts;
        if ((cl.service.empty() || cl.service == "unknown") && !service.empty()) cl.service = service;

        if (cl.sample_citations.size() < 5) {
            LineCitation cit{};
            cit.source = source;
            cit.line = line;
            cit.preview = (msg.size() > 320) ? (msg.substr(0, 320) + "...") : msg;
            cl.sample_citations.push_back(std::move(cit));
        }
        if (!trace_id.empty() && cl.sample_trace_ids.size() < 8) {
            if (std::find(cl.sample_trace_ids.begin(), cl.sample_trace_ids.end(), trace_id) == cl.sample_trace_ids.end()) {
                cl.sample_trace_ids.push_back(trace_id);
            }
        }
        return cidx;
    }

    // ---- Trace Tree Reconstruction & Formatting ----
    const TraceRecord* find_trace_by_id_or_prefix_locked(const std::string& id_low) const {
        if (id_low.empty()) return nullptr;
        auto it = traces_.find(id_low);
        if (it != traces_.end()) return &it->second;
        if (id_low.size() >= 8) {
            const TraceRecord* match = nullptr;
            for (const auto& kv : traces_) {
                if (kv.first.rfind(id_low, 0) == 0) {
                    if (match) return nullptr; // ambiguous prefix
                    match = &kv.second;
                }
            }
            return match;
        }
        return nullptr;
    }

    template <typename MaskFn>
    std::string format_trace_waterfall_locked(const TraceRecord& tr, MaskFn&& maybe_mask) const {
        std::ostringstream oss;
        oss << "[trace:" << tr.trace_id << "] root=" << tr.root_service << ":" << tr.root_span_name
            << " | total_ms=" << fmt_double_json(tr.total_duration_ms, 2)
            << " | spans=" << tr.spans.size()
            << " | status=" << (tr.has_error ? "ERROR" : "OK") << "\n";

        // Build parent -> children adjacency list
        std::unordered_map<std::string, std::vector<size_t>> children;
        std::unordered_set<std::string> known_spans;
        for (const auto& sp : tr.spans) known_spans.insert(sp.span_id);
        std::vector<size_t> roots;
        for (size_t i = 0; i < tr.spans.size(); ++i) {
            const auto& sp = tr.spans[i];
            if (sp.parent_span_id.empty() || known_spans.find(sp.parent_span_id) == known_spans.end()) {
                roots.push_back(i);
            } else {
                children[sp.parent_span_id].push_back(i);
            }
        }
        auto by_start = [&](size_t a, size_t b) {
            return tr.spans[a].start_time_ns < tr.spans[b].start_time_ns;
        };
        std::sort(roots.begin(), roots.end(), by_start);
        for (auto& kv : children) std::sort(kv.second.begin(), kv.second.end(), by_start);

        std::unordered_set<size_t> visited;
        size_t emitted_spans = 0;
        auto dfs = [&](auto&& self, size_t idx, int depth) -> void {
            if (emitted_spans >= 24 || !visited.insert(idx).second) return;
            ++emitted_spans;
            const SpanRecord& sp = tr.spans[idx];
            oss << "  " << std::string(static_cast<size_t>(std::min(depth, 8)) * 2, ' ')
                << (depth > 0 ? "|- " : "* ")
                << sp.service << "::" << sp.name
                << " (" << fmt_double_json(sp.duration_ms, 2) << "ms)";
            if (sp.status_code == 2) {
                oss << " [ERROR" << (sp.status_message.empty() ? "" : (": " + maybe_mask(sp.status_message))) << "]";
            }
            // Key diagnostic attributes
            for (const auto& a : sp.attributes) {
                if (a.first == "http.status_code" || a.first == "http.response.status_code" ||
                    a.first == "db.system" || a.first == "db.statement" ||
                    a.first == "rpc.grpc.status_code" || a.first == "error.type") {
                    std::string val = a.second;
                    if (val.size() > 80) val = val.substr(0, 80) + "...";
                    oss << " " << a.first << "=" << maybe_mask(val);
                }
            }
            oss << "\n";
            for (const auto& ev : sp.events) {
                if (ev.is_exception) {
                    oss << "  " << std::string(static_cast<size_t>(std::min(depth + 1, 8)) * 2, ' ')
                        << "! EXCEPTION " << ev.exception_type << ": "
                        << maybe_mask(ev.exception_message) << "\n";
                }
            }
            auto cit = children.find(sp.span_id);
            if (cit != children.end()) {
                for (size_t ch : cit->second) self(self, ch, depth + 1);
            }
        };
        for (size_t r : roots) dfs(dfs, r, 0);

        if (!tr.correlated_logs.empty()) {
            oss << "  Correlated Logs:\n";
            size_t cnt = 0;
            for (const auto& lg : tr.correlated_logs) {
                oss << "    [" << lg.source << ":" << lg.line << "] "
                    << severity_name(lg.severity) << " [" << lg.service << "] "
                    << maybe_mask(lg.message) << "\n";
                if (++cnt >= 8) break;
            }
        }
        return oss.str();
    }

    // ---- Query Tokenization & Scoring ----
    static std::vector<std::pair<std::string, double>> tokenize_query(const std::string& q) {
        static const std::unordered_set<std::string> kStop = {
            "the", "and", "for", "with", "what", "why", "how", "when", "where", "who",
            "are", "was", "were", "has", "have", "had", "this", "that", "from", "into",
            "about", "please", "find", "show", "explain", "cause", "root", "causing", "is", "in", "on", "of", "to", "a"
        };
        std::vector<std::pair<std::string, double>> out;
        std::unordered_set<std::string> seen;
        const size_t n = q.size();
        size_t i = 0;
        while (i < n) {
            while (i < n && !(std::isalnum(static_cast<unsigned char>(q[i])) ||
                              q[i] == '_' || q[i] == '-' || q[i] == '.')) ++i;
            size_t s = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(q[i])) ||
                             q[i] == '_' || q[i] == '-' || q[i] == '.')) ++i;
            if (i > s) {
                std::string tok = to_lower_ascii(q.substr(s, i - s));
                if (tok.size() >= 2 && seen.insert(tok).second) {
                    double w = kStop.count(tok) ? 0.5 : 8.0;
                    // Boost HTTP error codes, exception names, trace IDs, snake/kebab service identifiers
                    if (tok.find("exception") != std::string::npos || tok.find("error") != std::string::npos ||
                        tok.find("timeout") != std::string::npos || tok.find("oom") != std::string::npos ||
                        tok.find('-') != std::string::npos || tok.find('_') != std::string::npos) {
                        w = 18.0;
                    } else if (tok.size() == 3 && (tok[0] == '4' || tok[0] == '5') &&
                               std::isdigit(static_cast<unsigned char>(tok[1])) &&
                               std::isdigit(static_cast<unsigned char>(tok[2]))) {
                        w = 22.0;
                    } else if (tok.size() >= 16) {
                        bool hex = true;
                        for (char c : tok) if (!pii_detail::is_hex_char(c)) { hex = false; break; }
                        if (hex) w = 40.0;
                    }
                    out.emplace_back(std::move(tok), w);
                }
            }
        }
        return out;
    }

    static double score_query_overlap(
        const std::vector<std::pair<std::string, double>>& qtokens,
        const std::string& haystack_low) {
        double score = 0.0;
        for (const auto& kw : qtokens) {
            if (haystack_low.find(kw.first) != std::string::npos) {
                score += kw.second;
            }
        }
        return score;
    }

    // ---- Citation Parsing Helpers ----
    static bool parse_positive_u64(const std::string& s, uint64_t& out) {
        if (s.empty() || s.size() > 18) return false;
        uint64_t v = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            v = v * 10ULL + static_cast<uint64_t>(c - '0');
        }
        if (v == 0) return false;
        out = v;
        return true;
    }

    static bool is_hex_or_alnum_token(const std::string& s) {
        if (s.empty()) return false;
        for (unsigned char c : s) {
            if (!std::isalnum(c) && c != '-' && c != '_') return false;
        }
        return true;
    }

    static bool looks_like_timestamp_prefix(const std::string& s) {
        // Pure digits (like [12:34]) or HH:MM (like [12:34:56]) or ISO date-time (2026-12-29T12:34)
        bool has_alpha = false;
        for (unsigned char c : s) {
            if (std::isalpha(c) && c != 'T' && c != 't') { has_alpha = true; break; }
        }
        if (!has_alpha) return true;
        return false;
    }
};

} // namespace orochi::telemetry
