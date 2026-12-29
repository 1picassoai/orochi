#pragma once
// qwen4_shards.hpp — Zero-dependency C++17 Qwen4Config parser & Safetensors Multi-Shard Loader
// Designed for Qwen/Qwen3.8-Flash-Next (180B, qwen4_exp_text) raw official BF16 checkpoints.
// - Skips model.visual.* and mtp.* tensors/shards completely (never opens or mmaps them).
// - Keeps open POSIX file descriptors for O(1) zero-RAM pread() on PLE shards.
// - Lazily mmaps backbone/expert shards via mmap(PROT_READ, MAP_SHARED) on demand.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace orochi {
namespace qwen4 {

// ---------------------------------------------------------------------------
// Scalar format helpers (strict-aliasing safe, zero UB)
// ---------------------------------------------------------------------------
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even; preserve NaN
    if ((u & 0x7F800000U) == 0x7F800000U && (u & 0x007FFFFFU) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    uint32_t rounding_bias = 0x00007FFFU + ((u >> 16) & 1U);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h & 0x8000U) << 16;
    uint32_t e = (h >> 10) & 0x1FU;
    uint32_t m = h & 0x03FFU;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            // Subnormal
            e = 127 - 14;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000U | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency recursive-descent JSON parser
// ---------------------------------------------------------------------------
namespace json_detail {

struct JsonValue {
    enum Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_number() const { return type == Int || type == Double; }
    bool is_string() const { return type == String; }
    bool is_array() const { return type == Array; }
    bool is_object() const { return type == Object; }

    int64_t as_int(int64_t def = 0) const {
        if (type == Int) return ival;
        if (type == Double) return static_cast<int64_t>(dval);
        return def;
    }

    double as_double(double def = 0.0) const {
        if (type == Double) return dval;
        if (type == Int) return static_cast<double>(ival);
        return def;
    }

    bool as_bool(bool def = false) const {
        if (type == Bool) return bval;
        return def;
    }

    const JsonValue* get(const std::string& key) const {
        if (type != Object) return nullptr;
        auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

class Parser {
public:
    Parser(const char* data, size_t len) : cur_(data), end_(data + len) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return cur_ == end_;
    }

    // Low-level helpers also reused by streaming index/header parsers
    void skip_ws() {
        while (cur_ < end_ && (*cur_ == ' ' || *cur_ == '\t' || *cur_ == '\r' || *cur_ == '\n')) {
            ++cur_;
        }
    }

    bool consume(char c) {
        skip_ws();
        if (cur_ < end_ && *cur_ == c) {
            ++cur_;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return (cur_ < end_) ? *cur_ : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (cur_ >= end_ || *cur_ != '"') return false;
        ++cur_;
        out.clear();
        while (cur_ < end_) {
            char c = *cur_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (cur_ >= end_) return false;
                char esc = *cur_++;
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (end_ - cur_ < 4) return false;
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = *cur_++;
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else return false;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (cur_ >= end_ || *cur_ < '0' || *cur_ > '9') return false;
        uint64_t val = 0;
        while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9') {
            uint64_t d = static_cast<uint64_t>(*cur_ - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
            val = val * 10ULL + d;
            ++cur_;
        }
        out = val;
        return true;
    }

    bool parse_int64(int64_t& out) {
        skip_ws();
        if (cur_ >= end_) return false;
        bool neg = false;
        if (*cur_ == '-') {
            neg = true;
            ++cur_;
        }
        uint64_t uval = 0;
        if (!parse_uint64(uval)) return false;
        if (neg) {
            if (uval > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL) return false;
            if (uval == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL) {
                out = std::numeric_limits<int64_t>::min();
            } else {
                out = -static_cast<int64_t>(uval);
            }
        } else {
            if (uval > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
            out = static_cast<int64_t>(uval);
        }
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 128) return false;
        skip_ws();
        if (cur_ >= end_) return false;
        char c = *cur_;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++cur_;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++cur_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't') return match_literal("true");
        if (c == 'f') return match_literal("false");
        if (c == 'n') return match_literal("null");
        if (c == '-' || (c >= '0' && c <= '9')) {
            JsonValue dummy;
            return parse_number(dummy);
        }
        return false;
    }

private:
    const char* cur_;
    const char* end_;

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7FU) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFU) {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }

    bool match_literal(const char* lit) {
        size_t n = std::strlen(lit);
        if (static_cast<size_t>(end_ - cur_) < n) return false;
        if (std::memcmp(cur_, lit, n) != 0) return false;
        cur_ += n;
        return true;
    }

    bool parse_number(JsonValue& out) {
        const char* start = cur_;
        if (cur_ < end_ && *cur_ == '-') ++cur_;
        if (cur_ >= end_ || !(*cur_ >= '0' && *cur_ <= '9')) return false;
        while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9') ++cur_;
        bool is_float = false;
        if (cur_ < end_ && *cur_ == '.') {
            is_float = true;
            ++cur_;
            if (cur_ >= end_ || !(*cur_ >= '0' && *cur_ <= '9')) return false;
            while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9') ++cur_;
        }
        if (cur_ < end_ && (*cur_ == 'e' || *cur_ == 'E')) {
            is_float = true;
            ++cur_;
            if (cur_ < end_ && (*cur_ == '+' || *cur_ == '-')) ++cur_;
            if (cur_ >= end_ || !(*cur_ >= '0' && *cur_ <= '9')) return false;
            while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9') ++cur_;
        }
        std::string num_str(start, static_cast<size_t>(cur_ - start));
        if (!is_float) {
            char* ep = nullptr;
            errno = 0;
            long long v = std::strtoll(num_str.c_str(), &ep, 10);
            if (errno == 0 && ep == num_str.c_str() + num_str.size()) {
                out.type = JsonValue::Int;
                out.ival = static_cast<int64_t>(v);
                out.dval = static_cast<double>(v);
                return true;
            }
        }
        char* ep = nullptr;
        errno = 0;
        double d = std::strtod(num_str.c_str(), &ep);
        if (errno != 0 || ep != num_str.c_str() + num_str.size()) return false;
        out.type = JsonValue::Double;
        out.dval = d;
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > 128) return false;
        skip_ws();
        if (cur_ >= end_) return false;
        char c = *cur_;
        if (c == 'n') {
            if (!match_literal("null")) return false;
            out.type = JsonValue::Null;
            return true;
        }
        if (c == 't') {
            if (!match_literal("true")) return false;
            out.type = JsonValue::Bool;
            out.bval = true;
            return true;
        }
        if (c == 'f') {
            if (!match_literal("false")) return false;
            out.type = JsonValue::Bool;
            out.bval = false;
            return true;
        }
        if (c == '"') {
            out.type = JsonValue::String;
            return parse_string(out.sval);
        }
        if (c == '[') {
            ++cur_;
            out.type = JsonValue::Array;
            out.arr.clear();
            if (consume(']')) return true;
            for (;;) {
                JsonValue elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.arr.push_back(std::move(elem));
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '{') {
            ++cur_;
            out.type = JsonValue::Object;
            out.obj.clear();
            if (consume('}')) return true;
            for (;;) {
                std::string key;
                if (!parse_string(key)) return false;
                if (!consume(':')) return false;
                JsonValue val;
                if (!parse_value(val, depth + 1)) return false;
                out.obj.emplace(std::move(key), std::move(val));
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        return false;
    }
};

}  // namespace json_detail

// ---------------------------------------------------------------------------
// Qwen4Config — parsed from <model_dir>/config.json (text_config sub-object)
// ---------------------------------------------------------------------------
struct Qwen4Config {
    int hidden_size = 2560;
    int num_hidden_layers = 48;
    int num_attention_heads = 24;
    int num_key_value_heads = 2;
    int head_dim = 256;
    int vocab_size = 248320;
    int eos_token_id = 248044;

    int hc_count = 4;
    int hc_lowrank = 320;
    float rms_norm_eps = 1e-6f;

    int linear_conv_kernel_dim = 4;
    int linear_key_head_dim = 128;
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 48;
    int linear_value_head_dim = 128;
    std::string output_gate_type = "sigmoid";

    int num_experts = 512;
    int num_experts_per_tok = 10;
    int moe_intermediate_size = 640;
    int shared_expert_intermediate_size = 640;
    bool norm_topk_prob = true;

    float partial_rotary_factor = 0.25f;
    double rope_theta = 10000000.0;

    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;

    std::vector<int> ple_layer_ids = {2};
    int ple_embed_dim = 2560;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t ngram_vocab_size_base = 20000000;
    int make_ngram_vocab_size_divisible_by = 128;
    int split_ngram_parts = 128;
    int64_t seed = 1234;

    std::vector<bool> is_full_attn;

    Qwen4Config() {
        is_full_attn.resize(static_cast<size_t>(num_hidden_layers), false);
        for (int i = 0; i < num_hidden_layers; ++i) {
            is_full_attn[static_cast<size_t>(i)] = ((i + 1) % 4 == 0);
        }
    }

    bool parse_json(const std::string& json_str, std::string* err = nullptr) {
        json_detail::JsonValue root;
        json_detail::Parser parser(json_str.data(), json_str.size());
        if (!parser.parse(root) || !root.is_object()) {
            if (err) *err = "Failed to parse config.json as JSON object";
            return false;
        }

        // Prefer text_config sub-object (multimodal wrapper); fall back to root for text-only configs
        const json_detail::JsonValue* tc = root.get("text_config");
        if (!tc || !tc->is_object()) {
            tc = &root;
        }

        auto read_int = [&](const char* key, int& dst) {
            if (const auto* v = tc->get(key); v && v->is_number()) {
                dst = static_cast<int>(v->as_int(dst));
            }
        };
        auto read_i64 = [&](const char* key, int64_t& dst) {
            if (const auto* v = tc->get(key); v && v->is_number()) {
                dst = v->as_int(dst);
            }
        };
        auto read_float = [&](const char* key, float& dst) {
            if (const auto* v = tc->get(key); v && v->is_number()) {
                dst = static_cast<float>(v->as_double(dst));
            }
        };
        auto read_double = [&](const char* key, double& dst) {
            if (const auto* v = tc->get(key); v && v->is_number()) {
                dst = v->as_double(dst);
            }
        };
        auto read_bool = [&](const char* key, bool& dst) {
            if (const auto* v = tc->get(key); v && v->is_bool()) {
                dst = v->as_bool(dst);
            }
        };

        read_int("hidden_size", hidden_size);
        read_int("num_hidden_layers", num_hidden_layers);
        read_int("num_attention_heads", num_attention_heads);
        read_int("num_key_value_heads", num_key_value_heads);
        read_int("head_dim", head_dim);
        read_int("vocab_size", vocab_size);

        // eos_token_id can be int or list[int], in text_config or top-level root
        auto read_eos = [&](const json_detail::JsonValue* obj) -> bool {
            if (!obj) return false;
            const auto* v = obj->get("eos_token_id");
            if (!v || v->is_null()) return false;
            if (v->is_number()) {
                eos_token_id = static_cast<int>(v->as_int(eos_token_id));
                return true;
            }
            if (v->is_array() && !v->arr.empty() && v->arr[0].is_number()) {
                eos_token_id = static_cast<int>(v->arr[0].as_int(eos_token_id));
                return true;
            }
            return false;
        };
        if (!read_eos(tc)) {
            read_eos(&root);
        }

        read_int("hc_count", hc_count);
        read_int("hc_lowrank", hc_lowrank);
        read_float("rms_norm_eps", rms_norm_eps);

        read_int("linear_conv_kernel_dim", linear_conv_kernel_dim);
        read_int("linear_key_head_dim", linear_key_head_dim);
        read_int("linear_num_key_heads", linear_num_key_heads);
        read_int("linear_num_value_heads", linear_num_value_heads);
        read_int("linear_value_head_dim", linear_value_head_dim);

        if (const auto* v = tc->get("output_gate_type"); v && v->is_string() && !v->sval.empty()) {
            output_gate_type = v->sval;
        } else if (const auto* ha = tc->get("hidden_act"); ha && ha->is_string() && !ha->sval.empty()) {
            // Only override default if output_gate_type was explicitly null and hidden_act is set
            if (const auto* ogt = tc->get("output_gate_type"); ogt && ogt->is_null()) {
                output_gate_type = ha->sval;
            }
        }

        read_int("num_experts", num_experts);
        read_int("num_experts_per_tok", num_experts_per_tok);
        read_int("moe_intermediate_size", moe_intermediate_size);
        read_int("shared_expert_intermediate_size", shared_expert_intermediate_size);
        read_bool("norm_topk_prob", norm_topk_prob);

        // RoPE parameters: check direct keys first, then rope_parameters / rope_scaling sub-objects
        read_float("partial_rotary_factor", partial_rotary_factor);
        read_double("rope_theta", rope_theta);
        for (const char* rope_key : {"rope_parameters", "rope_scaling"}) {
            if (const auto* rp = tc->get(rope_key); rp && rp->is_object()) {
                if (const auto* prf = rp->get("partial_rotary_factor"); prf && prf->is_number()) {
                    partial_rotary_factor = static_cast<float>(prf->as_double(partial_rotary_factor));
                }
                if (const auto* rt = rp->get("rope_theta"); rt && rt->is_number()) {
                    rope_theta = rt->as_double(rope_theta);
                }
            }
        }

        read_int("indexer_n_heads", indexer_n_heads);
        read_int("indexer_kv_heads", indexer_kv_heads);
        read_int("indexer_head_dim", indexer_head_dim);
        read_int("indexer_budget", indexer_budget);
        read_int("indexer_compress_ratio", indexer_compress_ratio);

        // PLE config
        if (const auto* pl = tc->get("ple_layer_ids"); pl) {
            ple_layer_ids.clear();
            if (pl->is_array()) {
                for (const auto& item : pl->arr) {
                    if (item.is_number()) {
                        ple_layer_ids.push_back(static_cast<int>(item.as_int()));
                    }
                }
                std::sort(ple_layer_ids.begin(), ple_layer_ids.end());
                ple_layer_ids.erase(std::unique(ple_layer_ids.begin(), ple_layer_ids.end()), ple_layer_ids.end());
            }
        }
        // ple_embed_dim defaults to hidden_size when omitted or null
        ple_embed_dim = hidden_size;
        read_int("ple_embed_dim", ple_embed_dim);
        read_int("ple_conv_kernel_size", ple_conv_kernel_size);
        read_int("ngram_size", ngram_size);
        read_int("heads_per_ngram", heads_per_ngram);
        read_i64("ngram_vocab_size_base", ngram_vocab_size_base);
        read_int("make_ngram_vocab_size_divisible_by", make_ngram_vocab_size_divisible_by);
        read_int("split_ngram_parts", split_ngram_parts);
        read_i64("seed", seed);

        // layer_types -> vector<bool> is_full_attn
        is_full_attn.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), false);
        if (const auto* lt = tc->get("layer_types"); lt && lt->is_array() && !lt->arr.empty()) {
            size_t n = std::min(is_full_attn.size(), lt->arr.size());
            for (size_t i = 0; i < n; ++i) {
                if (lt->arr[i].is_string()) {
                    const std::string& s = lt->arr[i].sval;
                    is_full_attn[i] = (s == "full_attention" || s == "indexed_attention");
                }
            }
        } else {
            int interval = 4;
            read_int("full_attention_interval", interval);
            if (interval <= 0) interval = 4;
            for (int i = 0; i < num_hidden_layers; ++i) {
                is_full_attn[static_cast<size_t>(i)] = ((i + 1) % interval == 0);
            }
        }
        return true;
    }

    static bool load_from_file(const std::string& path, Qwen4Config& out, std::string* err = nullptr) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            if (err) *err = "Failed to open config file: " + path;
            return false;
        }
        std::string contents((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return out.parse_json(contents, err);
    }

    static bool load_from_dir(const std::string& model_dir, Qwen4Config& out, std::string* err = nullptr) {
        std::string path = model_dir;
        if (!path.empty() && path.back() != '/' && path.back() != '\\') path.push_back('/');
        path += "config.json";
        return load_from_file(path, out, err);
    }
};

// ---------------------------------------------------------------------------
// TensorSlice — location & metadata of a tensor inside a safetensors shard
// ---------------------------------------------------------------------------
struct TensorSlice {
    int shard_idx = -1;
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

// ---------------------------------------------------------------------------
// SafetensorsDir — Multi-shard loader with lazy mmap + O(1) pread()
// ---------------------------------------------------------------------------
class SafetensorsDir {
public:
    SafetensorsDir() = default;
    ~SafetensorsDir() { close(); }

    SafetensorsDir(const SafetensorsDir&) = delete;
    SafetensorsDir& operator=(const SafetensorsDir&) = delete;

    SafetensorsDir(SafetensorsDir&& other) noexcept
        : model_dir_(std::move(other.model_dir_)),
          shards_(std::move(other.shards_)),
          tensors_(std::move(other.tensors_)) {
        other.shards_.clear();
        other.tensors_.clear();
    }

    SafetensorsDir& operator=(SafetensorsDir&& other) noexcept {
        if (this != &other) {
            close();
            model_dir_ = std::move(other.model_dir_);
            shards_ = std::move(other.shards_);
            tensors_ = std::move(other.tensors_);
            other.shards_.clear();
            other.tensors_.clear();
        }
        return *this;
    }

    static bool should_skip_tensor(const std::string& name) {
        return name.compare(0, 13, "model.visual.") == 0 ||
               name.compare(0, 7, "visual.") == 0 ||
               name.compare(0, 4, "mtp.") == 0;
    }

    static bool is_ple_ngram_tensor(const std::string& name) {
        return name.find(".ple.ple_embedding.") != std::string::npos &&
               (name.find("ngram_embedding") != std::string::npos || name.find("shard_") != std::string::npos);
    }

    bool open(const std::string& model_dir, std::string* err = nullptr) {
        close();
        model_dir_ = model_dir;
        if (!model_dir_.empty() && model_dir_.back() != '/' && model_dir_.back() != '\\') {
            model_dir_.push_back('/');
        }

        std::vector<std::string> shard_files;
        std::string index_path = model_dir_ + "model.safetensors.index.json";
        std::ifstream index_ifs(index_path, std::ios::binary);
        if (index_ifs) {
            std::string idx_json((std::istreambuf_iterator<char>(index_ifs)), std::istreambuf_iterator<char>());
            if (!parse_index_json(idx_json, shard_files, err)) {
                return false;
            }
        } else {
            // Single-file fallback (model.safetensors)
            std::string single_path = model_dir_ + "model.safetensors";
            std::ifstream single_ifs(single_path, std::ios::binary);
            if (!single_ifs) {
                if (err) *err = "Neither model.safetensors.index.json nor model.safetensors found in " + model_dir_;
                return false;
            }
            shard_files.push_back("model.safetensors");
        }

        shards_.reserve(shard_files.size());
        for (const std::string& rel_name : shard_files) {
            std::string full_path = model_dir_ + rel_name;
            if (!open_and_index_shard(full_path, err)) {
                close();
                return false;
            }
        }
        return true;
    }

    void close() {
        for (auto& s : shards_) {
#ifdef _WIN32
            if (s.mapped) {
                UnmapViewOfFile(s.mapped);
                s.mapped = nullptr;
            }
            if (s.mapping_handle) {
                CloseHandle(s.mapping_handle);
                s.mapping_handle = nullptr;
            }
            if (s.file_handle != INVALID_HANDLE_VALUE) {
                CloseHandle(s.file_handle);
                s.file_handle = INVALID_HANDLE_VALUE;
            }
#else
            if (s.mapped && s.mapped != MAP_FAILED) {
                ::munmap(s.mapped, static_cast<size_t>(s.file_size));
                s.mapped = nullptr;
            }
            if (s.fd >= 0) {
                ::close(s.fd);
                s.fd = -1;
            }
#endif
        }
        shards_.clear();
        tensors_.clear();
    }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorSlice* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    const uint8_t* mmap_shard(int shard_idx) {
        if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= shards_.size()) return nullptr;
        ShardHandle& s = shards_[static_cast<size_t>(shard_idx)];
        if (s.mapped) return static_cast<const uint8_t*>(s.mapped);
        if (s.file_size == 0) return nullptr;

#ifdef _WIN32
        if (s.file_handle == INVALID_HANDLE_VALUE) return nullptr;
        s.mapping_handle = CreateFileMappingA(s.file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!s.mapping_handle) return nullptr;
        s.mapped = MapViewOfFile(s.mapping_handle, FILE_MAP_READ, 0, 0, 0);
        if (!s.mapped) {
            CloseHandle(s.mapping_handle);
            s.mapping_handle = nullptr;
            return nullptr;
        }
        return static_cast<const uint8_t*>(s.mapped);
#else
        if (s.fd < 0) return nullptr;
        void* p = ::mmap(nullptr, static_cast<size_t>(s.file_size), PROT_READ, MAP_SHARED, s.fd, 0);
        if (p == MAP_FAILED) return nullptr;
        s.mapped = p;
        return static_cast<const uint8_t*>(s.mapped);
#endif
    }

    const uint16_t* get_bf16_ptr(const std::string& name, size_t* out_elems = nullptr) {
        const TensorSlice* sl = find(name);
        if (!sl || sl->dtype != "BF16") return nullptr;
        const uint8_t* base = mmap_shard(sl->shard_idx);
        if (!base) return nullptr;
        const ShardHandle& s = shards_[static_cast<size_t>(sl->shard_idx)];
        if (sl->file_offset > s.file_size || sl->nbytes > s.file_size - sl->file_offset) return nullptr;
        if (out_elems) *out_elems = static_cast<size_t>(sl->nbytes / 2ULL);
        return reinterpret_cast<const uint16_t*>(base + sl->file_offset);
    }

    const float* get_f32_ptr(const std::string& name, size_t* out_elems = nullptr) {
        const TensorSlice* sl = find(name);
        if (!sl || sl->dtype != "F32") return nullptr;
        const uint8_t* base = mmap_shard(sl->shard_idx);
        if (!base) return nullptr;
        const ShardHandle& s = shards_[static_cast<size_t>(sl->shard_idx)];
        if (sl->file_offset > s.file_size || sl->nbytes > s.file_size - sl->file_offset) return nullptr;
        if (out_elems) *out_elems = static_cast<size_t>(sl->nbytes / 4ULL);
        return reinterpret_cast<const float*>(base + sl->file_offset);
    }

    bool pread_slice(int shard_idx, uint64_t file_offset, void* dst, size_t nbytes) const {
        if (nbytes == 0) return true;
        if (!dst || shard_idx < 0 || static_cast<size_t>(shard_idx) >= shards_.size()) return false;
        const ShardHandle& s = shards_[static_cast<size_t>(shard_idx)];
        if (file_offset > s.file_size || nbytes > s.file_size - file_offset) return false;

        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
#ifdef _WIN32
        if (s.file_handle == INVALID_HANDLE_VALUE) return false;
        while (done < nbytes) {
            OVERLAPPED ov;
            std::memset(&ov, 0, sizeof(ov));
            uint64_t off = file_offset + done;
            ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD chunk = static_cast<DWORD>(std::min<size_t>(nbytes - done, 0x40000000U));
            DWORD got = 0;
            if (!ReadFile(s.file_handle, out + done, chunk, &got, &ov) || got == 0) return false;
            done += static_cast<size_t>(got);
        }
        return true;
#else
        if (s.fd < 0) return false;
        while (done < nbytes) {
            ssize_t r = ::pread(
                s.fd,
                out + done,
                nbytes - done,
                static_cast<off_t>(file_offset + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
#endif
    }

    bool read_tensor_bytes(const std::string& name, void* dst, size_t max_bytes) const {
        const TensorSlice* sl = find(name);
        if (!sl) return false;
        if (sl->nbytes > max_bytes) return false;
        return pread_slice(sl->shard_idx, sl->file_offset, dst, static_cast<size_t>(sl->nbytes));
    }

    int shard_count() const { return static_cast<int>(shards_.size()); }

    bool is_ple_only_shard(int shard_idx) const {
        if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= shards_.size()) return false;
        return shards_[static_cast<size_t>(shard_idx)].is_ple_only;
    }

    bool is_shard_mapped(int shard_idx) const {
        if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= shards_.size()) return false;
        return shards_[static_cast<size_t>(shard_idx)].mapped != nullptr;
    }

    size_t mapped_shard_count() const {
        size_t n = 0;
        for (const auto& s : shards_) {
            if (s.mapped != nullptr) ++n;
        }
        return n;
    }

    const std::string& shard_path(int shard_idx) const {
        return shards_.at(static_cast<size_t>(shard_idx)).path;
    }

    const std::unordered_map<std::string, TensorSlice>& tensors() const { return tensors_; }

private:
    struct ShardHandle {
        std::string path;
        uint64_t file_size = 0;
        bool is_ple_only = false;
        void* mapped = nullptr;
#ifdef _WIN32
        HANDLE file_handle = INVALID_HANDLE_VALUE;
        HANDLE mapping_handle = nullptr;
#else
        int fd = -1;
#endif
    };

    std::string model_dir_;
    std::vector<ShardHandle> shards_;
    std::unordered_map<std::string, TensorSlice> tensors_;

    static bool parse_index_json(
        const std::string& idx_json,
        std::vector<std::string>& out_shards,
        std::string* err) {
        json_detail::Parser p(idx_json.data(), idx_json.size());
        if (!p.consume('{')) {
            if (err) *err = "Invalid model.safetensors.index.json: expected '{'";
            return false;
        }
        bool found_weight_map = false;
        std::unordered_set<std::string> seen_shards;
        if (!p.consume('}')) {
            for (;;) {
                std::string top_key;
                if (!p.parse_string(top_key) || !p.consume(':')) {
                    if (err) *err = "Invalid model.safetensors.index.json: malformed key";
                    return false;
                }
                if (top_key == "weight_map") {
                    found_weight_map = true;
                    if (!p.consume('{')) {
                        if (err) *err = "Invalid model.safetensors.index.json: weight_map must be object";
                        return false;
                    }
                    if (!p.consume('}')) {
                        for (;;) {
                            std::string tensor_name, shard_file;
                            if (!p.parse_string(tensor_name) || !p.consume(':') || !p.parse_string(shard_file)) {
                                if (err) *err = "Invalid model.safetensors.index.json: malformed weight_map entry";
                                return false;
                            }
                            if (!should_skip_tensor(tensor_name)) {
                                if (seen_shards.insert(shard_file).second) {
                                    out_shards.push_back(std::move(shard_file));
                                }
                            }
                            if (p.consume('}')) break;
                            if (!p.consume(',')) {
                                if (err) *err = "Invalid model.safetensors.index.json: expected ',' in weight_map";
                                return false;
                            }
                        }
                    }
                } else {
                    if (!p.skip_value()) {
                        if (err) *err = "Invalid model.safetensors.index.json: failed to skip metadata";
                        return false;
                    }
                }
                if (p.consume('}')) break;
                if (!p.consume(',')) {
                    if (err) *err = "Invalid model.safetensors.index.json: expected ','";
                    return false;
                }
            }
        }
        if (!found_weight_map) {
            if (err) *err = "model.safetensors.index.json missing weight_map";
            return false;
        }
        std::sort(out_shards.begin(), out_shards.end());
        return true;
    }

    bool open_and_index_shard(const std::string& full_path, std::string* err) {
        ShardHandle h;
        h.path = full_path;
#ifdef _WIN32
        h.file_handle = CreateFileA(
            full_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h.file_handle == INVALID_HANDLE_VALUE) {
            if (err) *err = "Failed to open shard: " + full_path;
            return false;
        }
        LARGE_INTEGER fsz;
        if (!GetFileSizeEx(h.file_handle, &fsz) || fsz.QuadPart < 8) {
            CloseHandle(h.file_handle);
            h.file_handle = INVALID_HANDLE_VALUE;
            if (err) *err = "Invalid shard file size: " + full_path;
            return false;
        }
        h.file_size = static_cast<uint64_t>(fsz.QuadPart);
#else
        h.fd = ::open(full_path.c_str(), O_RDONLY);
        if (h.fd < 0) {
            if (err) *err = "Failed to open shard: " + full_path + " (" + std::strerror(errno) + ")";
            return false;
        }
        struct stat st;
        if (::fstat(h.fd, &st) != 0 || st.st_size < 8) {
            ::close(h.fd);
            h.fd = -1;
            if (err) *err = "Invalid shard file size: " + full_path;
            return false;
        }
        h.file_size = static_cast<uint64_t>(st.st_size);
#endif
        int shard_idx = static_cast<int>(shards_.size());
        shards_.push_back(std::move(h));

        uint8_t hdr_len_bytes[8];
        if (!pread_slice(shard_idx, 0, hdr_len_bytes, 8)) {
            if (err) *err = "Failed to read header length from: " + full_path;
            return false;
        }
        uint64_t header_len = 0;
        for (int i = 0; i < 8; ++i) {
            header_len |= static_cast<uint64_t>(hdr_len_bytes[i]) << (8 * i);
        }
        if (header_len == 0 || header_len > (256ULL << 20) || 8ULL + header_len > shards_[static_cast<size_t>(shard_idx)].file_size) {
            if (err) *err = "Corrupt safetensors header length in: " + full_path;
            return false;
        }

        std::string header_json(static_cast<size_t>(header_len), '\0');
        if (!pread_slice(shard_idx, 8, &header_json[0], static_cast<size_t>(header_len))) {
            if (err) *err = "Failed to read safetensors header JSON from: " + full_path;
            return false;
        }

        uint64_t data_base = 8ULL + header_len;
        bool has_any_kept = false;
        bool all_kept_ple = true;
        if (!parse_shard_header(header_json, shard_idx, data_base, shards_[static_cast<size_t>(shard_idx)].file_size,
                                has_any_kept, all_kept_ple, err)) {
            return false;
        }
        shards_[static_cast<size_t>(shard_idx)].is_ple_only = (has_any_kept && all_kept_ple);
        return true;
    }

    bool parse_shard_header(
        const std::string& header_json,
        int shard_idx,
        uint64_t data_base,
        uint64_t file_size,
        bool& has_any_kept,
        bool& all_kept_ple,
        std::string* err) {
        json_detail::Parser p(header_json.data(), header_json.size());
        if (!p.consume('{')) {
            if (err) *err = "Corrupt safetensors header: expected '{'";
            return false;
        }
        if (p.consume('}')) return true;
        for (;;) {
            std::string tensor_name;
            if (!p.parse_string(tensor_name) || !p.consume(':')) {
                if (err) *err = "Corrupt safetensors header: expected tensor key";
                return false;
            }
            if (tensor_name == "__metadata__" || should_skip_tensor(tensor_name)) {
                if (!p.skip_value()) {
                    if (err) *err = "Corrupt safetensors header: failed to skip entry " + tensor_name;
                    return false;
                }
            } else {
                if (!p.consume('{')) {
                    if (err) *err = "Corrupt safetensors tensor metadata for " + tensor_name;
                    return false;
                }
                TensorSlice slice;
                slice.shard_idx = shard_idx;
                uint64_t off_begin = 0, off_end = 0;
                bool got_offsets = false;
                if (!p.consume('}')) {
                    for (;;) {
                        std::string field;
                        if (!p.parse_string(field) || !p.consume(':')) {
                            if (err) *err = "Corrupt safetensors field in " + tensor_name;
                            return false;
                        }
                        if (field == "dtype") {
                            if (!p.parse_string(slice.dtype)) {
                                if (err) *err = "Invalid dtype in " + tensor_name;
                                return false;
                            }
                        } else if (field == "shape") {
                            if (!p.consume('[')) {
                                if (err) *err = "Invalid shape in " + tensor_name;
                                return false;
                            }
                            if (!p.consume(']')) {
                                for (;;) {
                                    int64_t dim = 0;
                                    if (!p.parse_int64(dim)) {
                                        if (err) *err = "Invalid shape dim in " + tensor_name;
                                        return false;
                                    }
                                    slice.shape.push_back(dim);
                                    if (p.consume(']')) break;
                                    if (!p.consume(',')) {
                                        if (err) *err = "Expected ',' in shape of " + tensor_name;
                                        return false;
                                    }
                                }
                            }
                        } else if (field == "data_offsets") {
                            if (!p.consume('[') || !p.parse_uint64(off_begin) || !p.consume(',') ||
                                !p.parse_uint64(off_end) || !p.consume(']')) {
                                if (err) *err = "Invalid data_offsets in " + tensor_name;
                                return false;
                            }
                            got_offsets = true;
                        } else {
                            if (!p.skip_value()) {
                                if (err) *err = "Failed to skip unknown field in " + tensor_name;
                                return false;
                            }
                        }
                        if (p.consume('}')) break;
                        if (!p.consume(',')) {
                            if (err) *err = "Expected ',' in tensor metadata of " + tensor_name;
                            return false;
                        }
                    }
                }
                if (!got_offsets || off_end < off_begin ||
                    data_base + off_end > file_size) {
                    if (err) *err = "Out-of-bounds data_offsets for " + tensor_name;
                    return false;
                }
                slice.file_offset = data_base + off_begin;
                slice.nbytes = off_end - off_begin;
                has_any_kept = true;
                if (!is_ple_ngram_tensor(tensor_name)) {
                    all_kept_ple = false;
                }
                tensors_.emplace(std::move(tensor_name), std::move(slice));
            }
            if (p.consume('}')) break;
            if (!p.consume(',')) {
                if (err) *err = "Corrupt safetensors header: expected ','";
                return false;
            }
        }
        return true;
    }
};

}  // namespace qwen4
}  // namespace orochi
