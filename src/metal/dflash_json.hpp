#pragma once
// dflash_json.hpp — Minimal zero-dependency JSON parser and streaming safetensors
// header/tensor reader for DFlash-2 speculative draft models.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace orochi_metal {

// ============================================================================
// 1. Minimal Zero-Dependency JSON Parser (config.json & safetensors headers)
// ============================================================================
namespace df_json {

struct Value {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool bval = false;
    double nval = 0.0;
    int64_t ival = 0;
    bool is_int = false;
    std::string sval;
    std::vector<Value> aval;
    std::map<std::string, Value> oval;

    bool has(const std::string& k) const {
        return type == Object && oval.find(k) != oval.end();
    }
    const Value* get(const std::string& k) const {
        if (type != Object) return nullptr;
        auto it = oval.find(k);
        return it == oval.end() ? nullptr : &it->second;
    }
    int as_int(int def = 0) const {
        if (type != Number) return def;
        return is_int ? (int)ival : (int)std::llround(nval);
    }
    int64_t as_i64(int64_t def = 0) const {
        if (type != Number) return def;
        return is_int ? ival : (int64_t)std::llround(nval);
    }
    double as_double(double def = 0.0) const {
        return (type == Number) ? nval : def;
    }
    float as_float(float def = 0.0f) const {
        return (type == Number) ? (float)nval : def;
    }
    bool as_bool(bool def = false) const {
        return (type == Bool) ? bval : def;
    }
    std::string as_string(const std::string& def = "") const {
        return (type == String) ? sval : def;
    }
};

struct Parser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_string(std::string& out) {
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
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
                        if (p + 4 > end) return false;
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = *p++;
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(10 + h - 'A');
                            else return false;
                        }
                        if (cp < 0x80u) {
                            out.push_back((char)cp);
                        } else if (cp < 0x800u) {
                            out.push_back((char)(0xC0u | (cp >> 6)));
                            out.push_back((char)(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back((char)(0xE0u | (cp >> 12)));
                            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back((char)(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(Value& v) {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '{') {
            v.type = Value::Object;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                Value child;
                if (!parse_value(child)) return false;
                v.oval.emplace(std::move(k), std::move(child));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.type = Value::Array;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                Value child;
                if (!parse_value(child)) return false;
                v.aval.push_back(std::move(child));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '"') {
            v.type = Value::String;
            return parse_string(v.sval);
        }
        if (c == 't' && p + 4 <= end && std::memcmp(p, "true", 4) == 0) {
            v.type = Value::Bool; v.bval = true; p += 4; return true;
        }
        if (c == 'f' && p + 5 <= end && std::memcmp(p, "false", 5) == 0) {
            v.type = Value::Bool; v.bval = false; p += 5; return true;
        }
        if (c == 'n' && p + 4 <= end && std::memcmp(p, "null", 4) == 0) {
            v.type = Value::Null; p += 4; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = p;
            if (*p == '-') ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            bool flt = false;
            if (p < end && *p == '.') {
                flt = true; ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                flt = true; ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            std::string num(start, (size_t)(p - start));
            v.type = Value::Number;
            v.nval = std::strtod(num.c_str(), nullptr);
            v.is_int = !flt;
            v.ival = flt ? (int64_t)v.nval : std::strtoll(num.c_str(), nullptr, 10);
            return true;
        }
        return false;
    }
};

static inline bool parse(const char* data, size_t len, Value& out) {
    Parser ps{data, data + len};
    return ps.parse_value(out);
}

} // namespace df_json

// ============================================================================
// 2. Scalar FP16 / BF16 Conversion Helpers
// ============================================================================
static inline uint16_t df_f32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline float df_fp16_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return (float)h;
}

static inline float df_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ============================================================================
// 3. Safetensors Index & Streaming F_NOCACHE Reader
// ============================================================================
struct DFSafetensorEntry {
    int file_idx = 0;
    uint64_t data_offset = 0; // absolute byte offset in shard file
    uint64_t byte_len = 0;
    uint8_t dtype = 0;        // 0 = BF16, 1 = F16, 2 = F32
    std::vector<int64_t> shape;
};

struct DFSafetensorsIndex {
    std::vector<std::string> files;
    std::unordered_map<std::string, DFSafetensorEntry> tensors;

    bool open_dir(const std::string& dir) {
        files.clear();
        tensors.clear();
        DIR* d = opendir(dir.c_str());
        if (!d) {
            fprintf(stderr, "[DFLASH2 ERR] Cannot open dir: %s\n", dir.c_str());
            return false;
        }
        std::vector<std::string> names;
        while (struct dirent* ent = readdir(d)) {
            std::string n = ent->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
                names.push_back(n);
            }
        }
        closedir(d);
        std::sort(names.begin(), names.end());
        if (names.empty()) {
            fprintf(stderr, "[DFLASH2 ERR] No .safetensors files in %s\n", dir.c_str());
            return false;
        }
        for (const auto& n : names) {
            std::string path = dir + "/" + n;
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) return false;
            uint64_t hlen = 0;
            if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (64ULL << 20)) {
                std::fclose(f);
                return false;
            }
            std::string hbuf((size_t)hlen, '\0');
            if (std::fread(&hbuf[0], 1, (size_t)hlen, f) != (size_t)hlen) {
                std::fclose(f);
                return false;
            }
            std::fclose(f);

            df_json::Value hdr;
            if (!df_json::parse(hbuf.data(), hbuf.size(), hdr) || hdr.type != df_json::Value::Object) {
                return false;
            }
            int fid = (int)files.size();
            files.push_back(path);
            uint64_t base_off = 8ULL + hlen;

            for (const auto& kv : hdr.oval) {
                if (kv.first == "__metadata__") continue;
                const auto& obj = kv.second;
                if (obj.type != df_json::Value::Object) continue;
                DFSafetensorEntry e;
                e.file_idx = fid;
                std::string dt = obj.get("dtype") ? obj.get("dtype")->as_string() : "";
                if (dt == "BF16") e.dtype = 0;
                else if (dt == "F16") e.dtype = 1;
                else if (dt == "F32") e.dtype = 2;
                else continue;

                const auto* sh = obj.get("shape");
                const auto* offs = obj.get("data_offsets");
                if (!sh || sh->type != df_json::Value::Array ||
                    !offs || offs->type != df_json::Value::Array || offs->aval.size() != 2) {
                    continue;
                }
                for (const auto& s : sh->aval) e.shape.push_back(s.as_i64());
                uint64_t o0 = (uint64_t)offs->aval[0].as_i64();
                uint64_t o1 = (uint64_t)offs->aval[1].as_i64();
                e.data_offset = base_off + o0;
                e.byte_len = (o1 >= o0) ? (o1 - o0) : 0ULL;
                tensors[kv.first] = std::move(e);
            }
        }
        return !tensors.empty();
    }

    const DFSafetensorEntry* find_any(const std::string& name) const {
        if (auto it = tensors.find(name); it != tensors.end()) return &it->second;
        if (auto it = tensors.find("model." + name); it != tensors.end()) return &it->second;
        if (auto it = tensors.find(name + ".weight"); it != tensors.end()) return &it->second;
        if (auto it = tensors.find("model." + name + ".weight"); it != tensors.end()) return &it->second;
        return nullptr;
    }

    static void decode_row_to_f32(const uint8_t* raw, uint8_t dtype, int n, float* dst) {
        if (dtype == 0) { // BF16
            const uint16_t* p = (const uint16_t*)raw;
            for (int i = 0; i < n; ++i) dst[i] = df_bf16_to_f32(p[i]);
        } else if (dtype == 1) { // F16
            const uint16_t* p = (const uint16_t*)raw;
            for (int i = 0; i < n; ++i) dst[i] = df_fp16_to_f32(p[i]);
        } else { // F32
            std::memcpy(dst, raw, (size_t)n * sizeof(float));
        }
    }

    bool read_raw(const DFSafetensorEntry& e, std::vector<uint8_t>& raw, size_t expected_bytes) const {
        raw.resize(expected_bytes);
        FILE* f = std::fopen(files[(size_t)e.file_idx].c_str(), "rb");
        if (!f) return false;
#if defined(F_NOCACHE)
        fcntl(fileno(f), F_NOCACHE, 1);
#endif
        fseeko(f, (off_t)e.data_offset, SEEK_SET);
        size_t nr = std::fread(raw.data(), 1, raw.size(), f);
        std::fclose(f);
        return nr == raw.size();
    }

    bool read_tensor_f32(const std::string& name, std::vector<float>& out) const {
        const auto* e = find_any(name);
        if (!e) return false;
        size_t elem_sz = (e->dtype == 2) ? 4 : 2;
        size_t n_elems = (size_t)(e->byte_len / elem_sz);
        std::vector<uint8_t> raw;
        if (!read_raw(*e, raw, (size_t)e->byte_len)) return false;
        out.resize(n_elems);
        decode_row_to_f32(raw.data(), e->dtype, (int)n_elems, out.data());
        return true;
    }
};

} // namespace orochi_metal
