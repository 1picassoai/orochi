#pragma once
// ollama_api.hpp — Native Ollama /api/*, llama-server /props, and Zero-Leak Model Discovery helpers
#include "chat_format.hpp"
#include "../vk_dense_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

namespace orochi {

struct LocalModelEntry {
    std::string name;
    std::string path;
    uint64_t size_bytes = 0;
};

static inline std::string display_name_for_spec(const std::string& spec) {
    if (spec.empty()) return "orochi-model";
    std::string s = spec;
    while (s.size() > 1 && (s.back() == '/' || s.back() == '\\')) s.pop_back();
    size_t pos = s.find_last_of("/\\");
    std::string base = (pos != std::string::npos) ? s.substr(pos + 1) : s;
    if (base.size() > 5 && base.substr(base.size() - 5) == ".gguf") return base;
    if (s.find("/models/") != std::string::npos) {
        std::string d = s.substr(s.rfind("/models/") + 8);
        size_t us = d.find('_');
        if (us != std::string::npos) d[us] = '/';
        return d;
    }
    return base.empty() ? s : base;
}

static inline std::string default_models_dir_for_spec(const std::string& spec) {
    if (spec.empty()) return "";
    std::error_code ec;
    std::filesystem::path p(spec);
    if (std::filesystem::is_regular_file(p, ec)) {
        return p.has_parent_path() ? p.parent_path().string() : ".";
    }
    if (std::filesystem::is_directory(p, ec)) {
        return p.has_parent_path() ? p.parent_path().string() : "";
    }
    return "";
}

static inline std::vector<LocalModelEntry> discover_local_models(
    const std::string& models_dir, const std::string& active_spec, const std::string& active_name)
{
    std::vector<LocalModelEntry> out;
    auto add_unique = [&](const std::string& name, const std::string& path, uint64_t sz) {
        for (const auto& e : out) {
            if (e.name == name || e.path == path) return;
        }
        out.push_back({name, path, sz});
    };

    // Always list the currently active model first
    uint64_t active_sz = 0;
    {
        std::error_code ec;
        if (!active_spec.empty() && std::filesystem::is_regular_file(active_spec, ec)) {
            active_sz = (uint64_t)std::filesystem::file_size(active_spec, ec);
        }
    }
    add_unique(active_name, active_spec, active_sz);

    if (models_dir.empty()) return out;
    std::error_code ec;
    if (!std::filesystem::is_directory(models_dir, ec)) return out;

    std::vector<LocalModelEntry> found;
    for (const auto& ent : std::filesystem::directory_iterator(models_dir, ec)) {
        if (ec) break;
        std::string p = ent.path().string();
        std::string fn = ent.path().filename().string();
        if (ent.is_regular_file(ec)) {
            if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf") {
                uint64_t sz = (uint64_t)ent.file_size(ec);
                found.push_back({fn, p, sz});
            }
        } else if (ent.is_directory(ec)) {
            if (std::filesystem::is_regular_file(ent.path() / "config.json", ec) &&
                std::filesystem::is_regular_file(ent.path() / "tokenizer.json", ec)) {
                found.push_back({display_name_for_spec(p), p, 0});
            }
        }
    }
    std::sort(found.begin(), found.end(), [](const LocalModelEntry& a, const LocalModelEntry& b) {
        return a.name < b.name;
    });
    for (const auto& e : found) add_unique(e.name, e.path, e.size_bytes);
    return out;
}

static inline void pin_core_lm_tokens(DenseVulkanEngine& eng, const BpeTokenizer& tok) {
    for (const char* eos_tok : {
             "<turn|>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "<|eot|>", "<|end_of_text|>",
             "<\xef\xbd\x9c" "end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c>",
             "<[end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence]>"}) {
        if (int eid = tok.token_to_id(eos_tok); eid >= 0) {
            if (!is_eos(eng.model.cfg, eid)) eng.model.cfg.eos_token_ids.push_back(eid);
        }
    }
    eng.lm_pinned_ids.clear();
    std::vector<uint8_t> seen((size_t)std::max(1, eng.model.cfg.vocab_size), 0);
    auto add_pin = [&](int id) {
        if (id >= 0 && id < eng.model.cfg.vocab_size && !seen[id]) {
            seen[id] = 1;
            eng.lm_pinned_ids.push_back(id);
        }
    };
    auto pin_str = [&](const std::string& s) {
        auto ids = tok.encode(s);
        for (int id : ids) add_pin(id);
        add_pin(tok.token_to_id(s));
    };
    for (int c = 32; c < 127; ++c) {
        std::string s(1, (char)c);
        pin_str(s);
        if (c != 32) pin_str(std::string(" ") + s);
    }
    for (const char* ws : {"\n", "\n\n", "\t", "\r\n", "  ", "    ", "        ", "()", "{}", "[]", "=>", "==", "===", "!==", "&&", "||", "->"}) {
        pin_str(ws);
    }
    for (const char* ctl : {
             "<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|end_of_text|>", "</think>", "<think>", "<channel|>", "<|channel>",
             "<\xef\xbd\x9c" "User" "\xef\xbd\x9c>", "<\xef\xbd\x9c" "Assistant" "\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c>",
             "<[begin" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence]>",
             "<[end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence]>"}) {
        add_pin(tok.token_to_id(ctl));
    }
}

static inline std::string iso8601_utc_now() {
    std::time_t now = std::time(nullptr);
    std::tm g{};
#ifdef _WIN32
    gmtime_s(&g, &now);
#else
    gmtime_r(&now, &g);
#endif
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  g.tm_year + 1900, g.tm_mon + 1, g.tm_mday, g.tm_hour, g.tm_min, g.tm_sec);
    return std::string(buf);
}

static inline std::string extract_json_string_field(const std::string& body, const std::string& key) {
    std::string needle = "\"" + key + "\"";
    size_t p = body.find(needle);
    if (p == std::string::npos) return "";
    size_t col = body.find(':', p + needle.size());
    if (col == std::string::npos) return "";
    size_t q = body.find('"', col + 1);
    if (q == std::string::npos) return "";
    std::string out;
    BpeTokenizer::parse_json_str(body, q, out);
    return out;
}

static inline void parse_ollama_options(const std::string& body, int default_max_tok, double default_temp,
                                        int& out_max_tok, double& out_temp) {
    out_max_tok = ModelConfig::get_int(body, "max_tokens",
                  ModelConfig::get_int(body, "num_predict", default_max_tok));
    if (out_max_tok <= 0) out_max_tok = default_max_tok;
    out_temp = ModelConfig::get_double(body, "temperature", default_temp);
}

static inline std::string ollama_version_json() {
    return "{\"version\":\"0.3.4-orochi\"}";
}

static inline std::string ollama_tags_json(const std::vector<LocalModelEntry>& models,
                                           const std::string& active_name,
                                           const DenseVulkanEngine& eng) {
    std::ostringstream os;
    std::string ts = iso8601_utc_now();
    std::string fam = eng.model.cfg.model_type.empty() ? "llama" : eng.model.cfg.model_type;
    os << "{\"models\":[";
    for (size_t i = 0; i < models.size(); ++i) {
        const auto& m = models[i];
        uint64_t sz = m.size_bytes;
        if (sz == 0 && m.name == active_name) sz = (uint64_t)(eng.vram_used_gib * 1073741824.0);
        if (i > 0) os << ",";
        os << "{\"name\":\"" << json_escape(m.name) << "\","
           << "\"model\":\"" << json_escape(m.name) << "\","
           << "\"modified_at\":\"" << ts << "\","
           << "\"size\":" << sz << ","
           << "\"digest\":\"orochi-s4\","
           << "\"details\":{\"parent_model\":\"\",\"format\":\"gguf\",\"family\":\"" << json_escape(fam)
           << "\",\"families\":[\"" << json_escape(fam) << "\"],\"parameter_size\":\"\",\"quantization_level\":\"Q4_S4\"}}";
    }
    os << "]}";
    return os.str();
}

static inline std::string ollama_ps_json(const std::string& active_name, const DenseVulkanEngine& eng) {
    uint64_t vram_b = (uint64_t)(eng.vram_used_gib * 1073741824.0);
    std::string fam = eng.model.cfg.model_type.empty() ? "llama" : eng.model.cfg.model_type;
    std::ostringstream os;
    os << "{\"models\":[{\"name\":\"" << json_escape(active_name) << "\","
       << "\"model\":\"" << json_escape(active_name) << "\","
       << "\"size\":" << vram_b << ","
       << "\"size_vram\":" << vram_b << ","
       << "\"digest\":\"orochi-s4\","
       << "\"details\":{\"format\":\"gguf\",\"family\":\"" << json_escape(fam)
       << "\",\"quantization_level\":\"Q4_S4\"},"
       << "\"expires_at\":\"2099-01-01T00:00:00Z\"}]}";
    return os.str();
}

static inline std::string ollama_show_json(const std::string& active_name, const DenseVulkanEngine& eng) {
    const auto& C = eng.model.cfg;
    std::string fam = C.model_type.empty() ? "llama" : C.model_type;
    std::ostringstream os;
    os << "{\"modelfile\":\"FROM " << json_escape(active_name) << "\","
       << "\"parameters\":\"num_ctx " << eng.max_ctx << "\","
       << "\"template\":\"{{ .Prompt }}\","
       << "\"details\":{\"format\":\"gguf\",\"family\":\"" << json_escape(fam)
       << "\",\"families\":[\"" << json_escape(fam) << "\"],\"quantization_level\":\"Q4_S4\"},"
       << "\"model_info\":{"
       << "\"general.architecture\":\"" << json_escape(fam) << "\","
       << "\"" << json_escape(fam) << ".context_length\":" << eng.max_ctx << ","
       << "\"" << json_escape(fam) << ".embedding_length\":" << C.hidden_size << ","
       << "\"" << json_escape(fam) << ".block_count\":" << C.num_hidden_layers << ","
       << "\"" << json_escape(fam) << ".attention.head_count\":" << C.num_attention_heads << ","
       << "\"" << json_escape(fam) << ".attention.head_count_kv\":" << C.num_key_value_heads
       << "}}";
    return os.str();
}

static inline std::string llama_props_json(const std::string& active_name, const DenseVulkanEngine& eng) {
    std::ostringstream os;
    os << "{\"default_generation_settings\":{\"n_ctx\":" << eng.max_ctx
       << ",\"n_predict\":-1,\"temperature\":" << eng.samp_temp << "},"
       << "\"total_slots\":1,"
       << "\"model_path\":\"" << json_escape(active_name) << "\","
       << "\"orochi_version\":\"0.3.4\","
       << "\"gpu\":\"" << json_escape(eng.gpu_name) << "\","
       << "\"vram_gib\":" << eng.vram_used_gib << ","
       << "\"dp4a\":" << (eng.has_dp4a ? "true" : "false") << ","
       << "\"prefill_b\":" << eng.prefill_batch_size() << ","
       << "\"spec\":" << (eng.spec_enabled() ? "true" : "false") << "}";
    return os.str();
}

static inline std::string ollama_chat_chunk_json(
    const std::string& model_name, const std::string& piece, bool done,
    size_t prompt_toks = 0, int gen_toks = 0, uint64_t pf_ns = 0, uint64_t eval_ns = 0)
{
    std::ostringstream os;
    os << "{\"model\":\"" << json_escape(model_name) << "\","
       << "\"created_at\":\"" << iso8601_utc_now() << "\","
       << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(piece) << "\"},"
       << "\"done\":" << (done ? "true" : "false");
    if (done) {
        os << ",\"done_reason\":\"stop\""
           << ",\"total_duration\":" << (pf_ns + eval_ns)
           << ",\"load_duration\":0"
           << ",\"prompt_eval_count\":" << prompt_toks
           << ",\"prompt_eval_duration\":" << pf_ns
           << ",\"eval_count\":" << gen_toks
           << ",\"eval_duration\":" << eval_ns;
    }
    os << "}\n";
    return os.str();
}

static inline std::string ollama_generate_chunk_json(
    const std::string& model_name, const std::string& piece, bool done,
    size_t prompt_toks = 0, int gen_toks = 0, uint64_t pf_ns = 0, uint64_t eval_ns = 0)
{
    std::ostringstream os;
    os << "{\"model\":\"" << json_escape(model_name) << "\","
       << "\"created_at\":\"" << iso8601_utc_now() << "\","
       << "\"response\":\"" << json_escape(piece) << "\","
       << "\"done\":" << (done ? "true" : "false");
    if (done) {
        os << ",\"done_reason\":\"stop\""
           << ",\"total_duration\":" << (pf_ns + eval_ns)
           << ",\"load_duration\":0"
           << ",\"prompt_eval_count\":" << prompt_toks
           << ",\"prompt_eval_duration\":" << pf_ns
           << ",\"eval_count\":" << gen_toks
           << ",\"eval_duration\":" << eval_ns;
    }
    os << "}\n";
    return os.str();
}

} // namespace orochi
