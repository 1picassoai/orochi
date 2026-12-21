#pragma once
// kv_brain.hpp — OROCHI Persistent Repo Brains (.orokv) binary format, repo scanner, and manifest helpers
#include "../bpe_tokenizer.hpp"
#include "../model_config.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace orochi {

static constexpr char OROKV_MAGIC[8] = {'O', 'R', 'O', 'K', 'V', '0', '0', '1'};
static constexpr uint32_t OROKV_VERSION = 1u;

static constexpr uint32_t OROKV_FLAG_DELTANET = 1u << 0;

struct OroKvHeader {
    char     magic[8];
    uint32_t version;
    uint32_t flags;

    // Exact model architecture fingerprint (prevents cross-model corruption)
    uint32_t num_hidden_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t sliding_window;
    uint32_t n_lin_layers;
    uint32_t lin_nv;
    uint32_t lin_kd;
    uint32_t lin_conv;
    uint64_t arch_hash;

    // Payload sizes
    uint32_t n_tokens;
    uint32_t n_kv_layers;
    uint64_t state_bytes;
    uint64_t conv_bytes;
    uint64_t manifest_bytes;
    uint64_t reserved[2];
};

struct OroKvLayerDesc {
    uint32_t layer_idx;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t s4_stride;
    uint32_t n_slots;
    uint32_t is_sliding;
};

struct BrainFileEntry {
    std::string path;
    uint64_t bytes = 0;
    uint32_t tok_start = 0;
    uint32_t tok_count = 0;
};

struct PackedRepoResult {
    std::string repo_name;
    std::string system_text;
    std::vector<BrainFileEntry> files;
    uint64_t total_bytes = 0;
    int skipped_files = 0;
    int truncated_files = 0;
};

struct BrainListEntry {
    std::string name;
    std::string path;
    uint64_t size_bytes = 0;
    uint32_t n_tokens = 0;
    uint64_t arch_hash = 0;
};

static inline uint64_t compute_model_arch_hash(const ModelConfig& C) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix((uint64_t)C.num_hidden_layers);
    mix((uint64_t)C.hidden_size);
    mix((uint64_t)C.intermediate_size);
    mix((uint64_t)C.num_attention_heads);
    mix((uint64_t)C.num_key_value_heads);
    mix((uint64_t)C.head_dim);
    mix((uint64_t)C.vocab_size);
    mix((uint64_t)C.sliding_window);
    mix((uint64_t)(C.has_deltanet ? 1 : 0));
    mix((uint64_t)C.n_lin_layers);
    mix((uint64_t)C.lin_nv);
    mix((uint64_t)C.lin_kd);
    mix((uint64_t)C.lin_conv);
    for (int li = 0; li < C.num_hidden_layers; ++li) {
        uint64_t lf = ((uint64_t)(C.is_linear_layer(li) ? 1 : 0))
                    | ((uint64_t)(C.is_sliding_layer(li) ? 2 : 0))
                    | ((uint64_t)C.layer_n_kv(li) << 4)
                    | ((uint64_t)C.layer_head_dim(li) << 16)
                    | ((uint64_t)C.layer_rot_dim(li) << 32);
        mix(lf);
    }
    return h;
}

static inline std::string brain_json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", c);
            o += b;
        } else {
            o.push_back((char)c);
        }
    }
    return o;
}

static inline std::string build_brain_manifest_json(const std::string& repo_name,
                                                    const std::string& model_name,
                                                    uint32_t total_tokens,
                                                    const std::vector<BrainFileEntry>& files,
                                                    uint64_t total_bytes) {
    std::ostringstream os;
    os << "{\"name\":\"" << brain_json_escape(repo_name) << "\""
       << ",\"model\":\"" << brain_json_escape(model_name) << "\""
       << ",\"total_tokens\":" << total_tokens
       << ",\"total_files\":" << files.size()
       << ",\"total_bytes\":" << total_bytes
       << ",\"files\":[";
    for (size_t i = 0; i < files.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"path\":\"" << brain_json_escape(files[i].path) << "\""
           << ",\"bytes\":" << files[i].bytes
           << ",\"tok_start\":" << files[i].tok_start
           << ",\"tok_count\":" << files[i].tok_count << "}";
    }
    os << "]}";
    return os.str();
}

static inline bool brain_should_skip_dir(const std::string& name) {
    if (name.empty()) return true;
    if (name == "." || name == "..") return true;
    if (name[0] == '.') return true; // .git, .hg, .cache, .venv, .vscode, etc.
    static const char* SKIP_DIRS[] = {
        "node_modules", "build", "dist", "out", "target", "venv", "env",
        "__pycache__", "vendor", "third_party", "binaries", "bin", "obj",
        "coverage", "tmp", "temp", "logs"
    };
    for (const char* d : SKIP_DIRS) {
        if (name == d) return true;
    }
    if (name.rfind("release-", 0) == 0) return true;
    return false;
}

static inline bool brain_should_skip_file(const std::filesystem::path& p) {
    std::string fname = p.filename().string();
    if (fname.empty() || fname[0] == '.') return true;
    if (fname == "package-lock.json" || fname == "yarn.lock" ||
        fname == "pnpm-lock.yaml" || fname == "Cargo.lock" ||
        fname == "poetry.lock" || fname == "go.sum" ||
        fname == "spv_embed.hpp" || fname == "spv_embed.h") {
        return true;
    }
    std::string ext = p.extension().string();
    for (char& c : ext) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    static const char* SKIP_EXTS[] = {
        ".gguf", ".safetensors", ".orokv", ".bin", ".pt", ".pth", ".onnx",
        ".spv", ".o", ".obj", ".a", ".lib", ".so", ".dylib", ".dll", ".exe",
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".svg",
        ".pdf", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar",
        ".woff", ".woff2", ".ttf", ".otf", ".eot",
        ".mp4", ".mov", ".avi", ".mkv", ".mp3", ".wav", ".flac", ".ogg",
        ".pyc", ".pyo", ".class", ".jar", ".wasm", ".lock", ".min.js", ".map"
    };
    for (const char* e : SKIP_EXTS) {
        if (ext == e) return true;
    }
    if (fname.size() > 7 && fname.compare(fname.size() - 7, 7, ".min.js") == 0) return true;
    if (fname.size() > 8 && fname.compare(fname.size() - 8, 8, ".min.css") == 0) return true;
    return false;
}

static inline bool brain_is_binary_content(const std::string& data) {
    size_t n = std::min<size_t>(data.size(), 4096);
    size_t ctrl = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)data[i];
        if (c == 0) return true;
        if (c < 0x09 || (c > 0x0D && c < 0x20)) ctrl++;
    }
    return n > 0 && (ctrl * 10 > n);
}

static inline PackedRepoResult scan_repo_for_brain(const std::string& root_path,
                                                   const BpeTokenizer& tok,
                                                   uint32_t max_brain_tokens,
                                                   size_t max_file_bytes = 512ULL * 1024ULL) {
    namespace fs = std::filesystem;
    PackedRepoResult res;
    std::error_code ec;
    fs::path root = fs::weakly_canonical(fs::path(root_path), ec);
    if (ec) root = fs::path(root_path);
    res.repo_name = root.filename().string();
    if (res.repo_name.empty()) res.repo_name = root.parent_path().filename().string();
    if (res.repo_name.empty()) res.repo_name = "repo";

    std::vector<std::pair<std::string, fs::path>> candidates;
    if (fs::is_regular_file(root, ec)) {
        candidates.push_back({root.filename().string(), root});
    } else if (fs::is_directory(root, ec)) {
        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
        fs::recursive_directory_iterator end;
        while (!ec && it != end) {
            const fs::path p = it->path();
            if (it->is_directory(ec)) {
                if (brain_should_skip_dir(p.filename().string())) {
                    it.disable_recursion_pending();
                }
            } else if (it->is_regular_file(ec)) {
                if (!brain_should_skip_file(p)) {
                    std::string rel = fs::relative(p, root, ec).generic_string();
                    if (!ec && !rel.empty()) candidates.push_back({rel, p});
                } else {
                    res.skipped_files++;
                }
            }
            it.increment(ec);
        }
    }
    auto file_priority = [](const std::string& rel) -> int {
        // Tier 0: build files & primary README
        if (rel == "Makefile" || rel == "CMakeLists.txt" || rel == "package.json" ||
            rel == "Cargo.toml" || rel == "pyproject.toml" || rel == "README.md") return 0;
        // Tier 1: core source & shaders
        if (rel.rfind("src/", 0) == 0 || rel.rfind("include/", 0) == 0 ||
            rel.rfind("lib/", 0) == 0 || rel.rfind("shaders/", 0) == 0 ||
            rel.rfind("core/", 0) == 0 || rel.rfind("pkg/", 0) == 0 ||
            rel.rfind("app/", 0) == 0) return 1;
        // Tier 2: other code/scripts
        if (rel.rfind("scripts/", 0) == 0 || rel.rfind("tests/", 0) == 0 || rel.rfind("test/", 0) == 0) return 2;
        // Tier 3: translated READMEs / docs / web assets last
        if (rel.rfind("docs/", 0) == 0 || rel.rfind("README_", 0) == 0) return 4;
        return 3;
    };
    std::sort(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
        int pa = file_priority(a.first), pb = file_priority(b.first);
        if (pa != pb) return pa < pb;
        return a.first < b.first;
    });

    std::string header_txt =
        "You have the repository \"" + res.repo_name + "\" loaded directly in your active memory.\n"
        "Answer questions accurately using exact file paths, function/class names, constants, and logic from these files.\n"
        "If something is not present in the loaded files, say so plainly.\n\n";

    uint32_t cur_toks = (uint32_t)tok.encode(header_txt).size();
    std::string body;
    body.reserve(1024 * 1024);
    body += header_txt;

    for (const auto& [rel, full] : candidates) {
        uint64_t fsz = (uint64_t)fs::file_size(full, ec);
        if (ec || fsz == 0 || fsz > max_file_bytes) {
            res.skipped_files++;
            continue;
        }
        // Fast O(1) lower-bound skip before running BPE when clearly over remaining token budget
        if (cur_toks >= max_brain_tokens || (fsz / 6ULL) > (uint64_t)(max_brain_tokens - cur_toks)) {
            res.truncated_files++;
            continue;
        }
        std::ifstream ifs(full, std::ios::binary);
        if (!ifs) { res.skipped_files++; continue; }
        std::string content((size_t)fsz, '\0');
        ifs.read(&content[0], (std::streamsize)fsz);
        content.resize((size_t)ifs.gcount());
        if (content.empty() || brain_is_binary_content(content)) {
            res.skipped_files++;
            continue;
        }
        std::string chunk = "=== FILE: " + rel + " ===\n" + content;
        if (!chunk.empty() && chunk.back() != '\n') chunk.push_back('\n');
        chunk += "\n";

        uint32_t chunk_toks = (uint32_t)tok.encode(chunk).size();
        if (cur_toks + chunk_toks > max_brain_tokens) {
            res.truncated_files++;
            continue;
        }
        BrainFileEntry fe;
        fe.path = rel;
        fe.bytes = (uint64_t)content.size();
        fe.tok_start = cur_toks;
        fe.tok_count = chunk_toks;
        res.files.push_back(std::move(fe));
        res.total_bytes += (uint64_t)content.size();
        body += chunk;
        cur_toks += chunk_toks;
    }

    res.system_text = std::move(body);
    return res;
}

static inline bool read_orokv_header_quick(const std::string& path, OroKvHeader& hdr) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    size_t nr = std::fread(&hdr, 1, sizeof(OroKvHeader), f);
    std::fclose(f);
    if (nr != sizeof(OroKvHeader)) return false;
    if (std::memcmp(hdr.magic, OROKV_MAGIC, 8) != 0 || hdr.version != OROKV_VERSION) return false;
    return true;
}

static inline std::vector<BrainListEntry> discover_local_brains(const std::string& brains_dir,
                                                                const std::string& active_brain_path = "") {
    namespace fs = std::filesystem;
    std::vector<BrainListEntry> out;
    auto add_file = [&](const fs::path& p) {
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) return;
        std::string ext = p.extension().string();
        for (char& c : ext) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        if (ext != ".orokv") return;
        std::string abs_p = fs::weakly_canonical(p, ec).string();
        if (ec) abs_p = p.string();
        for (const auto& e : out) if (e.path == abs_p) return;
        OroKvHeader hdr{};
        if (!read_orokv_header_quick(abs_p, hdr)) return;
        BrainListEntry e;
        e.name = p.filename().string();
        e.path = abs_p;
        e.size_bytes = (uint64_t)fs::file_size(p, ec);
        e.n_tokens = hdr.n_tokens;
        e.arch_hash = hdr.arch_hash;
        out.push_back(std::move(e));
    };

    if (!active_brain_path.empty()) add_file(fs::path(active_brain_path));

    auto scan_dir = [&](const std::string& d) {
        if (d.empty()) return;
        std::error_code ec;
        if (!fs::is_directory(d, ec)) return;
        for (const auto& entry : fs::directory_iterator(d, ec)) {
            if (!ec) add_file(entry.path());
        }
    };
    scan_dir(brains_dir);
    if (!active_brain_path.empty()) {
        fs::path parent = fs::path(active_brain_path).parent_path();
        if (!parent.empty()) scan_dir(parent.string());
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    return out;
}

} // namespace orochi
