#pragma once
// cpu_spec_drafter_factory.hpp — GoF Factory for Speculative Drafters (OROCHI-CPU)
//
// Probes artifact binary headers (4-byte magic + GGUF KV/tensor metadata) with ZERO
// filename heuristics, instantiates the matching `ISpecDrafter` concrete strategy
// (`UniversalSpecHeadDrafter`, `ExternalModelDrafter`, or `NgramSpecDrafter`), and
// automatically configures `target.set_aux_hidden_layers(drafter->required_trunk_taps())`.
//
// Level 8 header: depends only on Level 0-7 headers, pure C++17, -fno-rtti compliant.

#include "cpu_dflash_drafter.hpp"
#include "cpu_external_drafter.hpp"
#include "cpu_moe_engine.hpp"
#include "cpu_ngram_drafter.hpp"
#include "cpu_runtime_config.hpp"
#include "cpu_spec_drafter.hpp"
#include "cpu_spec_head_drafter.hpp"
#include "cpu_vocab_shortlist.hpp"
#include "os_io_compat.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace orochi::cpu_moe {

enum class SpecArtifactKind : uint8_t {
    None              = 0,
    SpecHeadGguf      = 1, // 1-tap MTP or 3-tap EAGLE-3 spec head in GGUF v2/v3
    SpecHeadOmtp      = 2, // Native `.omtp` v1 binary spec head
    ExternalModelGguf = 3, // Full external transformer draft model in GGUF v2/v3
    DFlashGguf        = 4, // DFlash2 parallel block-diffusion drafter GGUF (`general.architecture == "dflash"`)
};

class SpecDrafterFactory {
public:
    // Inspects file header magic ("OMTP" vs "GGUF") + GGUF KV/tensor names (ZERO filename heuristics!)
    static SpecArtifactKind probe_artifact(const std::string& path) {
        if (path.empty()) return SpecArtifactKind::None;

        const int fd = orochi::os_io::open_ro(path.c_str());
        if (fd < 0) return SpecArtifactKind::None;
        uint64_t fsz64 = 0;
        if (!orochi::os_io::fstat_size(fd, fsz64) || fsz64 < 24ULL) {
            orochi::os_io::close_fd(fd);
            return SpecArtifactKind::None;
        }
        const size_t fsz = static_cast<size_t>(fsz64);
        const uint8_t* mp = orochi::os_io::mmap_ro(fd, fsz);
        if (!mp) {
            orochi::os_io::close_fd(fd);
            return SpecArtifactKind::None;
        }

        SpecArtifactKind result = SpecArtifactKind::None;
        if (std::memcmp(mp, OMTP_MAGIC, 4) == 0) {
            result = SpecArtifactKind::SpecHeadOmtp;
        } else if (std::memcmp(mp, "GGUF", 4) == 0) {
            result = probe_gguf_mmap(mp, fsz64);
        }

        orochi::os_io::munmap_ro(mp, fsz);
        orochi::os_io::close_fd(fd);
        return result;
    }

    // True when `target` already mmaps an embedded trailing NextN/MTP block (`blk.{n_layer}.nextn.eh_proj.weight`).
    static bool has_embedded_spec_head(const CpuMoeEngine& target) {
        if (!target.is_loaded() || target.trailing_block_count() <= 0) return false;
        const std::string key = "blk." + std::to_string(target.config().n_layer) + ".nextn.eh_proj.weight";
        return target.has_gguf_tensor(key);
    }

    // True when `path` refers to the same GGUF file, shard, or model directory already mmapped by `target`.
    static bool matches_trunk_path(const CpuMoeEngine& target, const std::string& path) {
        if (path.empty()) return false;
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path p(path);
        for (const auto& sp : target.shard_paths()) {
            if (sp == path) return true;
            if (fs::equivalent(p, fs::path(sp), ec) && !ec) return true;
            ec.clear();
            if (fs::is_directory(p, ec) && !ec) {
                if (fs::equivalent(p, fs::path(sp).parent_path(), ec) && !ec) return true;
            }
            ec.clear();
        }
        return false;
    }

    // Scans the target model's directory for a companion DFlash2 GGUF (`*dflash*.gguf` checked first
    // so multi-GB trunk shards are never opened unnecessarily, then verified via binary header probe).
    static std::string discover_dflash_in_model_dir(const CpuMoeEngine& target) {
        if (!target.is_loaded() || target.shard_paths().empty()) return {};
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path dir = fs::path(target.shard_paths()[0]).parent_path();
        if (dir.empty() || !fs::is_directory(dir, ec)) return {};

        std::vector<std::string> dflash_named;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string fn = entry.path().filename().string();
            if (fn.size() <= 5 || fn.substr(fn.size() - 5) != ".gguf") continue;
            std::string low = fn;
            for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (low.find("dflash") != std::string::npos) {
                dflash_named.push_back(entry.path().string());
            }
        }
        std::sort(dflash_named.begin(), dflash_named.end());
        for (const auto& cand : dflash_named) {
            if (CpuDFlashDrafter::is_dflash_gguf(cand)) return cand;
        }
        return {};
    }

    // Instantiates the right ISpecDrafter concrete strategy and wires trunk tap spec automatically.
    // Auto-attaches companion DFlash2 GGUF on `qwen4exp`, or embedded trailing `blk.{n_layer}.nextn.*`
    // spec head directly from the already-mmapped trunk GGUF (zero extra file/RAM!) when
    // `draft_artifact_path` is empty or matches the trunk path.
    // Falls back gracefully to NgramSpecDrafter on load/compatibility failure.
    static std::unique_ptr<ISpecDrafter> create(
        CpuMoeEngine& target,
        const ActiveVocabShortlist* shortlist,
        const std::string& draft_artifact_path,
        const CpuRuntimeConfig& cfg,
        std::string* out_active_draft_path = nullptr) {
        if (out_active_draft_path) out_active_draft_path->clear();
        target.set_aux_hidden_layers({});

        auto attach_dflash = [&](const std::string& df_path, bool auto_discovered) -> std::unique_ptr<ISpecDrafter> {
            auto d = std::make_unique<CpuDFlashDrafter>(&target);
            std::string err;
            if (d->load(df_path, &err)) {
                target.set_aux_hidden_layers(d->required_trunk_taps());
                if (out_active_draft_path) *out_active_draft_path = df_path;
                const std::string fn = std::filesystem::path(df_path).filename().string();
                std::printf("[OROCHI-CPU SPEC] %s DFlash2 drafter: %s (%dL H=%d block=%d K=%d, %.1f MiB mmap, shared embd+lm_head)\n",
                            auto_discovered ? "Auto-attached" : "Attached",
                            fn.empty() ? df_path.c_str() : fn.c_str(),
                            d->config().n_layer,
                            d->config().n_embd,
                            d->config().block_size,
                            d->max_k_cap(),
                            static_cast<double>(d->file_bytes()) / (1024.0 * 1024.0));
                return d;
            }
            std::fprintf(stderr, "[OROCHI-CPU SPEC WARN] Failed loading DFlash2 drafter %s (%s) — falling back to N-gram\n",
                         df_path.c_str(), err.c_str());
            return nullptr;
        };

        const std::string& resolved = draft_artifact_path;

        // 1. Explicit DFlash2 GGUF (`--dflash` / `--draft`)
        if (!resolved.empty() && CpuDFlashDrafter::is_dflash_gguf(resolved)) {
            if (auto df = attach_dflash(resolved, false)) return df;
            return std::make_unique<NgramSpecDrafter>();
        }

        // 2. Auto-discover companion DFlash2 GGUF in the model's directory for `qwen4exp` (`--spec auto`)
        if (resolved.empty() && target.is_loaded() && target.config().profile.is_qwen4_exp) {
            const std::string auto_df = discover_dflash_in_model_dir(target);
            if (!auto_df.empty()) {
                if (auto df = attach_dflash(auto_df, true)) return df;
            }
        }

        if ((resolved.empty() || matches_trunk_path(target, resolved)) && has_embedded_spec_head(target)) {
            auto head = std::make_unique<UniversalSpecHeadDrafter>();
            const int n_threads = std::max(1, target.pool.n_threads > 0 ? target.pool.n_threads : cfg.n_threads);
            const int max_ctx   = target.is_loaded() ? target.max_context() : cfg.max_ctx;
            if (head->load_embedded(target, max_ctx, n_threads, cfg.spec_head_pack_policy, &target.pool, 0, cfg.numa_local.c_str())) {
                int k_cap = cfg.spec_head_max_k;
                if (head->config().default_speculative_tokens > 0 && k_cap <= 0) {
                    k_cap = head->config().default_speculative_tokens;
                }
                head->bind_trunk(&target, shortlist, cfg.spec_use_shortlist, std::clamp(k_cap, 1, 8));
                target.set_aux_hidden_layers(head->required_trunk_taps());
                if (out_active_draft_path) {
                    *out_active_draft_path = !resolved.empty()
                        ? resolved
                        : (target.shard_paths().empty() ? std::string("embedded") : target.shard_paths()[0]);
                }
                std::printf("[OROCHI-CPU SPEC] Attached embedded %s spec head from trunk blk.%d.nextn "
                            "(H=%d, E=%d top-%d, own_lm=%s, active=%.2f MB/step, 0 extra mmap)\n",
                            head->mode_name(),
                            target.config().n_layer,
                            head->config().n_embd,
                            head->config().n_expert,
                            head->config().n_expert_used,
                            head->has_own_lm_head() ? "yes" : "shared",
                            static_cast<double>(head->active_step_bytes()) / (1024.0 * 1024.0));
                return head;
            }
            std::fprintf(stderr, "[OROCHI-CPU SPEC WARN] Failed attaching embedded blk.%d.nextn spec head — falling back to N-gram\n",
                         target.config().n_layer);
            return std::make_unique<NgramSpecDrafter>();
        }

        if (resolved.empty()) {
            return std::make_unique<NgramSpecDrafter>();
        }

        const SpecArtifactKind kind = probe_artifact(resolved);
        if (kind == SpecArtifactKind::SpecHeadGguf || kind == SpecArtifactKind::SpecHeadOmtp) {
            auto head = std::make_unique<UniversalSpecHeadDrafter>();
            const int n_threads = std::max(1, target.pool.n_threads > 0 ? target.pool.n_threads : cfg.n_threads);
            const int max_ctx   = target.is_loaded() ? target.max_context() : cfg.max_ctx;
            if (head->load(resolved, max_ctx, n_threads, cfg.spec_head_pack_policy, &target.pool, cfg.numa_local.c_str())) {
                bool compat = true;
                if (head->config().n_embd != target.config().n_embd) {
                    std::fprintf(stderr,
                                 "[OROCHI-CPU SPEC WARN] Spec head H=%d != target H=%d (falling back to N-gram)\n",
                                 head->config().n_embd, target.config().n_embd);
                    compat = false;
                }
                for (int lid : head->config().aux_layer_ids) {
                    if (lid < 0 || lid >= target.config().n_layer) {
                        std::fprintf(stderr,
                                     "[OROCHI-CPU SPEC WARN] Spec head aux_layer_id=%d out of range [0..%d) (falling back to N-gram)\n",
                                     lid, target.config().n_layer);
                        compat = false;
                        break;
                    }
                }
                if (compat) {
                    int k_cap = cfg.spec_head_max_k;
                    if (head->config().default_speculative_tokens > 0 && k_cap <= 0) {
                        k_cap = head->config().default_speculative_tokens;
                    }
                    head->bind_trunk(&target, shortlist, cfg.spec_use_shortlist, std::clamp(k_cap, 1, 8));
                    target.set_aux_hidden_layers(head->required_trunk_taps());
                    if (out_active_draft_path) *out_active_draft_path = resolved;
                    std::printf("[OROCHI-CPU SPEC] Attached %s spec head: %s (H=%d, taps=%zu, own_lm=%s, active=%.2f MB/step)\n",
                                head->mode_name(),
                                head->config().model_name.empty() ? resolved.c_str() : head->config().model_name.c_str(),
                                head->config().n_embd,
                                head->config().aux_layer_ids.size(),
                                head->has_own_lm_head() ? "yes" : "shared",
                                static_cast<double>(head->active_step_bytes()) / (1024.0 * 1024.0));
                    return head;
                }
            } else {
                std::fprintf(stderr, "[OROCHI-CPU SPEC WARN] Failed loading spec head %s — falling back to N-gram\n",
                             resolved.c_str());
            }
            return std::make_unique<NgramSpecDrafter>();
        }

        if (kind == SpecArtifactKind::ExternalModelGguf) {
            auto ext = std::make_unique<ExternalModelDrafter>();
            if (ext->load(target, resolved, cfg)) {
                if (out_active_draft_path) *out_active_draft_path = resolved;
                std::printf("[OROCHI-CPU SPEC] Attached external draft model: %s (%s, K_base=%d, dynamic_k=%s)\n",
                            ext->model_name().c_str(), ext->arch_name().c_str(),
                            cfg.draft_k, cfg.spec_tuning.dynamic_k ? "ON" : "OFF");
                return ext;
            }
            std::fprintf(stderr, "[OROCHI-CPU SPEC WARN] Failed loading draft model %s — falling back to N-gram\n",
                         resolved.c_str());
            return std::make_unique<NgramSpecDrafter>();
        }

        std::fprintf(stderr, "[OROCHI-CPU SPEC WARN] Unrecognized draft artifact %s — falling back to N-gram\n",
                     resolved.c_str());
        return std::make_unique<NgramSpecDrafter>();
    }

private:
    static SpecArtifactKind probe_gguf_mmap(const uint8_t* mp, uint64_t fsz64) {
        uint64_t pos = 4;
        bool ok = true;
        auto rd = [&](void* dst, size_t n) {
            if (!ok || n > fsz64 - pos) { ok = false; return; }
            if (n > 0) std::memcpy(dst, mp + pos, n);
            pos += n;
        };
        auto skip = [&](uint64_t n) {
            if (!ok || n > fsz64 - pos) { ok = false; return; }
            pos += n;
        };
        uint32_t ver = 0;
        uint64_t n_tens = 0, n_kv = 0;
        rd(&ver, 4); rd(&n_tens, 8); rd(&n_kv, 8);
        if (!ok || (ver != 2u && ver != 3u)) return SpecArtifactKind::None;

        auto rd_str = [&]() -> std::string {
            uint64_t n = 0;
            rd(&n, 8);
            if (!ok || n > (64ULL << 20) || n > fsz64 - pos) { ok = false; return {}; }
            std::string s(reinterpret_cast<const char*>(mp + pos), static_cast<size_t>(n));
            pos += n;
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
            const size_t sz = scalar_sz(t);
            if (sz > 0) { skip(sz); return; }
            if (t == 8) { uint64_t n = 0; rd(&n, 8); skip(n); return; }
            if (t == 9) {
                uint32_t et = 0; uint64_t ln = 0;
                rd(&et, 4); rd(&ln, 8);
                if (!ok) return;
                const size_t esz = scalar_sz(et);
                if (esz > 0) {
                    if (ln > (fsz64 - pos) / esz) { ok = false; return; }
                    skip(ln * esz);
                } else {
                    for (uint64_t i = 0; i < ln && ok; ++i) skip_val(et);
                }
                return;
            }
            ok = false;
        };
        auto ends_with = [](const std::string& s, const char* suf) -> bool {
            const size_t sl = std::strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };

        std::string arch;
        bool has_spec_head_kv = false;
        bool has_mtp_layers_kv = false;

        for (uint64_t i = 0; i < n_kv && ok; ++i) {
            std::string k = rd_str();
            uint32_t vt = 0;
            rd(&vt, 4);
            if (!ok) break;
            if (k == "general.architecture" && vt == 8) {
                arch = rd_str();
            } else {
                if (k.rfind("spec_head.", 0) == 0) has_spec_head_kv = true;
                if (ends_with(k, ".mtp_layers"))   has_mtp_layers_kv = true;
                skip_val(vt);
            }
        }
        if (!ok) return SpecArtifactKind::None;

        if (arch == "dflash") {
            return SpecArtifactKind::DFlashGguf;
        }
        if (arch == "spec_head" || ends_with(arch, "_mtp") || ends_with(arch, "_eagle3") ||
            has_spec_head_kv || has_mtp_layers_kv) {
            return SpecArtifactKind::SpecHeadGguf;
        }

        // Inspect tensor names (zero payload reads!)
        bool has_blk0 = false;
        bool has_blk1 = false;
        bool has_spec_tensor = false;
        for (uint64_t i = 0; i < n_tens && ok; ++i) {
            std::string tname = rd_str();
            uint32_t nd = 0;
            rd(&nd, 4);
            if (!ok || nd == 0 || nd > 4u) { ok = false; break; }
            skip(static_cast<uint64_t>(nd) * 8ULL + 4ULL + 8ULL);
            if (!ok) break;

            if (tname.rfind("blk.0.", 0) == 0) has_blk0 = true;
            if (tname.rfind("blk.1.", 0) == 0) has_blk1 = true;
            if (tname.rfind("mtp.", 0) == 0 || tname == "fc.weight" || tname == "d2t" ||
                tname == "layers.0.hidden_norm.weight" || tname == "midlayer.hidden_norm.weight") {
                has_spec_tensor = true;
            }
        }
        if (!ok) return SpecArtifactKind::None;

        if (has_spec_tensor && !has_blk1) return SpecArtifactKind::SpecHeadGguf;
        if (has_blk0)                     return SpecArtifactKind::ExternalModelGguf;
        return SpecArtifactKind::None;
    }
};

} // namespace orochi::cpu_moe
