#pragma once
// cpu_spec_head_drafter.hpp — Universal Pure-CPU Speculative Head Drafter (1-Tap MTP + 3-Tap EAGLE-3)
//
// Unified metadata-driven 1-layer Transformer speculative head implementing `ISpecDrafter`:
//   1. 1-Tap Native MTP (Qwen3.5/3.6-35B-A3B, DeepSeek-V3/R1, GLM-5):
//        - Single trunk tap (post-`output_norm` or pre-norm final hidden)
//        - `PreAttnConcat2H`: `enorm(e)` + `hnorm(h)` -> `eh_proj(2H->H)` -> 1-layer GQA + MoE/Dense FFN
//        - Optional QK-norm, interleaved `[Q_h, Gate_h]` sigmoid Q-gate, softmax or sigmoid+bias router
//        - Zero-copy shared trunk `lm_head` + L3-resident `ActiveVocabShortlist`
//   2. 3-Tap EAGLE-3 (Gemma-4-26B-A4B, Llama-4, Mistral):
//        - Multi-layer trunk taps (`spec_head.aux_layer_ids_0based_post_blk`, e.g. `[1, 14, 26]`)
//        - Step 0 / prefill / sync: `fc.weight` (`[H, M*H]`) fuses M trunk taps into `g_0 [H]`
//        - `MultiTapFcMidConcat2H`: `en = input_ln(e)`, `hn = hidden_ln(g)`,
//          `residual = norm_before_residual ? hn : g`, `cat = concat([en, hn]) [2H]`,
//          2H-wide attention Q/K/V projections, SwiGLU/GeGLU FFN, `hidden_prenorm = h_mid + mlp_out`,
//          optional `norm_output = false` (feeds pre-norm `hidden_prenorm` to next draft step!)
//        - Compact `lm_head.weight` (`[V_draft, H]`, e.g. 32K Q4_K) + `d2t` delta table (`I32[V_draft]`)
//          with `target_id = d2t_is_delta ? (d + d2t[d]) : d2t[d]` and exact sparse-scatter Leviathan
//          rejection sampling (`q[target_id] = q_draft[d]`, 0.0f elsewhere)
//        - Optional draft-only `Q8_0 -> Q4_0 / Q4_K` dense packing (trunk stays 100% untouched!)
//   3. Zero-copy mmap loading for BOTH GGUF v3 (`"GGUF"`) AND compact `.omtp` v1 (`"OMTP"`).
//   4. Per-slot `SpecHeadSlotState : ISpecSlotState` owns isolated KV cache + `last_h` + `last_h_pos`
//      and swaps in O(1) across `PassivatedActorState` with zero state loss!
//
// Level 7 header: depends only on Level 0-6 headers, pure C++17, -fno-rtti compliant.

#include "cpu_kv_tier.hpp"
#include "cpu_moe_engine.hpp"
#include "cpu_moe_kernels.hpp"
#include "cpu_numa_weights.hpp"
#include "cpu_spec_drafter.hpp"
#include "cpu_vocab_shortlist.hpp"
#include "cpu_weight_packer.hpp"
#include "os_io_compat.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

// ============================================================================
// `.omtp` v1 Binary Format Definitions
// ============================================================================
static constexpr char     OMTP_MAGIC[4]   = {'O', 'M', 'T', 'P'};
static constexpr uint32_t OMTP_VERSION    = 1;
static constexpr uint64_t OMTP_DATA_ALIGN = 64ULL;

enum OmtpFlags : uint32_t {
    OMTP_FLAG_NONE               = 0u,
    OMTP_FLAG_IS_MOE             = (1u << 0),  // Routed MoE layer present (router + experts)
    OMTP_FLAG_HAS_SHARED_EXPERT  = (1u << 1),  // Shared expert (MoE) or dense FFN (!is_moe) present
    OMTP_FLAG_HAS_Q_GATE         = (1u << 2),  // Q projection outputs [Q_h, Gate_h] per head (2 * n_head * head_dim)
    OMTP_FLAG_HAS_QK_NORM        = (1u << 3),  // Per-head Q/K RMSNorm weights present
    OMTP_FLAG_HIDDEN_IS_NORMED   = (1u << 4),  // Target passes post-output_norm hidden & chains post-mtp.norm
    OMTP_FLAG_CONCAT_HN_FIRST    = (1u << 5),  // 0: concat([en, hn]); 1: concat([hn, en])
    OMTP_FLAG_NORM_PLUS_ONE      = (1u << 6),  // Add +1.0f to all 1D RMSNorm weights at load
    OMTP_FLAG_NORM_TOPK_PROB     = (1u << 7),  // Renormalize top-K router probabilities to sum to 1.0
    OMTP_FLAG_USE_GELU           = (1u << 8),  // 0: SwiGLU (SiLU*up); 1: GeGLU (GeLU_tanh*up)
    OMTP_FLAG_ROUTER_SIGMOID     = (1u << 9),  // 0: Softmax router; 1: Sigmoid router (+ optional correction bias)
    OMTP_FLAG_ROPE_INTERLEAVED   = (1u << 10), // 0: NeoX split-half RoPE; 1: Interleaved (2*d, 2*d+1) RoPE
    OMTP_FLAG_HAS_MTP_FINAL_NORM = (1u << 11), // File provides `mtp.norm.weight`; else reuse target `out_norm`
};

struct OmtpFileHeader {
    char     magic[4];              // "OMTP"
    uint32_t version;               // 1
    uint32_t flags;                 // OmtpFlags bitmask
    uint32_t n_tensors;             // Number of OmtpTensorDesc entries
    uint32_t n_embd;                // Model hidden size H
    uint32_t n_head;                // Number of attention Q heads
    uint32_t n_head_kv;             // Number of attention KV heads
    uint32_t head_dim;              // Attention head dimension
    uint32_t n_rot;                 // Rotary dimension (0 or head_dim = full head_dim)
    float    rope_theta;            // RoPE base frequency
    float    rms_eps;               // RMSNorm epsilon
    uint32_t n_expert;              // Total routed experts (0 if dense)
    uint32_t n_expert_used;         // Active top-K routed experts (0 if dense)
    uint32_t n_ff_exp;              // Intermediate width per routed expert
    uint32_t n_ff_shared;           // Intermediate width of shared expert / dense FFN
    uint32_t n_vocab;               // Target vocabulary size (0 if unspecified)
    float    routed_scaling_factor; // MoE routed weight multiplier (0.0f treated as 1.0f)
    float    attn_scale_override;   // Attention score scale override (0.0f -> 1/sqrt(head_dim))
    uint32_t json_meta_bytes;       // Optional JSON metadata byte count immediately following header
    uint32_t tensor_table_offset;   // Absolute byte offset of OmtpTensorDesc[n_tensors]
    uint64_t data_offset;           // Absolute byte offset of 64B-aligned tensor data section
    uint32_t n_mtp_layers;          // Number of speculative transformer layers (0 or 1 -> 1)
    uint32_t reserved[9];           // Zero-filled reserved fields
};
static_assert(sizeof(OmtpFileHeader) == 128, "OmtpFileHeader must be exactly 128 bytes");

struct OmtpTensorDesc {
    char     name[64];      // Null-terminated canonical tensor name
    uint32_t ggml_type;     // GGML quantization type ID
    uint32_t n_dims;        // Number of valid dimensions (1..4)
    uint64_t dims[4];       // dims[0] = inner row K, dims[1] = rows N, dims[2] = experts E
    uint64_t data_offset;   // Absolute byte offset from file start
    uint64_t nbytes;        // Exact byte length of payload
    uint64_t reserved[1];   // Zero-filled reserved field
};
static_assert(sizeof(OmtpTensorDesc) == 128, "OmtpTensorDesc must be exactly 128 bytes");

// ============================================================================
// Fusion Mode & Unified Spec-Head Configuration
// ============================================================================
enum class SpecFusionMode : uint8_t {
    PreAttnConcat2H       = 0, // 1-tap MTP: enorm(e) + hnorm(h) -> eh_proj(2H->H) -> attn_norm -> QKV(H)
    MultiTapFcMidConcat2H = 1, // EAGLE-3: fc(M*H->H) once; each step: concat([input_ln(e), hidden_ln(g)]) -> QKV(2H)
    MultiTapFcPreAttn2H   = 2, // Variant: fc(M*H->H) once; each step: PreAttnConcat2H
};

struct SpecHeadConfig {
    std::string    arch;
    std::string    family;
    std::string    model_name;
    bool           loaded_from_gguf = false;
    SpecFusionMode fusion_mode = SpecFusionMode::PreAttnConcat2H;

    // Trunk hidden-state tap contract
    std::vector<int> aux_layer_ids;          // 0-based post-blk layer indices (e.g. {1, 14, 26} for EAGLE-3)
    bool             capture_final_normed = false;
    bool             capture_final_raw    = false;

    int   n_embd = 0;
    int   n_head = 0;
    int   n_head_kv = 0;
    int   head_dim = 0;
    int   n_rot = 0;
    float rope_theta = 1000000.0f;
    float rms_eps = 1e-6f;
    int   n_expert = 0;
    int   n_expert_used = 0;
    int   n_ff_exp = 0;
    int   n_ff_shared = 0;
    int   n_vocab = 0;
    int   draft_vocab_size = 0;
    int   n_mtp_layers = 1;
    int   default_speculative_tokens = 0;
    float routed_scaling_factor = 1.0f;
    float attn_scale_override = 0.0f;

    // Embedding & logit overrides (critical for Gemma-4 EAGLE-3: embed_scale=1.0, softcap=0.0!)
    bool  has_embed_scale_override = false;
    float embed_scale = 1.0f;
    bool  has_softcap_override = false;
    float final_logit_softcapping = 0.0f;

    bool is_moe = false;
    bool has_shared_expert = false;
    bool has_q_gate = false;
    bool has_qk_norm = false;
    bool hidden_is_normed = false;     // chain_post_head_norm / norm_output
    bool norm_before_fc = false;
    bool norm_before_residual = false; // EAGLE-3: residual = hidden_norm(g)
    bool concat_hn_first = false;      // false: [en, hn]; true: [hn, en]
    bool norm_plus_one = false;
    bool norm_topk_prob = true;
    bool use_gelu = false;
    bool router_sigmoid = false;
    bool rope_interleaved = false;
    bool has_mtp_final_norm = false;
    bool has_own_lm_head = false;
    bool d2t_is_delta = true;          // EAGLE-3: target_id = draft_id + d2t[draft_id]

    uint32_t    raw_flags = 0;
    std::string json_meta;
};

// Zero-copy views into the target trunk's shared embedding, final norm, LM head, and thread pool.
struct TrunkDraftViews {
    const uint8_t* tok_embd_ptr = nullptr;
    uint32_t       tok_embd_type = GGML_F32;
    size_t         tok_embd_rb = 0;
    float          embed_scale = 1.0f;

    const float*   shared_head_norm = nullptr; // Target `out_norm.data()` [H] (used if spec head has no own final norm)
    MatrixView     lm_head{};                  // Target `lm_head` [K=H, N=n_vocab] (used if spec head has no own lm_head)
    int            n_vocab = 0;
    float          final_logit_softcapping = 0.0f;

    // Optional L3-resident ActiveVocabShortlist (or raw sorted token IDs) for shared trunk LM head
    const ActiveVocabShortlist* shortlist = nullptr;
    const int*                  shortlist_ids = nullptr;
    int                         shortlist_n = 0;

    // Optional shared thread pool (points to target engine's pool -> ZERO extra OS threads!)
    CpuPool*            pool = nullptr;
    const CpuTokenizer* tokenizer = nullptr;

    static TrunkDraftViews from_engine(CpuMoeEngine& engine,
                                       const ActiveVocabShortlist* active_shortlist = nullptr) {
        TrunkDraftViews v;
        v.tok_embd_ptr            = engine.tok_embd_ptr;
        v.tok_embd_type           = engine.tok_embd_type;
        v.tok_embd_rb             = engine.tok_embd_rb;
        v.embed_scale             = engine.cfg.embed_scale;
        v.shared_head_norm        = engine.out_norm.empty() ? nullptr : engine.out_norm.data();
        v.lm_head                 = engine.lm_head;
        v.n_vocab                 = engine.cfg.n_vocab;
        v.final_logit_softcapping = engine.cfg.final_logit_softcapping;
        v.shortlist               = active_shortlist;
        v.pool                    = &engine.pool;
        v.tokenizer               = &engine.tok;
        return v;
    }

    bool valid(int expected_H, bool head_has_own_lm_head = false) const {
        if (tok_embd_ptr == nullptr || tok_embd_rb == 0 || n_vocab <= 0) return false;
        if (!head_has_own_lm_head && (!lm_head.valid() || lm_head.K != expected_H)) return false;
        return true;
    }
};

// Isolated 1-layer speculative head KV state (swappable per-slot in O(1)!)
struct MtpKvState {
    TieredKvLayerCache kv_cache;
    int cur_pos = 0;      // Next logical position expected
    int kv_base_pos = -1; // Logical position mapped to kv_cache slot 0 (-1 when empty)

    void init(int max_ctx, int n_head_kv, int head_dim) {
        kv_cache.init(std::max(64, max_ctx), std::max(1, n_head_kv), std::max(1, head_dim), 0);
        cur_pos = 0;
        kv_base_pos = -1;
    }

    void reset() {
        kv_cache.reset();
        cur_pos = 0;
        kv_base_pos = -1;
    }

    void checkpoint() {
        if (kv_base_pos >= 0 && cur_pos >= kv_base_pos) {
            kv_cache.checkpoint(cur_pos - kv_base_pos);
        }
    }

    void rollback_to(int new_pos) {
        if (new_pos < 0) new_pos = 0;
        if (kv_base_pos < 0 || new_pos <= kv_base_pos) {
            reset();
            cur_pos = new_pos;
            return;
        }
        const int target_slot = new_pos - kv_base_pos;
        if (target_slot < kv_cache.cur_len()) {
            kv_cache.rollback_to(target_slot);
        }
        cur_pos = new_pos;
    }
};

// Opaque per-slot speculative head state (stored on CpuSlotState & O(1) passivated into PassivatedActorState!)
struct SpecHeadSlotState final : public ISpecSlotState {
    MtpKvState         kv_state;
    std::vector<float> last_h;        // Latest fused trunk hidden state [H]
    int                last_h_pos = -1;

    void init(int max_ctx, int n_head_kv, int head_dim) {
        kv_state.init(max_ctx, n_head_kv, head_dim);
        last_h.clear();
        last_h_pos = -1;
    }

    void reset() override {
        kv_state.reset();
        last_h.clear();
        last_h_pos = -1;
    }

    KvTierStats kv_stats() const override {
        return kv_state.kv_cache.stats();
    }
};

struct SpecHeadDraftOutput {
    std::vector<int32_t>            tokens;        // Proposed target-vocab draft tokens [0 .. actual_K - 1]
    std::vector<float>              p_top1;        // Top-1 softmax probability for each drafted token
    std::vector<std::vector<float>> distributions; // Full target-vocab q_i(v) for lossless temp>0 rejection sampling
    std::vector<float>              last_hidden;   // Final step's feedback hidden state [H]
    double                          draft_ms = 0.0;
    int                             kv_pos_before = 0;
    int                             kv_pos_after = 0;

    void clear() {
        tokens.clear();
        p_top1.clear();
        distributions.clear();
        last_hidden.clear();
        draft_ms = 0.0;
        kv_pos_before = 0;
        kv_pos_after = 0;
    }
};

// ============================================================================
// `.omtp` v1 Writer Helper (64-Byte Aligned Payloads — For Converters & Tests)
// ============================================================================
class OmtpFileWriter {
public:
    struct PendingTensor {
        std::string           name;
        uint32_t              ggml_type = GGML_F32;
        std::vector<uint64_t> dims;
        std::vector<uint8_t>  bytes;
    };

    OmtpFileHeader             header{};
    std::string                json_meta;
    std::vector<PendingTensor> tensors;

    OmtpFileWriter() {
        std::memset(&header, 0, sizeof(header));
        std::memcpy(header.magic, OMTP_MAGIC, 4);
        header.version = OMTP_VERSION;
        header.rope_theta = 1000000.0f;
        header.rms_eps = 1e-6f;
        header.routed_scaling_factor = 1.0f;
        header.n_mtp_layers = 1;
    }

    void add_tensor(const std::string& name,
                    uint32_t ggml_type,
                    const std::vector<uint64_t>& dims,
                    const void* data,
                    size_t nbytes) {
        PendingTensor pt;
        pt.name = name;
        pt.ggml_type = ggml_type;
        pt.dims = dims;
        pt.bytes.resize(nbytes);
        if (nbytes > 0 && data != nullptr) {
            std::memcpy(pt.bytes.data(), data, nbytes);
        }
        tensors.push_back(std::move(pt));
    }

    void add_tensor_f32(const std::string& name,
                        const std::vector<uint64_t>& dims,
                        const std::vector<float>& vals) {
        add_tensor(name, GGML_F32, dims, vals.data(), vals.size() * sizeof(float));
    }

    static inline uint64_t align_up(uint64_t v, uint64_t a) {
        return (v + a - 1ULL) & ~(a - 1ULL);
    }

    bool write(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;

        OmtpFileHeader hdr = header;
        std::memcpy(hdr.magic, OMTP_MAGIC, 4);
        hdr.version = OMTP_VERSION;
        hdr.n_tensors = static_cast<uint32_t>(tensors.size());
        hdr.json_meta_bytes = static_cast<uint32_t>(json_meta.size());
        hdr.tensor_table_offset = static_cast<uint32_t>(align_up(sizeof(OmtpFileHeader) + json_meta.size(), 8ULL));
        const uint64_t table_end = static_cast<uint64_t>(hdr.tensor_table_offset) +
                                   static_cast<uint64_t>(tensors.size()) * sizeof(OmtpTensorDesc);
        hdr.data_offset = align_up(table_end, OMTP_DATA_ALIGN);

        std::vector<OmtpTensorDesc> descs(tensors.size());
        uint64_t cur_off = hdr.data_offset;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& pt = tensors[i];
            auto& d = descs[i];
            std::memset(&d, 0, sizeof(d));
            const size_t nlen = std::min<size_t>(pt.name.size(), sizeof(d.name) - 1);
            std::memcpy(d.name, pt.name.data(), nlen);
            d.ggml_type = pt.ggml_type;
            d.n_dims = static_cast<uint32_t>(std::min<size_t>(pt.dims.size(), 4));
            for (uint32_t k = 0; k < d.n_dims; ++k) d.dims[k] = pt.dims[k];
            cur_off = align_up(cur_off, OMTP_DATA_ALIGN);
            d.data_offset = cur_off;
            d.nbytes = static_cast<uint64_t>(pt.bytes.size());
            cur_off += d.nbytes;
        }

        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!json_meta.empty()) {
            ofs.write(json_meta.data(), static_cast<std::streamsize>(json_meta.size()));
        }
        auto write_zeros = [&](uint64_t n) {
            static constexpr char zeros[64] = {};
            while (n > 0) {
                uint64_t chunk = std::min<uint64_t>(n, sizeof(zeros));
                ofs.write(zeros, static_cast<std::streamsize>(chunk));
                n -= chunk;
            }
        };
        const uint64_t after_meta = sizeof(OmtpFileHeader) + json_meta.size();
        if (hdr.tensor_table_offset > after_meta) {
            write_zeros(hdr.tensor_table_offset - after_meta);
        }
        if (!descs.empty()) {
            ofs.write(reinterpret_cast<const char*>(descs.data()),
                      static_cast<std::streamsize>(descs.size() * sizeof(OmtpTensorDesc)));
        }
        uint64_t file_pos = table_end;
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (descs[i].data_offset > file_pos) {
                write_zeros(descs[i].data_offset - file_pos);
                file_pos = descs[i].data_offset;
            }
            if (!tensors[i].bytes.empty()) {
                ofs.write(reinterpret_cast<const char*>(tensors[i].bytes.data()),
                          static_cast<std::streamsize>(tensors[i].bytes.size()));
                file_pos += tensors[i].bytes.size();
            }
        }
        ofs.flush();
        return ofs.good();
    }
};

// ============================================================================
// Universal Pure-CPU Speculative Head Drafter (1-Tap MTP + 3-Tap EAGLE-3)
// ============================================================================
class UniversalSpecHeadDrafter final : public ISpecDrafter {
public:
    UniversalSpecHeadDrafter() = default;
    ~UniversalSpecHeadDrafter() override { unload(); }

    UniversalSpecHeadDrafter(const UniversalSpecHeadDrafter&) = delete;
    UniversalSpecHeadDrafter& operator=(const UniversalSpecHeadDrafter&) = delete;

    // Bind non-owning trunk engine + shortlist + runtime limits (called by SpecDrafterFactory::create)
    void bind_trunk(CpuMoeEngine* trunk,
                    const ActiveVocabShortlist* shortlist = nullptr,
                    bool use_shortlist = true,
                    int max_k_cap = 4) {
        trunk_         = trunk;
        shortlist_     = shortlist;
        use_shortlist_ = use_shortlist;
        max_k_cap_     = std::clamp(max_k_cap, 1, 8);
    }

    bool is_loaded() const { return loaded_; }
    bool is_embedded() const { return loaded_ && mmap_ptr_ == nullptr; }
    const SpecHeadConfig& config() const { return cfg_; }
    int current_pos() const { return state_.cur_pos; }
    int kv_base_pos() const { return state_.kv_base_pos; }
    int max_context() const { return max_ctx_; }
    size_t file_bytes() const { return mmap_size_; }
    bool has_own_final_norm() const { return !mtp_norm_.empty(); }
    bool has_own_lm_head() const { return w_draft_lm_head_.valid(); }
    bool needs_fc_fusion() const {
        return cfg_.fusion_mode == SpecFusionMode::MultiTapFcMidConcat2H ||
               cfg_.fusion_mode == SpecFusionMode::MultiTapFcPreAttn2H;
    }
    int num_aux_taps() const { return num_aux_taps_; }
    const std::vector<int32_t>& d2t() const { return d2t_; }
    const MtpKvState& kv_state() const { return state_; }
    const CpuPackStats& pack_stats() const { return weight_packer_.stats(); }

    // Map draft vocabulary index [0..V_draft-1] -> target vocabulary index [0..target_vocab)
    inline int32_t map_draft_to_target(int32_t draft_id, int target_vocab = -1) const {
        int64_t tid = static_cast<int64_t>(draft_id);
        if (!d2t_.empty()) {
            if (draft_id < 0 || draft_id >= static_cast<int32_t>(d2t_.size())) return -1;
            const int64_t entry = static_cast<int64_t>(d2t_[static_cast<size_t>(draft_id)]);
            tid = cfg_.d2t_is_delta ? (static_cast<int64_t>(draft_id) + entry) : entry;
        }
        if (tid < 0 || (target_vocab > 0 && tid >= static_cast<int64_t>(target_vocab))) return -1;
        if (tid > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) return -1;
        return static_cast<int32_t>(tid);
    }

    // Active weight bytes read per single autoregressive draft step (excluding one-shot `fc.weight`)
    size_t active_step_bytes() const {
        if (!loaded_) return 0;
        size_t total = 0;
        auto add_mv = [&](const MatrixView& mv) {
            if (mv.valid()) {
                const size_t rb = (mv.row_stride > 0) ? mv.row_stride : quant_row_bytes(mv.ggml_type, mv.K);
                total += rb * static_cast<size_t>(mv.N);
            }
        };
        add_mv(w_eh_proj_);
        add_mv(w_qkv_attn_);
        add_mv(w_q_); add_mv(w_k_); add_mv(w_v_); add_mv(w_o_);
        add_mv(w_router_);
        add_mv(w_sh_gate_); add_mv(w_sh_up_); add_mv(w_sh_down_);
        add_mv(w_draft_lm_head_);
        if (cfg_.is_moe && cfg_.n_expert_used > 0) {
            const size_t tk = static_cast<size_t>(std::min(cfg_.n_expert, cfg_.n_expert_used));
            total += tk * (gate_exp_bytes_ + up_exp_bytes_ + down_exp_bytes_);
        }
        total += (enorm_.size() + hnorm_.size() + attn_norm_.size() + post_attn_norm_.size() +
                  q_norm_.size() + k_norm_.size() + sh_gate_inp_.size() + mtp_norm_.size() +
                  router_bias_.size()) * sizeof(float);
        total += d2t_.size() * sizeof(int32_t);
        return total;
    }

    size_t fc_bytes() const {
        if (!w_fc_.valid()) return 0;
        const size_t rb = (w_fc_.row_stride > 0) ? w_fc_.row_stride : quant_row_bytes(w_fc_.ggml_type, w_fc_.K);
        return rb * static_cast<size_t>(w_fc_.N);
    }

    // Create a fresh per-slot KV state for standalone tests
    void init_slot_state(MtpKvState& out_state) const {
        out_state.init(max_ctx_, std::max(1, cfg_.n_head_kv), std::max(1, cfg_.head_dim));
    }

    // O(1) swap between active drafter state and a per-slot MtpKvState
    void swap_state(MtpKvState& other) {
        std::swap(state_.kv_cache, other.kv_cache);
        std::swap(state_.cur_pos, other.cur_pos);
        std::swap(state_.kv_base_pos, other.kv_base_pos);
    }

    void reset_state() { state_.reset(); }
    void checkpoint_state() { state_.checkpoint(); }
    void rollback_to(int new_pos) { state_.rollback_to(new_pos); }

    // =========================================================================
    // ISpecDrafter Strategy Implementation
    // =========================================================================
    const char* mode_name() const override {
        if (cfg_.fusion_mode == SpecFusionMode::MultiTapFcMidConcat2H ||
            cfg_.fusion_mode == SpecFusionMode::MultiTapFcPreAttn2H ||
            cfg_.family == "eagle3") {
            return "eagle3";
        }
        return "mtp";
    }

    TrunkTapSpec required_trunk_taps() const override {
        TrunkTapSpec spec;
        if (!loaded_) return spec;
        if (!cfg_.aux_layer_ids.empty()) {
            spec.aux_layer_ids        = cfg_.aux_layer_ids;
            spec.capture_final_normed = cfg_.capture_final_normed;
            spec.capture_final_raw    = cfg_.capture_final_raw;
        } else if (cfg_.capture_final_raw) {
            spec.capture_final_raw = true;
        } else {
            spec.capture_final_normed = true;
        }
        return spec;
    }

    bool is_neural_drafter() const override { return loaded_; }

    int max_k_cap() const override { return max_k_cap_; }

    std::unique_ptr<ISpecSlotState> create_slot_state() const override {
        auto st = std::make_unique<SpecHeadSlotState>();
        st->init(max_ctx_, std::max(1, cfg_.n_head_kv), std::max(1, cfg_.head_dim));
        return st;
    }

    void prepare_prefill(ISpecSlotState* slot_state,
                         const TrunkTapView& taps,
                         const int32_t* tokens,
                         int pos0,
                         int n_tokens) override {
        if (!loaded_ || !trunk_ || !tokens || n_tokens <= 0 || !taps.valid_for(n_tokens)) return;
        const TrunkDraftViews tv = make_bound_views();
        if (!tv.valid(cfg_.n_embd, has_own_lm_head())) return;

        const float* h_ptr = resolve_taps_to_hidden(taps, tv);
        if (!h_ptr) return;

        SpecHeadSlotState* st = slot_state ? static_cast<SpecHeadSlotState*>(slot_state) : &default_slot_;
        ScopedKvSwap kv_guard(*this, st->kv_state);

        const int H = cfg_.n_embd;
        const int pos_off = draft_pos_offset();

        if (pos0 == 0) {
            reset_state();
        } else if (st->last_h_pos == pos0 - 1 && static_cast<int>(st->last_h.size()) == H) {
            // Feed boundary pair (h_{pos0-1}, tokens[0] = t_{pos0})
            const int bpos = (pos0 - 1) + pos_off;
            rollback_to(bpos);
            forward_batch_no_logits(st->last_h.data(), &tokens[0], bpos, 1, tv);
        } else if (state_.kv_base_pos >= 0 &&
                   pos0 + pos_off >= state_.kv_base_pos &&
                   pos0 + pos_off <= state_.kv_base_pos + state_.kv_cache.cur_len()) {
            // Partial prefix rollback: pairs [kv_base_pos .. pos0 + pos_off - 1] (ending with
            // (h_{pos0-1}, t_{pos0})) are already exact in drafter KV — retain them cleanly!
            rollback_to(pos0 + pos_off);
        } else {
            reset_state();
        }

        if (n_tokens > 1) {
            forward_batch_no_logits(h_ptr, tokens + 1, pos0 + pos_off, n_tokens - 1, tv);
        }

        st->last_h.assign(h_ptr + static_cast<size_t>(n_tokens - 1) * static_cast<size_t>(H),
                          h_ptr + static_cast<size_t>(n_tokens) * static_cast<size_t>(H));
        st->last_h_pos = pos0 + n_tokens - 1;
    }

    void rollback_slot(ISpecSlotState* slot_state, int new_pos) override {
        if (!loaded_ || !slot_state) return;
        SpecHeadSlotState* st = static_cast<SpecHeadSlotState*>(slot_state);
        const int target_kv_pos = std::max(0, new_pos) + draft_pos_offset();
        if (st->kv_state.kv_base_pos < 0 ||
            target_kv_pos <= st->kv_state.kv_base_pos ||
            target_kv_pos > st->kv_state.kv_base_pos + st->kv_state.kv_cache.cur_len()) {
            st->reset();
            return;
        }
        st->kv_state.rollback_to(target_kv_pos);
        st->last_h.clear();
        st->last_h_pos = -1;
    }

    void sync_verified(ISpecSlotState* slot_state,
                       const TrunkTapView& taps,
                       int32_t anchor_tok,
                       int anchor_pos,
                       const int32_t* accepted_toks,
                       int n_accepted) override {
        if (!loaded_ || !trunk_ || !taps.valid_for(taps.n_tokens) || taps.n_tokens <= 0) return;
        const TrunkDraftViews tv = make_bound_views();
        if (!tv.valid(cfg_.n_embd, has_own_lm_head())) return;

        const float* h_step = resolve_taps_to_hidden(taps, tv);
        if (!h_step) return;

        SpecHeadSlotState* st = slot_state ? static_cast<SpecHeadSlotState*>(slot_state) : &default_slot_;
        ScopedKvSwap kv_guard(*this, st->kv_state);

        const int H = cfg_.n_embd;
        const int pos_off = draft_pos_offset();
        const int n_acc = std::max(0, std::min(n_accepted, taps.n_tokens - 1));

        if (static_cast<int>(st->last_h.size()) == H && st->last_h_pos == anchor_pos - 1) {
            const int n_pairs = n_acc + 1;
            scratch_.sync_h.resize(static_cast<size_t>(n_pairs) * static_cast<size_t>(H));
            scratch_.sync_toks.resize(static_cast<size_t>(n_pairs));
            // Pair 0: (prev_last_h at anchor_pos-1, anchor_tok)
            std::memcpy(scratch_.sync_h.data(), st->last_h.data(), static_cast<size_t>(H) * sizeof(float));
            scratch_.sync_toks[0] = anchor_tok;
            // Pairs 1..n_acc: (h_step[j-1], accepted_toks[j-1])
            for (int j = 1; j <= n_acc; ++j) {
                std::memcpy(scratch_.sync_h.data() + static_cast<size_t>(j) * static_cast<size_t>(H),
                            h_step + static_cast<size_t>(j - 1) * static_cast<size_t>(H),
                            static_cast<size_t>(H) * sizeof(float));
                scratch_.sync_toks[static_cast<size_t>(j)] = accepted_toks[j - 1];
            }
            const int sync_pos0 = (anchor_pos - 1) + pos_off;
            rollback_to(sync_pos0);
            forward_batch_no_logits(scratch_.sync_h.data(), scratch_.sync_toks.data(),
                                    sync_pos0, n_pairs, tv);
        } else {
            // Re-anchoring cleanly after multi-slot batch decode or cold transition
            reset_state();
            if (n_acc > 0 && accepted_toks != nullptr) {
                forward_batch_no_logits(h_step, accepted_toks, anchor_pos + pos_off, n_acc, tv);
            }
        }

        // Anchor hidden state for the NEXT step is h_{anchor_pos + n_acc} = h_step[n_acc]
        st->last_h.assign(h_step + static_cast<size_t>(n_acc) * static_cast<size_t>(H),
                          h_step + static_cast<size_t>(n_acc + 1) * static_cast<size_t>(H));
        st->last_h_pos = anchor_pos + n_acc;
    }

    void sync_verified_batch(ISpecSlotState* const* slot_states,
                             const TrunkTapView* taps,
                             const int32_t* anchor_toks,
                             const int* anchor_pos,
                             const int32_t* const* accepted_toks,
                             const int* n_accepted,
                             int B) override {
        if (!loaded_ || !trunk_ || !slot_states || !taps || !anchor_toks || !anchor_pos || !n_accepted || B <= 0) {
            return;
        }
        if (B == 1) {
            sync_verified(slot_states[0], taps[0], anchor_toks[0], anchor_pos[0],
                          accepted_toks ? accepted_toks[0] : nullptr, n_accepted[0]);
            return;
        }
        const TrunkDraftViews tv = make_bound_views();
        if (!tv.valid(cfg_.n_embd, has_own_lm_head())) return;

        const int H = cfg_.n_embd;
        const int pos_off = draft_pos_offset();

        // Collect valid slots and guard against aliased SpecHeadSlotState pointers
        std::vector<int> valid_b;
        std::vector<SpecHeadSlotState*> valid_st;
        valid_b.reserve(static_cast<size_t>(B));
        valid_st.reserve(static_cast<size_t>(B));
        bool has_alias = false;
        for (int b = 0; b < B; ++b) {
            if (!taps[b].valid_for(taps[b].n_tokens) || taps[b].n_tokens <= 0) continue;
            SpecHeadSlotState* st = slot_states[b] ? static_cast<SpecHeadSlotState*>(slot_states[b]) : &default_slot_;
            for (const SpecHeadSlotState* prev : valid_st) {
                if (prev == st) { has_alias = true; break; }
            }
            if (has_alias) break;
            valid_b.push_back(b);
            valid_st.push_back(st);
        }
        if (has_alias) {
            for (int b = 0; b < B; ++b) {
                sync_verified(slot_states[b], taps[b], anchor_toks[b], anchor_pos[b],
                              accepted_toks ? accepted_toks[b] : nullptr, n_accepted[b]);
            }
            return;
        }
        const int NV = static_cast<int>(valid_b.size());
        if (NV == 0) return;
        if (NV == 1) {
            const int b0 = valid_b[0];
            sync_verified(slot_states[b0], taps[b0], anchor_toks[b0], anchor_pos[b0],
                          accepted_toks ? accepted_toks[b0] : nullptr, n_accepted[b0]);
            return;
        }

        CpuPool& pool = resolve_pool(tv);

        // 1. Resolve trunk taps -> hidden vectors for all NV valid slots (batched single w_fc_ pass for EAGLE-3!)
        std::vector<const float*> h_step_ptrs(static_cast<size_t>(NV), nullptr);
        if (needs_fc_fusion()) {
            const int M = num_aux_taps_;
            if (!w_fc_.valid() || M <= 0 || w_fc_.K != M * H || w_fc_.N != H) return;
            const int MH = M * H;
            int total_tap_toks = 0;
            std::vector<int> tap_off(static_cast<size_t>(NV), 0);
            for (int i = 0; i < NV; ++i) {
                const TrunkTapView& tb = taps[valid_b[static_cast<size_t>(i)]];
                if (tb.n_embd != H || tb.n_layers < M) return;
                for (int m = 0; m < M; ++m) {
                    if (!tb.layer_ptrs || !tb.layer_ptrs[m]) return;
                }
                tap_off[static_cast<size_t>(i)] = total_tap_toks;
                total_tap_toks += tb.n_tokens;
            }
            scratch_.fused_taps.resize(static_cast<size_t>(total_tap_toks) * static_cast<size_t>(H));
            scratch_.fc_cat.resize(static_cast<size_t>(total_tap_toks) * static_cast<size_t>(MH));
            if (static_cast<int>(scratch_.fc_xq.size()) < total_tap_toks) {
                scratch_.fc_xq.resize(static_cast<size_t>(total_tap_toks));
            }
            scratch_.fc_xptr.resize(static_cast<size_t>(total_tap_toks));
            scratch_.y_ptrs.resize(static_cast<size_t>(total_tap_toks));

            const float* fcn = fc_norm_.empty() ? nullptr : fc_norm_.data();
            int flat = 0;
            for (int i = 0; i < NV; ++i) {
                const TrunkTapView& tb = taps[valid_b[static_cast<size_t>(i)]];
                for (int t = 0; t < tb.n_tokens; ++t, ++flat) {
                    float* dst = scratch_.fc_cat.data() + static_cast<size_t>(flat) * static_cast<size_t>(MH);
                    for (int m = 0; m < M; ++m) {
                        const float* src = tb.layer_ptrs[m] + static_cast<size_t>(t) * static_cast<size_t>(H);
                        if (cfg_.norm_before_fc) {
                            rmsnorm_f32(src, fcn, H, cfg_.rms_eps,
                                        dst + static_cast<size_t>(m) * static_cast<size_t>(H));
                        } else {
                            std::memcpy(dst + static_cast<size_t>(m) * static_cast<size_t>(H),
                                        src, static_cast<size_t>(H) * sizeof(float));
                        }
                    }
                    scratch_.fc_xq[static_cast<size_t>(flat)].prepare(dst, MH);
                    scratch_.fc_xptr[static_cast<size_t>(flat)] = &scratch_.fc_xq[static_cast<size_t>(flat)];
                    scratch_.y_ptrs[static_cast<size_t>(flat)]  = scratch_.fused_taps.data() +
                                                                  static_cast<size_t>(flat) * static_cast<size_t>(H);
                }
            }
            cpu_gemm_batch(pool, w_fc_, scratch_.fc_xptr.data(), total_tap_toks,
                           scratch_.y_ptrs.data(), false, 1.0f);
            if (static_cast<int>(fc_bias_.size()) >= H) {
                for (int t = 0; t < total_tap_toks; ++t) {
                    vec_add_inplace(scratch_.fused_taps.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                                    fc_bias_.data(), H);
                }
            }
            for (int i = 0; i < NV; ++i) {
                h_step_ptrs[static_cast<size_t>(i)] = scratch_.fused_taps.data() +
                                                      static_cast<size_t>(tap_off[static_cast<size_t>(i)]) *
                                                      static_cast<size_t>(H);
            }
        } else {
            for (int i = 0; i < NV; ++i) {
                const TrunkTapView& tb = taps[valid_b[static_cast<size_t>(i)]];
                h_step_ptrs[static_cast<size_t>(i)] =
                    (cfg_.capture_final_raw && tb.final_raw_ptr != nullptr) ? tb.final_raw_ptr : tb.final_normed_ptr;
            }
        }

        // 2. Pack all slots' verified (h, tok) pairs into ONE contiguous multi-slot batch
        scratch_.ms_h_ptrs.clear();
        scratch_.ms_toks.clear();
        scratch_.ms_pos.clear();
        scratch_.ms_kv_slots.clear();
        scratch_.ms_kv_ptrs.clear();

        std::vector<int> slot_n_acc(static_cast<size_t>(NV), 0);
        std::vector<int> slot_new_cur_pos(static_cast<size_t>(NV), -1);

        for (int i = 0; i < NV; ++i) {
            const float* h_step = h_step_ptrs[static_cast<size_t>(i)];
            if (!h_step) continue;

            const int b = valid_b[static_cast<size_t>(i)];
            SpecHeadSlotState* st = valid_st[static_cast<size_t>(i)];
            const int32_t* acc_ptr = accepted_toks ? accepted_toks[b] : nullptr;
            const int n_acc = std::max(0, std::min(n_accepted[b], taps[b].n_tokens - 1));
            const int n_acc_valid = (acc_ptr != nullptr) ? n_acc : 0;
            slot_n_acc[static_cast<size_t>(i)] = n_acc;

            if (static_cast<int>(st->last_h.size()) == H && st->last_h_pos == anchor_pos[b] - 1) {
                const int n_pairs = n_acc_valid + 1;
                const int sync_pos0 = (anchor_pos[b] - 1) + pos_off;
                st->kv_state.rollback_to(sync_pos0);
                int kv_slot0 = 0;
                if (align_kv_for_write(st->kv_state, sync_pos0, n_pairs, kv_slot0)) {
                    // Pair 0: (prev_last_h at anchor_pos-1, anchor_tok)
                    scratch_.ms_h_ptrs.push_back(st->last_h.data());
                    scratch_.ms_toks.push_back(anchor_toks[b]);
                    scratch_.ms_pos.push_back(sync_pos0);
                    scratch_.ms_kv_slots.push_back(kv_slot0);
                    scratch_.ms_kv_ptrs.push_back(&st->kv_state.kv_cache);
                    // Pairs 1..n_acc_valid: (h_step[j-1], accepted_toks[j-1])
                    for (int j = 1; j <= n_acc_valid; ++j) {
                        scratch_.ms_h_ptrs.push_back(h_step + static_cast<size_t>(j - 1) * static_cast<size_t>(H));
                        scratch_.ms_toks.push_back(acc_ptr[j - 1]);
                        scratch_.ms_pos.push_back(sync_pos0 + j);
                        scratch_.ms_kv_slots.push_back(kv_slot0 + j);
                        scratch_.ms_kv_ptrs.push_back(&st->kv_state.kv_cache);
                    }
                    slot_new_cur_pos[static_cast<size_t>(i)] = sync_pos0 + n_pairs;
                }
            } else {
                // Re-anchoring cleanly after multi-slot batch decode or cold transition
                st->kv_state.reset();
                if (n_acc_valid > 0) {
                    const int sync_pos0 = anchor_pos[b] + pos_off;
                    int kv_slot0 = 0;
                    if (align_kv_for_write(st->kv_state, sync_pos0, n_acc_valid, kv_slot0)) {
                        for (int j = 0; j < n_acc_valid; ++j) {
                            scratch_.ms_h_ptrs.push_back(h_step + static_cast<size_t>(j) * static_cast<size_t>(H));
                            scratch_.ms_toks.push_back(acc_ptr[j]);
                            scratch_.ms_pos.push_back(sync_pos0 + j);
                            scratch_.ms_kv_slots.push_back(kv_slot0 + j);
                            scratch_.ms_kv_ptrs.push_back(&st->kv_state.kv_cache);
                        }
                        slot_new_cur_pos[static_cast<size_t>(i)] = sync_pos0 + n_acc_valid;
                    }
                }
            }
        }

        // 3. Execute ONE shared prediction-head transformer forward pass across ALL N_total pairs (zero LM head!)
        const int N_total = static_cast<int>(scratch_.ms_toks.size());
        if (N_total > 0) {
            if (run_layer_multi_slot(pool,
                                     scratch_.ms_h_ptrs.data(),
                                     scratch_.ms_toks.data(),
                                     scratch_.ms_pos.data(),
                                     scratch_.ms_kv_slots.data(),
                                     scratch_.ms_kv_ptrs.data(),
                                     N_total,
                                     tv,
                                     nullptr,
                                     -1)) {
                for (int i = 0; i < NV; ++i) {
                    if (slot_new_cur_pos[static_cast<size_t>(i)] >= 0) {
                        valid_st[static_cast<size_t>(i)]->kv_state.cur_pos = slot_new_cur_pos[static_cast<size_t>(i)];
                    }
                }
            }
        }

        // 4. Update each slot's next anchor hidden state h_{anchor_pos + n_acc} = h_step[n_acc]
        for (int i = 0; i < NV; ++i) {
            const float* h_step = h_step_ptrs[static_cast<size_t>(i)];
            if (!h_step) continue;
            const int b = valid_b[static_cast<size_t>(i)];
            const int n_acc = slot_n_acc[static_cast<size_t>(i)];
            SpecHeadSlotState* st = valid_st[static_cast<size_t>(i)];
            st->last_h.assign(h_step + static_cast<size_t>(n_acc) * static_cast<size_t>(H),
                              h_step + static_cast<size_t>(n_acc + 1) * static_cast<size_t>(H));
            st->last_h_pos = anchor_pos[b] + n_acc;
        }
    }

    bool draft_greedy(ISpecSlotState* slot_state,
                      const SpecDraftRequest& req,
                      DraftResult& out) override {
        out = DraftResult{};
        if (!loaded_ || !trunk_ || req.max_k <= 0 || req.anchor_token < 0) return false;

        SpecHeadSlotState* st = slot_state ? static_cast<SpecHeadSlotState*>(slot_state) : &default_slot_;
        if (static_cast<int>(st->last_h.size()) != cfg_.n_embd ||
            st->last_h_pos < 0 ||
            st->last_h_pos != req.cur_pos - 1) {
            return false;
        }

        const TrunkDraftViews tv = make_bound_views();
        if (!tv.valid(cfg_.n_embd, has_own_lm_head())) return false;

        ScopedKvSwap kv_guard(*this, st->kv_state);
        const int draft_pos0 = st->last_h_pos + draft_pos_offset();
        const int k_lim = std::min(req.max_k, max_k_cap_);
        const float conf_stop = req.dynamic_k ? std::min(req.conf_stop, 0.58f) : 0.0f;
        const int eff_min_k = std::min(k_lim, std::max(1, req.min_k));

        rollback_to(draft_pos0);
        draft_out_.clear();
        if (!draft_k(st->last_h.data(), req.anchor_token, draft_pos0, k_lim, tv,
                     draft_out_, conf_stop, eff_min_k,
                     /*auto_rollback_on_exit=*/true)) {
            return false;
        }
        out.tokens        = std::move(draft_out_.tokens);
        out.from_external = !out.tokens.empty();
        out.draft_ms      = draft_out_.draft_ms;
        return !out.tokens.empty();
    }

    void draft_greedy_batch(ISpecSlotState* const* slot_states,
                            const SpecDraftRequest* reqs,
                            int B,
                            DraftResult* outs) override {
        if (!outs || B <= 0) return;
        for (int b = 0; b < B; ++b) outs[b] = DraftResult{};
        if (!loaded_ || !trunk_ || !slot_states || !reqs) return;

        const TrunkDraftViews tv = make_bound_views();
        if (!tv.valid(cfg_.n_embd, has_own_lm_head())) return;

        const int H = cfg_.n_embd;

        // Collect ready slots & check for aliased slot_state pointers
        std::vector<int> ready_b;
        std::vector<SpecHeadSlotState*> ready_st;
        ready_b.reserve(static_cast<size_t>(B));
        ready_st.reserve(static_cast<size_t>(B));
        bool has_alias = false;
        for (int b = 0; b < B; ++b) {
            if (reqs[b].max_k <= 0 || reqs[b].anchor_token < 0) continue;
            SpecHeadSlotState* st = slot_states[b] ? static_cast<SpecHeadSlotState*>(slot_states[b]) : &default_slot_;
            if (static_cast<int>(st->last_h.size()) != H ||
                st->last_h_pos < 0 ||
                st->last_h_pos != reqs[b].cur_pos - 1) {
                continue;
            }
            for (const SpecHeadSlotState* prev : ready_st) {
                if (prev == st) { has_alias = true; break; }
            }
            if (has_alias) break;
            ready_b.push_back(b);
            ready_st.push_back(st);
        }
        if (has_alias) {
            for (int b = 0; b < B; ++b) {
                draft_greedy(slot_states[b], reqs[b], outs[b]);
            }
            return;
        }
        const int R = static_cast<int>(ready_b.size());
        if (R == 0) return;
        if (R == 1) {
            const int b0 = ready_b[0];
            draft_greedy(slot_states[b0], reqs[b0], outs[b0]);
            return;
        }

        const auto t0 = std::chrono::steady_clock::now();
        CpuPool& pool = resolve_pool(tv);
        const int pos_off = draft_pos_offset();

        std::vector<int>     draft_pos0(static_cast<size_t>(R), 0);
        std::vector<int>     k_lim(static_cast<size_t>(R), 0);
        std::vector<float>   conf_stop(static_cast<size_t>(R), 0.0f);
        std::vector<int>     eff_min_k(static_cast<size_t>(R), 1);
        std::vector<int32_t> tok_cur(static_cast<size_t>(R), -1);
        std::vector<uint8_t> active(static_cast<size_t>(R), 1u);

        scratch_.ms_h_cur.resize(static_cast<size_t>(R) * static_cast<size_t>(H));
        int max_k_all = 0;
        for (int r = 0; r < R; ++r) {
            const int b = ready_b[static_cast<size_t>(r)];
            SpecHeadSlotState* st = ready_st[static_cast<size_t>(r)];
            draft_pos0[static_cast<size_t>(r)] = st->last_h_pos + pos_off;
            k_lim[static_cast<size_t>(r)]      = std::min(reqs[b].max_k, max_k_cap_);
            conf_stop[static_cast<size_t>(r)]  = reqs[b].dynamic_k ? std::min(reqs[b].conf_stop, 0.58f) : 0.0f;
            eff_min_k[static_cast<size_t>(r)]  = std::min(k_lim[static_cast<size_t>(r)], std::max(1, reqs[b].min_k));
            tok_cur[static_cast<size_t>(r)]    = reqs[b].anchor_token;
            max_k_all = std::max(max_k_all, k_lim[static_cast<size_t>(r)]);

            st->kv_state.rollback_to(draft_pos0[static_cast<size_t>(r)]);
            st->kv_state.checkpoint();
            std::memcpy(scratch_.ms_h_cur.data() + static_cast<size_t>(r) * static_cast<size_t>(H),
                        st->last_h.data(), static_cast<size_t>(H) * sizeof(float));
            outs[b].tokens.reserve(static_cast<size_t>(k_lim[static_cast<size_t>(r)]));
        }

        std::vector<int> act_r;
        act_r.reserve(static_cast<size_t>(R));

        for (int j = 0; j < max_k_all; ++j) {
            act_r.clear();
            scratch_.ms_h_ptrs.clear();
            scratch_.ms_toks.clear();
            scratch_.ms_pos.clear();
            scratch_.ms_kv_slots.clear();
            scratch_.ms_kv_ptrs.clear();

            for (int r = 0; r < R; ++r) {
                if (!active[static_cast<size_t>(r)] || j >= k_lim[static_cast<size_t>(r)]) continue;
                const int step_pos = draft_pos0[static_cast<size_t>(r)] + j;
                int kv_slot = 0;
                if (!align_kv_for_write(ready_st[static_cast<size_t>(r)]->kv_state, step_pos, 1, kv_slot)) {
                    active[static_cast<size_t>(r)] = 0u;
                    outs[ready_b[static_cast<size_t>(r)]] = DraftResult{};
                    continue;
                }
                act_r.push_back(r);
                scratch_.ms_h_ptrs.push_back(scratch_.ms_h_cur.data() + static_cast<size_t>(r) * static_cast<size_t>(H));
                scratch_.ms_toks.push_back(tok_cur[static_cast<size_t>(r)]);
                scratch_.ms_pos.push_back(step_pos);
                scratch_.ms_kv_slots.push_back(kv_slot);
                scratch_.ms_kv_ptrs.push_back(&ready_st[static_cast<size_t>(r)]->kv_state.kv_cache);
            }

            const int n_act = static_cast<int>(act_r.size());
            if (n_act == 0) break;

            scratch_.ms_h_next.resize(static_cast<size_t>(n_act) * static_cast<size_t>(H));
            if (!run_layer_multi_slot(pool,
                                      scratch_.ms_h_ptrs.data(),
                                      scratch_.ms_toks.data(),
                                      scratch_.ms_pos.data(),
                                      scratch_.ms_kv_slots.data(),
                                      scratch_.ms_kv_ptrs.data(),
                                      n_act,
                                      tv,
                                      scratch_.ms_h_next.data(),
                                      -1)) {
                for (int a = 0; a < n_act; ++a) {
                    const int r = act_r[static_cast<size_t>(a)];
                    active[static_cast<size_t>(r)] = 0u;
                    outs[ready_b[static_cast<size_t>(r)]] = DraftResult{};
                }
                break;
            }
            for (int a = 0; a < n_act; ++a) {
                const int r = act_r[static_cast<size_t>(a)];
                ready_st[static_cast<size_t>(r)]->kv_state.cur_pos = scratch_.ms_pos[static_cast<size_t>(a)] + 1;
            }

            scratch_.ms_preds.resize(static_cast<size_t>(n_act));
            scratch_.ms_p_top1.resize(static_cast<size_t>(n_act));
            float* normed_out = nullptr;
            if (cfg_.hidden_is_normed) {
                scratch_.ms_h_normed.resize(static_cast<size_t>(n_act) * static_cast<size_t>(H));
                normed_out = scratch_.ms_h_normed.data();
            }

            project_lm_head_batch(pool,
                                  scratch_.ms_h_next.data(),
                                  n_act,
                                  tv,
                                  scratch_.ms_preds.data(),
                                  scratch_.ms_p_top1.data(),
                                  normed_out);

            for (int a = 0; a < n_act; ++a) {
                const int r = act_r[static_cast<size_t>(a)];
                const int b = ready_b[static_cast<size_t>(r)];
                const int32_t pred = scratch_.ms_preds[static_cast<size_t>(a)];
                const float   p1   = scratch_.ms_p_top1[static_cast<size_t>(a)];
                if (pred < 0 || pred >= tv.n_vocab) {
                    active[static_cast<size_t>(r)] = 0u;
                    outs[b] = DraftResult{};
                    continue;
                }

                outs[b].tokens.push_back(pred);

                const float* next_src = cfg_.hidden_is_normed
                    ? (scratch_.ms_h_normed.data() + static_cast<size_t>(a) * static_cast<size_t>(H))
                    : (scratch_.ms_h_next.data()   + static_cast<size_t>(a) * static_cast<size_t>(H));
                std::memcpy(scratch_.ms_h_cur.data() + static_cast<size_t>(r) * static_cast<size_t>(H),
                            next_src, static_cast<size_t>(H) * sizeof(float));
                tok_cur[static_cast<size_t>(r)] = pred;

                if (tv.tokenizer && tv.tokenizer->is_eos(pred)) {
                    active[static_cast<size_t>(r)] = 0u;
                } else if (conf_stop[static_cast<size_t>(r)] > 0.0f &&
                           (j + 1) >= eff_min_k[static_cast<size_t>(r)] &&
                           p1 < conf_stop[static_cast<size_t>(r)]) {
                    active[static_cast<size_t>(r)] = 0u;
                }
            }
        }

        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        for (int r = 0; r < R; ++r) {
            const int b = ready_b[static_cast<size_t>(r)];
            ready_st[static_cast<size_t>(r)]->kv_state.rollback_to(draft_pos0[static_cast<size_t>(r)]);
            outs[b].from_external = !outs[b].tokens.empty();
            outs[b].draft_ms      = elapsed_ms;
        }
    }

    bool draft_stochastic(ISpecSlotState* slot_state,
                          const SpecDraftRequest& req,
                          float temp, float top_p, int top_k,
                          std::mt19937_64& rng,
                          DraftResult& out) override {
        if (temp <= 1e-6f) {
            return draft_greedy(slot_state, req, out);
        }
        out = DraftResult{};
        if (!loaded_ || !trunk_ || req.max_k <= 0 || req.anchor_token < 0) return false;

        SpecHeadSlotState* st = slot_state ? static_cast<SpecHeadSlotState*>(slot_state) : &default_slot_;
        if (static_cast<int>(st->last_h.size()) != cfg_.n_embd ||
            st->last_h_pos < 0 ||
            st->last_h_pos != req.cur_pos - 1) {
            return false;
        }

        const TrunkDraftViews tv = make_bound_views();
        if (!tv.valid(cfg_.n_embd, has_own_lm_head())) return false;

        ScopedKvSwap kv_guard(*this, st->kv_state);
        const int draft_pos0 = st->last_h_pos + draft_pos_offset();
        const int k_lim = std::min(req.max_k, max_k_cap_);
        const float conf_stop = req.dynamic_k ? std::min(req.conf_stop, 0.58f) : 0.0f;
        const int eff_min_k = std::min(k_lim, std::max(1, req.min_k));

        rollback_to(draft_pos0);
        draft_out_.clear();
        if (!draft_k_stochastic(st->last_h.data(), req.anchor_token, draft_pos0, k_lim, tv,
                                temp, top_p, top_k, rng, draft_out_,
                                conf_stop, eff_min_k,
                                /*auto_rollback_on_exit=*/true)) {
            return false;
        }
        out.tokens        = std::move(draft_out_.tokens);
        out.distributions = std::move(draft_out_.distributions);
        out.from_external = !out.tokens.empty();
        out.draft_ms      = draft_out_.draft_ms;
        return !out.tokens.empty();
    }

    void reset() override {
        state_.reset();
        default_slot_.reset();
    }

    KvTierStats kv_stats() const override {
        if (!loaded_) return {};
        KvTierStats st = state_.kv_cache.stats();
        KvTierStats def = default_slot_.kv_stats();
        st.actual_bytes     += def.actual_bytes;
        st.fp16_equiv_bytes += def.fp16_equiv_bytes;
        st.total_tokens     += def.total_tokens;
        st.hot_tokens       += def.hot_tokens;
        st.cold_tokens      += def.cold_tokens;
        st.promoted_tokens  += def.promoted_tokens;
        st.compression_ratio = (st.actual_bytes > 0 && st.fp16_equiv_bytes > 0)
                             ? (static_cast<double>(st.fp16_equiv_bytes) / static_cast<double>(st.actual_bytes))
                             : 1.0;
        return st;
    }

    // =========================================================================
    // Unload & Load (GGUF v3 + `.omtp` v1)
    // =========================================================================
    void unload() {
        weight_packer_.clear();
        numa_arena_.clear();
        if (mmap_ptr_) {
            orochi::os_io::munmap_ro(mmap_ptr_, mmap_size_);
            mmap_ptr_ = nullptr;
            mmap_size_ = 0;
        }
        if (fd_ >= 0) {
            orochi::os_io::close_fd(fd_);
            fd_ = -1;
        }
        loaded_ = false;
        cfg_ = SpecHeadConfig{};
        num_aux_taps_ = 0;
        tensors_.clear();

        enorm_.clear();
        hnorm_.clear();
        eh_proj_bias_.clear();
        fc_bias_.clear();
        fc_norm_.clear();
        attn_norm_.clear();
        post_attn_norm_.clear();
        q_norm_.clear();
        k_norm_.clear();
        q_bias_.clear();
        k_bias_.clear();
        v_bias_.clear();
        o_bias_.clear();
        rope_freqs_.clear();
        rope_inv_freq_.clear();
        router_bias_.clear();
        sh_gate_inp_.clear();
        mtp_norm_.clear();
        d2t_.clear();

        w_fc_ = MatrixView{};
        w_eh_proj_ = MatrixView{};
        w_qkv_attn_ = MatrixView{};
        w_q_ = MatrixView{};
        w_k_ = MatrixView{};
        w_v_ = MatrixView{};
        w_o_ = MatrixView{};
        w_router_ = MatrixView{};
        w_sh_gate_ = MatrixView{};
        w_sh_up_ = MatrixView{};
        w_sh_down_ = MatrixView{};
        w_draft_lm_head_ = MatrixView{};
        own_tok_embd_ptr_ = nullptr;
        own_tok_embd_type_ = GGML_F32;
        own_tok_embd_rb_ = 0;

        has_fused_gate_up_ = false;
        exps_gate_base_ = nullptr;
        exps_up_base_ = nullptr;
        exps_down_base_ = nullptr;
        exps_packed_base_ = nullptr;
        gate_type_ = up_type_ = down_type_ = 0;
        gate_rb_ = up_rb_ = down_rb_ = 0;
        gate_exp_bytes_ = up_exp_bytes_ = down_exp_bytes_ = 0;
        packed_exp_stride_ = 0;

        state_.reset();
        default_slot_.reset();
    }

    // Optional draft-only dense repacking (`Q8_0 -> Q4_0 / Q4_K` via CpuWeightPacker).
    // Packs `fc`, `eh_proj`, `q/k/v/o_proj`, and `gate/up/down` ONLY — leaves `lm_head` (Q4_K),
    // routed experts, router, F32 norms, and I32 `d2t` 100% untouched!
    bool pack_dense_weights(CpuPackPolicy policy, CpuPool* pool = nullptr) {
        if (!loaded_ || policy == CpuPackPolicy::NONE) return true;
        weight_packer_.clear();

        std::vector<PackTarget> targets;
        targets.reserve(12);
        auto push_if = [&](MatrixView& mv, CpuWeightRole role, const char* nm) {
            if (mv.valid()) targets.push_back(PackTarget{ &mv, role, false, nm });
        };
        push_if(w_fc_,       CpuWeightRole::Attention, "spec_head.fc");
        push_if(w_eh_proj_,  CpuWeightRole::Attention, "spec_head.eh_proj");
        push_if(w_qkv_attn_, CpuWeightRole::Attention, "spec_head.attn_qkv");
        push_if(w_q_,        CpuWeightRole::Attention, "spec_head.attn_q");
        push_if(w_k_,        CpuWeightRole::Attention, "spec_head.attn_k");
        push_if(w_v_,        CpuWeightRole::Attention, "spec_head.attn_v");
        push_if(w_o_,        CpuWeightRole::Attention, "spec_head.attn_output");
        push_if(w_sh_gate_,  CpuWeightRole::SharedMlp, "spec_head.mlp_gate");
        push_if(w_sh_up_,    CpuWeightRole::SharedMlp, "spec_head.mlp_up");
        push_if(w_sh_down_,  CpuWeightRole::SharedMlp, "spec_head.mlp_down");
        // NEVER repack w_draft_lm_head_ (kept at stored Q4_K), w_router_, or routed experts!

        CpuPackConfig pcfg;
        pcfg.policy = policy;
        pcfg.evict_source_mmap = (mmap_ptr_ != nullptr && mmap_size_ > 0);
        pcfg.n_threads = fallback_threads_;

        std::vector<MmapRange> ranges;
        if (mmap_ptr_ && mmap_size_ > 0) {
            ranges.push_back(MmapRange{ mmap_ptr_, mmap_size_ });
        }
        return weight_packer_.pack_weights(targets, pcfg, pool, ranges);
    }

    bool load(const std::string& path,
              int max_ctx_req = 262144,
              int fallback_threads = 0,
              CpuPackPolicy dense_pack_policy = CpuPackPolicy::NONE,
              CpuPool* pack_pool = nullptr,
              const char* numa_override = nullptr) {
        unload();

        const int fd = orochi::os_io::open_ro(path.c_str());
        if (fd < 0) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Cannot open %s\n", path.c_str());
            return false;
        }
        uint64_t fsz64 = 0;
        if (!orochi::os_io::fstat_size(fd, fsz64) || fsz64 < 24ULL) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] File too small or unreadable: %s\n", path.c_str());
            orochi::os_io::close_fd(fd);
            return false;
        }
        const size_t fsz = static_cast<size_t>(fsz64);
        const uint8_t* mp = orochi::os_io::mmap_ro(fd, fsz);
        if (!mp) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] mmap_ro failed for %s (size=%zu)\n", path.c_str(), fsz);
            orochi::os_io::close_fd(fd);
            return false;
        }
        fd_ = fd;
        mmap_ptr_ = mp;
        mmap_size_ = fsz;

        bool parsed = false;
        bool explicit_fusion_mode = false;
        if (std::memcmp(mp, "GGUF", 4) == 0) {
            parsed = parse_gguf_v3_mmap(mp, fsz64, explicit_fusion_mode);
        } else if (std::memcmp(mp, OMTP_MAGIC, 4) == 0) {
            parsed = parse_omtp_v1_mmap(mp, fsz64);
        } else {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Unknown file magic in %s (expected 'GGUF' or 'OMTP')\n",
                         path.c_str());
        }
        if (!parsed) {
            unload();
            return false;
        }

        orochi::os_io::madvise_willneed(mmap_ptr_, mmap_size_);

        // 1. Discover attention projections early so tensor shapes unambiguously detect 2H-wide EAGLE-3!
        w_qkv_attn_ = make_mat_view_any({"mtp.attn_qkv.weight", "layers.0.self_attn.qkv_proj.weight",
                                         "midlayer.self_attn.qkv_proj.weight", "attn_qkv.weight"});
        if (!w_qkv_attn_.valid()) {
            w_q_ = make_mat_view_any({"mtp.attn_q.weight", "mtp.layers.0.self_attn.q_proj.weight",
                                      "layers.0.self_attn.q_proj.weight", "midlayer.self_attn.q_proj.weight",
                                      "attn_q.weight"});
            w_k_ = make_mat_view_any({"mtp.attn_k.weight", "mtp.layers.0.self_attn.k_proj.weight",
                                      "layers.0.self_attn.k_proj.weight", "midlayer.self_attn.k_proj.weight",
                                      "attn_k.weight"});
            w_v_ = make_mat_view_any({"mtp.attn_v.weight", "mtp.layers.0.self_attn.v_proj.weight",
                                      "layers.0.self_attn.v_proj.weight", "midlayer.self_attn.v_proj.weight",
                                      "attn_v.weight"});
        }
        w_o_ = make_mat_view_any({"mtp.attn_output.weight", "mtp.layers.0.self_attn.o_proj.weight",
                                  "layers.0.self_attn.o_proj.weight", "midlayer.self_attn.o_proj.weight",
                                  "attn_output.weight"});
        if (cfg_.n_embd <= 0 && w_o_.valid()) cfg_.n_embd = w_o_.N;

        // Probe multi-tap `fc.weight` vs 1-tap `eh_proj`
        const MatrixView raw_fc = make_mat_view_any({"fc.weight", "spec_head.fc.weight"});
        const MatrixView raw_eh = make_mat_view_any({"mtp.eh_proj.weight", "mtp.fc.weight",
                                                     "eh_proj.weight", "nextn.eh_proj.weight"});
        if (cfg_.n_embd <= 0 && raw_fc.valid()) cfg_.n_embd = raw_fc.N;
        if (cfg_.n_embd <= 0 && raw_eh.valid()) cfg_.n_embd = raw_eh.N;

        const int attn_in_k = w_qkv_attn_.valid() ? w_qkv_attn_.K : (w_q_.valid() ? w_q_.K : 0);
        if (!explicit_fusion_mode) {
            if (cfg_.n_embd > 0 && attn_in_k == cfg_.n_embd * 2) {
                cfg_.fusion_mode = SpecFusionMode::MultiTapFcMidConcat2H;
            } else if (raw_fc.valid() && raw_eh.valid() && cfg_.n_embd > 0 && raw_fc.K >= cfg_.n_embd * 2) {
                cfg_.fusion_mode = SpecFusionMode::MultiTapFcPreAttn2H;
            } else {
                cfg_.fusion_mode = SpecFusionMode::PreAttnConcat2H;
            }
        }

        // EAGLE-3 / MultiTapFc heads operate on raw unscaled embeddings (1.0f) and un-softcapped
        // draft lm_head logits (0.0f) unless explicitly overridden via GGUF metadata KVs.
        if (cfg_.fusion_mode == SpecFusionMode::MultiTapFcMidConcat2H ||
            cfg_.fusion_mode == SpecFusionMode::MultiTapFcPreAttn2H) {
            if (!cfg_.has_embed_scale_override) {
                cfg_.has_embed_scale_override = true;
                cfg_.embed_scale = 1.0f;
            }
            if (!cfg_.has_softcap_override) {
                cfg_.has_softcap_override = true;
                cfg_.final_logit_softcapping = 0.0f;
            }
        }

        const int H = cfg_.n_embd;
        if (H <= 0) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Could not determine embedding_length H\n");
            unload();
            return false;
        }

        // 2. Bind fusion weights & pre-layer norms according to SpecFusionMode
        if (cfg_.fusion_mode == SpecFusionMode::MultiTapFcMidConcat2H) {
            w_fc_ = raw_fc.valid() ? raw_fc : raw_eh;
            read_tensor_f32_any({"fc.bias", "spec_head.fc.bias"}, fc_bias_, false);
            read_tensor_f32_any({"fc_norm.weight", "spec_head.fc_norm.weight"}, fc_norm_, cfg_.norm_plus_one);
            if (!w_fc_.valid() || w_fc_.N != H || (w_fc_.K % H) != 0 || w_fc_.K < H) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] Invalid EAGLE-3 fc.weight (got K=%d N=%d, H=%d)\n",
                             w_fc_.K, w_fc_.N, H);
                unload();
                return false;
            }
            num_aux_taps_ = w_fc_.K / H;
            if (!cfg_.aux_layer_ids.empty() && static_cast<int>(cfg_.aux_layer_ids.size()) != num_aux_taps_) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] aux_layer_ids count (%zu) != fc.K/H (%d)\n",
                             cfg_.aux_layer_ids.size(), num_aux_taps_);
                unload();
                return false;
            }

            // EAGLE-3 midlayer norms: input_layernorm (embeds) + hidden_norm (hidden_states)
            if (!read_tensor_f32_any({"layers.0.input_layernorm.weight", "midlayer.input_layernorm.weight",
                                      "mtp.enorm.weight", "enorm.weight"},
                                     enorm_, cfg_.norm_plus_one)) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] Missing EAGLE-3 input_layernorm.weight\n");
                unload();
                return false;
            }
            if (!read_tensor_f32_any({"layers.0.hidden_norm.weight", "midlayer.hidden_norm.weight",
                                      "mtp.hnorm.weight", "hnorm.weight"},
                                     hnorm_, cfg_.norm_plus_one)) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] Missing EAGLE-3 hidden_norm.weight\n");
                unload();
                return false;
            }
        } else {
            if (cfg_.fusion_mode == SpecFusionMode::MultiTapFcPreAttn2H) {
                w_fc_ = raw_fc;
                read_tensor_f32_any({"fc.bias", "spec_head.fc.bias"}, fc_bias_, false);
                read_tensor_f32_any({"fc_norm.weight", "spec_head.fc_norm.weight"}, fc_norm_, cfg_.norm_plus_one);
                if (!w_fc_.valid() || w_fc_.N != H || (w_fc_.K % H) != 0 || w_fc_.K < H) {
                    std::fprintf(stderr, "[OROCHI-SPEC ERR] Invalid multi-tap fc.weight (K=%d N=%d H=%d)\n",
                                 w_fc_.K, w_fc_.N, H);
                    unload();
                    return false;
                }
                num_aux_taps_ = w_fc_.K / H;
            }

            read_tensor_f32_any({"mtp.enorm.weight", "mtp.pre_fc_norm_embedding.weight",
                                 "enorm.weight", "nextn.enorm.weight"}, enorm_, cfg_.norm_plus_one);
            read_tensor_f32_any({"mtp.hnorm.weight", "mtp.pre_fc_norm_hidden.weight",
                                 "hnorm.weight", "nextn.hnorm.weight"}, hnorm_, cfg_.norm_plus_one);
            w_eh_proj_ = raw_eh;
            read_tensor_f32_any({"mtp.eh_proj.bias", "mtp.fc.bias", "eh_proj.bias"}, eh_proj_bias_, false);

            if (!w_eh_proj_.valid() || w_eh_proj_.K != H * 2 || w_eh_proj_.N != H) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] Invalid or missing eh_proj/fc (got K=%d N=%d, expected K=%d N=%d)\n",
                             w_eh_proj_.K, w_eh_proj_.N, H * 2, H);
                unload();
                return false;
            }
            if (!read_tensor_f32_any({"mtp.attn_norm.weight", "mtp.layers.0.input_layernorm.weight",
                                      "layers.0.input_layernorm.weight",
                                      "attn_norm.weight", "input_layernorm.weight"},
                                     attn_norm_, cfg_.norm_plus_one)) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] Missing attn_norm / input_layernorm weight\n");
                unload();
                return false;
            }
        }

        if (!read_tensor_f32_any({"mtp.post_attention_norm.weight", "mtp.ffn_norm.weight",
                                  "mtp.layers.0.post_attention_layernorm.weight",
                                  "layers.0.post_attention_layernorm.weight",
                                  "midlayer.post_attention_layernorm.weight",
                                  "post_attention_norm.weight", "ffn_norm.weight"},
                                 post_attn_norm_, cfg_.norm_plus_one)) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Missing post_attention_norm / post_attention_layernorm weight\n");
            unload();
            return false;
        }

        // 3. Validate attention projections & geometry
        const int expected_attn_k = (cfg_.fusion_mode == SpecFusionMode::MultiTapFcMidConcat2H) ? (2 * H) : H;
        if (w_qkv_attn_.valid()) {
            if (w_qkv_attn_.K != expected_attn_k) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] attn_qkv K=%d != expected %d\n", w_qkv_attn_.K, expected_attn_k);
                unload();
                return false;
            }
        } else {
            if (!w_q_.valid() || !w_k_.valid()) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] Missing attention Q/K weights\n");
                unload();
                return false;
            }
            if (w_q_.K != expected_attn_k || w_k_.K != expected_attn_k ||
                (w_v_.valid() && w_v_.K != expected_attn_k)) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] Attention Q/K/V K mismatch (got q=%d k=%d, expected %d)\n",
                             w_q_.K, w_k_.K, expected_attn_k);
                unload();
                return false;
            }
            if (cfg_.head_dim <= 0 && cfg_.n_head > 0) cfg_.head_dim = H / cfg_.n_head;
            if (cfg_.head_dim > 0 && (w_k_.N % cfg_.head_dim) == 0) {
                cfg_.n_head_kv = w_k_.N / cfg_.head_dim;
            }
            if (cfg_.n_head > 0 && cfg_.head_dim > 0 && w_q_.N == cfg_.n_head * cfg_.head_dim * 2) {
                cfg_.has_q_gate = true;
            }
        }
        if (!w_o_.valid()) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Missing attn_output / o_proj weight\n");
            unload();
            return false;
        }
        if (cfg_.n_head <= 0 || cfg_.n_head_kv <= 0 || cfg_.head_dim <= 0) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Invalid attention geometry (nH=%d nKV=%d hd=%d)\n",
                         cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim);
            unload();
            return false;
        }
        if (cfg_.n_rot <= 0) cfg_.n_rot = cfg_.head_dim;

        // Optional attention biases & QK-norms
        read_tensor_f32_any({"mtp.attn_q.bias", "mtp.layers.0.self_attn.q_proj.bias",
                             "layers.0.self_attn.q_proj.bias", "attn_q.bias"}, q_bias_, false);
        read_tensor_f32_any({"mtp.attn_k.bias", "mtp.layers.0.self_attn.k_proj.bias",
                             "layers.0.self_attn.k_proj.bias", "attn_k.bias"}, k_bias_, false);
        read_tensor_f32_any({"mtp.attn_v.bias", "mtp.layers.0.self_attn.v_proj.bias",
                             "layers.0.self_attn.v_proj.bias", "attn_v.bias"}, v_bias_, false);
        read_tensor_f32_any({"mtp.attn_output.bias", "mtp.layers.0.self_attn.o_proj.bias",
                             "layers.0.self_attn.o_proj.bias", "attn_output.bias"}, o_bias_, false);

        const bool got_qn = read_tensor_f32_any({"mtp.attn_q_norm.weight", "mtp.layers.0.self_attn.q_norm.weight",
                                                 "layers.0.self_attn.q_norm.weight", "attn_q_norm.weight"},
                                                q_norm_, cfg_.norm_plus_one);
        const bool got_kn = read_tensor_f32_any({"mtp.attn_k_norm.weight", "mtp.layers.0.self_attn.k_norm.weight",
                                                 "layers.0.self_attn.k_norm.weight", "attn_k_norm.weight"},
                                                k_norm_, cfg_.norm_plus_one);
        if (got_qn || got_kn) cfg_.has_qk_norm = true;

        read_tensor_f32_any({"mtp.rope_freqs.weight", "rope_freqs.weight"}, rope_freqs_, false);

        // Precompute RoPE inverse frequencies once at load time (zero per-step std::pow!)
        {
            const float* rfreqs = rope_freqs_.empty() ? nullptr : rope_freqs_.data();
            const int rd = (rfreqs != nullptr)
                         ? cfg_.head_dim
                         : std::min(cfg_.head_dim, (cfg_.n_rot > 0) ? cfg_.n_rot : cfg_.head_dim);
            const int half = rd >> 1;
            rope_inv_freq_.resize(static_cast<size_t>(half));
            for (int d = 0; d < half; ++d) {
                float inv_f = std::pow(cfg_.rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rd));
                if (rfreqs) {
                    const float rf = rfreqs[d];
                    if (!std::isfinite(rf) || rf <= 0.0f || rf > 1e8f) {
                        rope_inv_freq_[static_cast<size_t>(d)] = 0.0f;
                        continue;
                    }
                    inv_f /= rf;
                }
                rope_inv_freq_[static_cast<size_t>(d)] = inv_f;
            }
        }

        // 4. FFN / MoE weights
        w_router_ = make_mat_view_any({"mtp.ffn_gate_inp.weight", "mtp.layers.0.mlp.gate.weight",
                                       "layers.0.mlp.gate.weight", "ffn_gate_inp.weight"});
        const bool got_rbias = read_tensor_f32_any({"mtp.ffn_exp_probs_b.bias", "mtp.exp_probs_b.bias",
                                                    "exp_probs_b.bias", "mtp.ffn_gate_inp.bias",
                                                    "mtp.layers.0.mlp.gate.e_score_correction_bias"},
                                                   router_bias_, false);
        if (got_rbias && !router_bias_.empty()) {
            // Presence of e_score_correction_bias implies sigmoid routing when not explicitly overridden
            if (!cfg_.router_sigmoid && cfg_.loaded_from_gguf) cfg_.router_sigmoid = true;
        }

        if (w_router_.valid() && (cfg_.n_expert > 1 || w_router_.N > 1)) {
            if (cfg_.n_expert <= 0) cfg_.n_expert = w_router_.N;
            cfg_.is_moe = true;
            if (cfg_.n_expert_used <= 0) cfg_.n_expert_used = 1;

            const TensorEntry* d_gu = find_tensor_any({"mtp.ffn_gate_up_exps.weight",
                                                       "mtp.layers.0.mlp.experts.gate_up_proj",
                                                       "ffn_gate_up_exps.weight"});
            const TensorEntry* d_dn = find_tensor_any({"mtp.ffn_down_exps.weight",
                                                       "mtp.layers.0.mlp.experts.down_proj",
                                                       "ffn_down_exps.weight"});
            if (d_gu && d_dn) {
                if (cfg_.n_ff_exp <= 0 && d_gu->n_dims >= 2) cfg_.n_ff_exp = static_cast<int>(d_gu->dims[1] / 2);
                has_fused_gate_up_ = true;
                exps_packed_base_  = mmap_ptr_ + d_gu->data_offset;
                exps_down_base_    = mmap_ptr_ + d_dn->data_offset;
                gate_type_ = up_type_ = d_gu->ggml_type;
                down_type_ = d_dn->ggml_type;
                gate_rb_ = up_rb_ = quant_row_bytes(gate_type_, H);
                down_rb_ = quant_row_bytes(down_type_, cfg_.n_ff_exp);
                gate_exp_bytes_ = up_exp_bytes_ = gate_rb_ * static_cast<size_t>(cfg_.n_ff_exp);
                down_exp_bytes_ = down_rb_ * static_cast<size_t>(H);
                packed_exp_stride_ = gate_exp_bytes_ * 2ULL;
                const size_t need_gu = packed_exp_stride_ * static_cast<size_t>(cfg_.n_expert);
                const size_t need_dn = down_exp_bytes_ * static_cast<size_t>(cfg_.n_expert);
                if (d_gu->nbytes < need_gu || d_dn->nbytes < need_dn) {
                    std::fprintf(stderr, "[OROCHI-SPEC ERR] Fused MoE tensor byte size mismatch\n");
                    unload();
                    return false;
                }
            } else {
                const TensorEntry* d_g = find_tensor_any({"mtp.ffn_gate_exps.weight", "ffn_gate_exps.weight"});
                const TensorEntry* d_u = find_tensor_any({"mtp.ffn_up_exps.weight", "ffn_up_exps.weight"});
                if (!d_g || !d_u || !d_dn) {
                    std::fprintf(stderr, "[OROCHI-SPEC ERR] Missing MoE expert tensors (split or fused)\n");
                    unload();
                    return false;
                }
                if (cfg_.n_ff_exp <= 0 && d_g->n_dims >= 2) cfg_.n_ff_exp = static_cast<int>(d_g->dims[1]);
                has_fused_gate_up_ = false;
                exps_gate_base_ = mmap_ptr_ + d_g->data_offset;
                exps_up_base_   = mmap_ptr_ + d_u->data_offset;
                exps_down_base_ = mmap_ptr_ + d_dn->data_offset;
                gate_type_ = d_g->ggml_type;
                up_type_   = d_u->ggml_type;
                down_type_ = d_dn->ggml_type;
                gate_rb_   = quant_row_bytes(gate_type_, H);
                up_rb_     = quant_row_bytes(up_type_,   H);
                down_rb_   = quant_row_bytes(down_type_, cfg_.n_ff_exp);
                gate_exp_bytes_ = gate_rb_ * static_cast<size_t>(cfg_.n_ff_exp);
                up_exp_bytes_   = up_rb_   * static_cast<size_t>(cfg_.n_ff_exp);
                down_exp_bytes_ = down_rb_ * static_cast<size_t>(H);
                if (d_g->nbytes < gate_exp_bytes_ * static_cast<size_t>(cfg_.n_expert) ||
                    d_u->nbytes < up_exp_bytes_   * static_cast<size_t>(cfg_.n_expert) ||
                    d_dn->nbytes < down_exp_bytes_ * static_cast<size_t>(cfg_.n_expert)) {
                    std::fprintf(stderr, "[OROCHI-SPEC ERR] Split MoE tensor byte size mismatch\n");
                    unload();
                    return false;
                }
            }
        } else {
            cfg_.is_moe = false;
        }

        // Shared expert (MoE) OR Dense MLP (!is_moe, including EAGLE-3 `layers.0.mlp.{gate,up,down}_proj.weight`)
        w_sh_gate_ = make_mat_view_any({"mtp.ffn_gate_shexp.weight",
                                        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                                        "layers.0.mlp.gate_proj.weight",
                                        "midlayer.mlp.gate_proj.weight",
                                        "ffn_gate_shexp.weight",
                                        "mtp.ffn_gate.weight", "ffn_gate.weight"});
        w_sh_up_   = make_mat_view_any({"mtp.ffn_up_shexp.weight",
                                        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
                                        "layers.0.mlp.up_proj.weight",
                                        "midlayer.mlp.up_proj.weight",
                                        "ffn_up_shexp.weight",
                                        "mtp.ffn_up.weight", "ffn_up.weight"});
        w_sh_down_ = make_mat_view_any({"mtp.ffn_down_shexp.weight",
                                        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
                                        "layers.0.mlp.down_proj.weight",
                                        "midlayer.mlp.down_proj.weight",
                                        "ffn_down_shexp.weight",
                                        "mtp.ffn_down.weight", "ffn_down.weight"});
        cfg_.has_shared_expert = w_sh_gate_.valid() && w_sh_up_.valid() && w_sh_down_.valid();
        if (cfg_.has_shared_expert && cfg_.n_ff_shared <= 0) {
            cfg_.n_ff_shared = w_sh_gate_.N;
        }
        read_tensor_f32_any({"mtp.ffn_gate_inp_shexp.weight",
                             "mtp.layers.0.mlp.shared_expert_gate.weight",
                             "ffn_gate_inp_shexp.weight"}, sh_gate_inp_, false);

        if (!cfg_.is_moe && !cfg_.has_shared_expert) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Spec head has neither MoE experts nor dense/shared FFN\n");
            unload();
            return false;
        }

        // 5. Optional own final RMSNorm + optional compact draft LM head + `d2t` vocab LUT
        if (read_tensor_f32_any({"mtp.norm.weight", "mtp.shared_head.norm.weight",
                                 "mtp.output_norm.weight", "nextn.shared_head_norm.weight",
                                 "norm.weight"},
                                mtp_norm_, cfg_.norm_plus_one)) {
            cfg_.has_mtp_final_norm = true;
        }

        w_draft_lm_head_ = make_mat_view_any({"lm_head.weight", "draft_lm_head.weight", "spec_head.lm_head.weight"});
        if (w_draft_lm_head_.valid()) {
            if (w_draft_lm_head_.K != H) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] draft lm_head K=%d != H=%d\n", w_draft_lm_head_.K, H);
                unload();
                return false;
            }
            cfg_.has_own_lm_head = true;
            if (cfg_.draft_vocab_size <= 0) cfg_.draft_vocab_size = w_draft_lm_head_.N;
        }

        read_tensor_i32_any({"d2t", "spec_head.d2t"}, d2t_);
        if (!d2t_.empty() && w_draft_lm_head_.valid() &&
            static_cast<int>(d2t_.size()) != w_draft_lm_head_.N) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] d2t length (%zu) != draft lm_head rows (%d)\n",
                         d2t_.size(), w_draft_lm_head_.N);
            unload();
            return false;
        }

        // 6. Initialize isolated 1-layer KV cache & optional dense weight repacking
        max_ctx_ = std::max(64, std::min(1048576, max_ctx_req));
        state_.init(max_ctx_, cfg_.n_head_kv, cfg_.head_dim);
        default_slot_.init(max_ctx_, cfg_.n_head_kv, cfg_.head_dim);
        fallback_threads_ = fallback_threads;
        loaded_ = true;

        if (dense_pack_policy != CpuPackPolicy::NONE) {
            if (!pack_dense_weights(dense_pack_policy, pack_pool)) {
                unload();
                return false;
            }
        }
        materialize_numa(pack_pool, numa_override);

        return true;
    }

    // Zero-copy attachment directly to an embedded trailing NextN/MTP block (`blk.{n_layer}.*` +
    // `blk.{n_layer}.nextn.*`) already mmapped inside `trunk` (ZERO extra file opens / mmaps / RAM!).
    // Works seamlessly across both single-file and multi-shard GGUFs (e.g. 2-shard GLM-4.5-Air).
    bool load_embedded(const CpuMoeEngine& trunk,
                       int max_ctx_req = 262144,
                       int fallback_threads = 0,
                       CpuPackPolicy dense_pack_policy = CpuPackPolicy::NONE,
                       CpuPool* pack_pool = nullptr,
                       int trailing_offset = 0,
                       const char* numa_override = nullptr) {
        unload();
        if (!trunk.is_loaded() || trailing_offset < 0 || trailing_offset >= trunk.trailing_block_count()) {
            return false;
        }

        const auto& tcfg = trunk.config();
        const int il = tcfg.n_layer + trailing_offset;
        const std::string p = "blk." + std::to_string(il) + ".";

        cfg_ = SpecHeadConfig{};
        cfg_.arch                  = tcfg.arch;
        cfg_.family                = "mtp";
        cfg_.model_name            = tcfg.model_name + " [blk." + std::to_string(il) + ".nextn]";
        cfg_.loaded_from_gguf      = true;
        cfg_.fusion_mode           = SpecFusionMode::PreAttnConcat2H;
        cfg_.n_embd                = tcfg.n_embd;
        cfg_.n_head                = tcfg.n_head;
        cfg_.n_head_kv             = tcfg.n_head_kv;
        cfg_.head_dim              = tcfg.head_dim;
        cfg_.n_rot                 = (tcfg.n_rot > 0) ? tcfg.n_rot : tcfg.head_dim;
        cfg_.rope_theta            = (tcfg.rope_freq_base > 0.0f) ? tcfg.rope_freq_base : 1000000.0f;
        cfg_.rms_eps               = (tcfg.rms_eps > 0.0f) ? tcfg.rms_eps : 1e-5f;
        cfg_.n_expert              = tcfg.n_expert;
        cfg_.n_expert_used         = tcfg.n_expert_used;
        cfg_.n_ff_exp              = tcfg.n_ff_exp;
        cfg_.n_ff_shared           = tcfg.n_ff_shexp;
        cfg_.n_vocab               = tcfg.n_vocab;
        cfg_.n_mtp_layers          = std::max(1, trunk.trailing_block_count());
        cfg_.routed_scaling_factor = (tcfg.routed_scaling_factor != 0.0f) ? tcfg.routed_scaling_factor : 1.0f;
        cfg_.attn_scale_override   = tcfg.attn_scale_override;
        cfg_.use_gelu              = tcfg.use_gelu;
        cfg_.norm_topk_prob        = tcfg.norm_topk_prob;
        cfg_.router_sigmoid        = tcfg.router_sigmoid;
        cfg_.rope_interleaved      = false;
        cfg_.norm_plus_one         = false;
        cfg_.concat_hn_first       = false; // NextN/GLM-4.5: concat([enorm(e), hnorm(h)])
        cfg_.hidden_is_normed      = true;  // Trunk passes post-output_norm & recycles post-shared_head_norm
        cfg_.capture_final_normed  = true;
        cfg_.capture_final_raw     = false;

        const int H = cfg_.n_embd;
        if (H <= 0 || cfg_.n_head <= 0 || cfg_.n_head_kv <= 0 || cfg_.head_dim <= 0) {
            unload();
            return false;
        }

        // 1. NextN fusion tensors (`enorm`, `hnorm`, `eh_proj`, optional own `embed_tokens`)
        if (!trunk.read_gguf_tensor_f32(p + "nextn.enorm.weight", enorm_) ||
            !trunk.read_gguf_tensor_f32(p + "nextn.hnorm.weight", hnorm_)) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s missing nextn.enorm/hnorm\n", p.c_str());
            unload();
            return false;
        }
        w_eh_proj_ = trunk.gguf_mat_view(p + "nextn.eh_proj.weight");
        trunk.read_gguf_tensor_f32(p + "nextn.eh_proj.bias", eh_proj_bias_);
        if (!w_eh_proj_.valid() || w_eh_proj_.K != H * 2 || w_eh_proj_.N != H) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s invalid nextn.eh_proj (K=%d N=%d H=%d)\n",
                         p.c_str(), w_eh_proj_.K, w_eh_proj_.N, H);
            unload();
            return false;
        }
        if (const auto* et = trunk.find_gguf_tensor(p + "nextn.embed_tokens.weight")) {
            if (et->dims.size() >= 2 && et->dims[0] == H && et->dims[1] >= tcfg.n_vocab) {
                own_tok_embd_ptr_  = trunk.gguf_tensor_ptr(*et);
                own_tok_embd_type_ = et->ggml_type;
                own_tok_embd_rb_   = quant_row_bytes(et->ggml_type, H);
            }
        }

        // 2. Attention norms, projections, optional Q/K/V/O biases & QK-norms
        if (!trunk.read_gguf_tensor_f32(p + "attn_norm.weight", attn_norm_) ||
            !trunk.read_gguf_tensor_f32(p + "post_attention_norm.weight", post_attn_norm_)) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s missing attn_norm/post_attention_norm\n", p.c_str());
            unload();
            return false;
        }
        w_qkv_attn_ = trunk.gguf_mat_view(p + "attn_qkv.weight");
        if (!w_qkv_attn_.valid()) {
            w_q_ = trunk.gguf_mat_view(p + "attn_q.weight");
            w_k_ = trunk.gguf_mat_view(p + "attn_k.weight");
            w_v_ = trunk.gguf_mat_view(p + "attn_v.weight");
            if (!w_q_.valid() || !w_k_.valid() || w_q_.K != H || w_k_.K != H ||
                (w_v_.valid() && w_v_.K != H)) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s invalid Q/K/V projections\n", p.c_str());
                unload();
                return false;
            }
            if (cfg_.head_dim > 0 && (w_k_.N % cfg_.head_dim) == 0) {
                cfg_.n_head_kv = w_k_.N / cfg_.head_dim;
            }
            if (w_q_.N == cfg_.n_head * cfg_.head_dim * 2) {
                cfg_.has_q_gate = true;
            }
        } else if (w_qkv_attn_.K != H) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s attn_qkv K=%d != H=%d\n", p.c_str(), w_qkv_attn_.K, H);
            unload();
            return false;
        }
        w_o_ = trunk.gguf_mat_view(p + "attn_output.weight");
        if (!w_o_.valid()) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s missing attn_output.weight\n", p.c_str());
            unload();
            return false;
        }
        trunk.read_gguf_tensor_f32(p + "attn_q.bias", q_bias_);
        trunk.read_gguf_tensor_f32(p + "attn_k.bias", k_bias_);
        trunk.read_gguf_tensor_f32(p + "attn_v.bias", v_bias_);
        trunk.read_gguf_tensor_f32(p + "attn_output.bias", o_bias_);
        const bool got_qn = trunk.read_gguf_tensor_f32(p + "attn_q_norm.weight", q_norm_);
        const bool got_kn = trunk.read_gguf_tensor_f32(p + "attn_k_norm.weight", k_norm_);
        if (got_qn || got_kn) cfg_.has_qk_norm = true;

        trunk.read_gguf_tensor_f32(p + "rope_freqs.weight", rope_freqs_);
        {
            const float* rfreqs = rope_freqs_.empty() ? nullptr : rope_freqs_.data();
            const int rd = (rfreqs != nullptr)
                         ? cfg_.head_dim
                         : std::min(cfg_.head_dim, (cfg_.n_rot > 0) ? cfg_.n_rot : cfg_.head_dim);
            const int half = rd >> 1;
            rope_inv_freq_.resize(static_cast<size_t>(half));
            for (int d = 0; d < half; ++d) {
                float inv_f = std::pow(cfg_.rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rd));
                if (rfreqs) {
                    const float rf = rfreqs[d];
                    if (!std::isfinite(rf) || rf <= 0.0f || rf > 1e8f) {
                        rope_inv_freq_[static_cast<size_t>(d)] = 0.0f;
                        continue;
                    }
                    inv_f /= rf;
                }
                rope_inv_freq_[static_cast<size_t>(d)] = inv_f;
            }
        }

        // 3. FFN / Sparse-MoE weights (zero-copy into trunk shard mmaps!)
        w_router_ = trunk.gguf_mat_view(p + "ffn_gate_inp.weight");
        const bool got_rbias = trunk.read_gguf_tensor_f32(p + "exp_probs_b.bias", router_bias_) ||
                               trunk.read_gguf_tensor_f32(p + "ffn_exp_probs_b.bias", router_bias_) ||
                               trunk.read_gguf_tensor_f32(p + "ffn_gate_inp.bias", router_bias_);
        if (got_rbias && !router_bias_.empty()) {
            cfg_.router_sigmoid = true;
        }
        if (w_router_.valid() && (cfg_.n_expert > 1 || w_router_.N > 1)) {
            if (cfg_.n_expert <= 0) cfg_.n_expert = w_router_.N;
            cfg_.is_moe = true;
            if (cfg_.n_expert_used <= 0) cfg_.n_expert_used = 1;

            const auto* d_gu = trunk.find_gguf_tensor(p + "ffn_gate_up_exps.weight");
            const auto* d_dn = trunk.find_gguf_tensor(p + "ffn_down_exps.weight");
            if (d_gu && d_dn) {
                if (cfg_.n_ff_exp <= 0 && d_gu->dims.size() >= 2) cfg_.n_ff_exp = static_cast<int>(d_gu->dims[1] / 2);
                has_fused_gate_up_ = true;
                exps_packed_base_  = trunk.gguf_tensor_ptr(*d_gu);
                exps_down_base_    = trunk.gguf_tensor_ptr(*d_dn);
                gate_type_ = up_type_ = d_gu->ggml_type;
                down_type_ = d_dn->ggml_type;
                gate_rb_ = up_rb_ = quant_row_bytes(gate_type_, H);
                down_rb_ = quant_row_bytes(down_type_, cfg_.n_ff_exp);
                gate_exp_bytes_ = up_exp_bytes_ = gate_rb_ * static_cast<size_t>(cfg_.n_ff_exp);
                down_exp_bytes_ = down_rb_ * static_cast<size_t>(H);
                packed_exp_stride_ = gate_exp_bytes_ * 2ULL;
                if (!exps_packed_base_ || !exps_down_base_ ||
                    d_gu->nbytes < packed_exp_stride_ * static_cast<size_t>(cfg_.n_expert) ||
                    d_dn->nbytes < down_exp_bytes_ * static_cast<size_t>(cfg_.n_expert)) {
                    std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s fused MoE size mismatch\n", p.c_str());
                    unload();
                    return false;
                }
            } else {
                const auto* d_g = trunk.find_gguf_tensor(p + "ffn_gate_exps.weight");
                const auto* d_u = trunk.find_gguf_tensor(p + "ffn_up_exps.weight");
                if (!d_g || !d_u || !d_dn) {
                    std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s missing MoE expert tensors\n", p.c_str());
                    unload();
                    return false;
                }
                if (cfg_.n_ff_exp <= 0 && d_g->dims.size() >= 2) cfg_.n_ff_exp = static_cast<int>(d_g->dims[1]);
                has_fused_gate_up_ = false;
                exps_gate_base_ = trunk.gguf_tensor_ptr(*d_g);
                exps_up_base_   = trunk.gguf_tensor_ptr(*d_u);
                exps_down_base_ = trunk.gguf_tensor_ptr(*d_dn);
                gate_type_ = d_g->ggml_type;
                up_type_   = d_u->ggml_type;
                down_type_ = d_dn->ggml_type;
                gate_rb_   = quant_row_bytes(gate_type_, H);
                up_rb_     = quant_row_bytes(up_type_,   H);
                down_rb_   = quant_row_bytes(down_type_, cfg_.n_ff_exp);
                gate_exp_bytes_ = gate_rb_ * static_cast<size_t>(cfg_.n_ff_exp);
                up_exp_bytes_   = up_rb_   * static_cast<size_t>(cfg_.n_ff_exp);
                down_exp_bytes_ = down_rb_ * static_cast<size_t>(H);
                if (!exps_gate_base_ || !exps_up_base_ || !exps_down_base_ ||
                    d_g->nbytes  < gate_exp_bytes_ * static_cast<size_t>(cfg_.n_expert) ||
                    d_u->nbytes  < up_exp_bytes_   * static_cast<size_t>(cfg_.n_expert) ||
                    d_dn->nbytes < down_exp_bytes_ * static_cast<size_t>(cfg_.n_expert)) {
                    std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s split MoE size mismatch\n", p.c_str());
                    unload();
                    return false;
                }
            }
        } else {
            cfg_.is_moe = false;
        }

        // Shared expert (MoE) or dense FFN
        w_sh_gate_ = trunk.gguf_mat_view(p + "ffn_gate_shexp.weight");
        w_sh_up_   = trunk.gguf_mat_view(p + "ffn_up_shexp.weight");
        w_sh_down_ = trunk.gguf_mat_view(p + "ffn_down_shexp.weight");
        if (!w_sh_gate_.valid() && !cfg_.is_moe) {
            w_sh_gate_ = trunk.gguf_mat_view(p + "ffn_gate.weight");
            w_sh_up_   = trunk.gguf_mat_view(p + "ffn_up.weight");
            w_sh_down_ = trunk.gguf_mat_view(p + "ffn_down.weight");
        }
        cfg_.has_shared_expert = w_sh_gate_.valid() && w_sh_up_.valid() && w_sh_down_.valid();
        if (cfg_.has_shared_expert) cfg_.n_ff_shared = w_sh_gate_.N;
        trunk.read_gguf_tensor_f32(p + "ffn_gate_inp_shexp.weight", sh_gate_inp_);
        if (!cfg_.is_moe && !cfg_.has_shared_expert) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s has neither MoE nor dense FFN\n", p.c_str());
            unload();
            return false;
        }

        // 4. Optional own final norm & LM head (`nextn.shared_head_norm.weight`, `nextn.shared_head_head.weight`)
        if (trunk.read_gguf_tensor_f32(p + "nextn.shared_head_norm.weight", mtp_norm_)) {
            cfg_.has_mtp_final_norm = true;
        }
        w_draft_lm_head_ = trunk.gguf_mat_view(p + "nextn.shared_head_head.weight");
        if (w_draft_lm_head_.valid()) {
            if (w_draft_lm_head_.K != H) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] Embedded %s shared_head_head K=%d != H=%d\n",
                             p.c_str(), w_draft_lm_head_.K, H);
                unload();
                return false;
            }
            cfg_.has_own_lm_head = true;
            cfg_.draft_vocab_size = w_draft_lm_head_.N;
        }

        // 5. Initialize isolated 1-layer KV cache & optional dense weight repacking
        max_ctx_ = std::max(64, std::min(1048576, max_ctx_req));
        state_.init(max_ctx_, cfg_.n_head_kv, cfg_.head_dim);
        default_slot_.init(max_ctx_, cfg_.n_head_kv, cfg_.head_dim);
        fallback_threads_ = fallback_threads;
        loaded_ = true;

        if (dense_pack_policy != CpuPackPolicy::NONE) {
            if (!pack_dense_weights(dense_pack_policy, pack_pool)) {
                unload();
                return false;
            }
        }
        materialize_numa(pack_pool, numa_override);
        return true;
    }

    // =========================================================================
    // Multi-Tap `fc` Fusion (`[M, B, H]` -> `[B, H]`) for EAGLE-3
    // =========================================================================
    bool fuse_aux_taps(const float* const* tap_ptrs,
                       int n_taps,
                       int B,
                       const TrunkDraftViews& target,
                       float* out_fused_h) {
        if (!loaded_ || !w_fc_.valid() || !tap_ptrs || !out_fused_h || B <= 0) return false;
        const int H = cfg_.n_embd;
        const int M = num_aux_taps_;
        if (M <= 0 || n_taps < M || w_fc_.K != M * H || w_fc_.N != H) return false;

        CpuPool& pool = resolve_pool(target);
        const int MH = M * H;

        auto& fc_cat  = scratch_.fc_cat;  fc_cat.resize(static_cast<size_t>(B) * static_cast<size_t>(MH));
        auto& fc_xq   = scratch_.fc_xq;   if (static_cast<int>(fc_xq.size()) < B) fc_xq.resize(static_cast<size_t>(B));
        auto& fc_xptr = scratch_.fc_xptr; fc_xptr.resize(static_cast<size_t>(B));
        auto& y_ptrs  = scratch_.y_ptrs;  y_ptrs.resize(static_cast<size_t>(B));

        const float* fcn = fc_norm_.empty() ? nullptr : fc_norm_.data();
        for (int t = 0; t < B; ++t) {
            float* dst = fc_cat.data() + static_cast<size_t>(t) * static_cast<size_t>(MH);
            for (int m = 0; m < M; ++m) {
                if (!tap_ptrs[m]) return false;
                const float* src = tap_ptrs[m] + static_cast<size_t>(t) * static_cast<size_t>(H);
                if (cfg_.norm_before_fc) {
                    rmsnorm_f32(src, fcn, H, cfg_.rms_eps, dst + static_cast<size_t>(m) * static_cast<size_t>(H));
                } else {
                    std::memcpy(dst + static_cast<size_t>(m) * static_cast<size_t>(H),
                                src, static_cast<size_t>(H) * sizeof(float));
                }
            }
            fc_xq[static_cast<size_t>(t)].prepare(dst, MH);
            fc_xptr[static_cast<size_t>(t)] = &fc_xq[static_cast<size_t>(t)];
            y_ptrs[static_cast<size_t>(t)]  = out_fused_h + static_cast<size_t>(t) * static_cast<size_t>(H);
        }

        cpu_gemm_batch(pool, w_fc_, fc_xptr.data(), B, y_ptrs.data(), false, 1.0f);
        if (static_cast<int>(fc_bias_.size()) >= H) {
            for (int t = 0; t < B; ++t) {
                vec_add_inplace(out_fused_h + static_cast<size_t>(t) * static_cast<size_t>(H),
                                fc_bias_.data(), H);
            }
        }
        return true;
    }

    bool fuse_aux_taps(const TrunkTapView& taps,
                       const TrunkDraftViews& target,
                       float* out_fused_h) {
        if (!taps.valid_for(taps.n_tokens) || taps.n_embd != cfg_.n_embd) return false;
        return fuse_aux_taps(taps.layer_ptrs, taps.n_layers, taps.n_tokens, target, out_fused_h);
    }

    // =========================================================================
    // Batched Hidden-State Forward (No LM Head) — Fast Prefill & KV Sync
    // =========================================================================
    bool forward_batch_no_logits(const float* prev_hiddens,
                                 const int32_t* tok_ids,
                                 int pos0,
                                 int B,
                                 const TrunkDraftViews& target,
                                 float* out_hiddens = nullptr,
                                 int max_experts_override = -1) {
        if (!loaded_ || !prev_hiddens || !tok_ids || B <= 0) return false;
        if (!target.tok_embd_ptr || target.tok_embd_rb == 0 || target.n_vocab <= 0) return false;
        CpuPool& pool = resolve_pool(target);
        if (!run_layer_batch(pool, prev_hiddens, tok_ids, pos0, B, target, out_hiddens, max_experts_override)) {
            return false;
        }
        if (out_hiddens && cfg_.hidden_is_normed) {
            const float* head_norm = !mtp_norm_.empty() ? mtp_norm_.data() : target.shared_head_norm;
            const int H = cfg_.n_embd;
            for (int t = 0; t < B; ++t) {
                float* ht = out_hiddens + static_cast<size_t>(t) * static_cast<size_t>(H);
                rmsnorm_f32(ht, head_norm, H, cfg_.rms_eps, ht);
            }
        }
        return true;
    }

    // =========================================================================
    // Single-Step Spec-Head Forward -> Hidden + Target-Vocab Token + Optional Logits
    // =========================================================================
    int32_t forward_step(const float* prev_hidden,
                         int32_t tok_id,
                         int pos,
                         const TrunkDraftViews& target,
                         float* out_hidden = nullptr,
                         float* out_p_top1 = nullptr,
                         float* out_logits = nullptr,
                         int max_experts_override = -1) {
        if (!loaded_ || !prev_hidden || !target.valid(cfg_.n_embd, has_own_lm_head())) return -1;
        CpuPool& pool = resolve_pool(target);
        const int H = cfg_.n_embd;

        scratch_.h_step.resize(static_cast<size_t>(H));
        if (!run_layer_batch(pool, prev_hidden, &tok_id, pos, 1, target,
                             scratch_.h_step.data(), max_experts_override)) {
            return -1;
        }

        float* normed_out = (out_hidden && cfg_.hidden_is_normed) ? out_hidden : nullptr;
        const int32_t pred = project_lm_head(pool, scratch_.h_step.data(), target,
                                             out_p_top1, out_logits, normed_out);
        if (out_hidden && !cfg_.hidden_is_normed) {
            std::memcpy(out_hidden, scratch_.h_step.data(), static_cast<size_t>(H) * sizeof(float));
        }
        return pred;
    }

    // =========================================================================
    // Multi-Step Autoregressive Spec-Head Drafting (Greedy, K = 1..8)
    // =========================================================================
    bool draft_k(const float* prev_hidden,
                 int32_t anchor_tok,
                 int pos0,
                 int K,
                 const TrunkDraftViews& target,
                 SpecHeadDraftOutput& out,
                 float conf_stop = 0.0f,
                 int min_k = 1,
                 bool auto_rollback_on_exit = false,
                 int max_experts_override = -1) {
        out.clear();
        if (!loaded_ || !prev_hidden || K <= 0 || !target.valid(cfg_.n_embd, has_own_lm_head())) return false;

        const auto t0 = std::chrono::steady_clock::now();
        CpuPool& pool = resolve_pool(target);
        const int H = cfg_.n_embd;

        out.kv_pos_before = state_.cur_pos;
        checkpoint_state();

        out.tokens.reserve(static_cast<size_t>(K));
        out.p_top1.reserve(static_cast<size_t>(K));

        scratch_.h_cur.resize(static_cast<size_t>(H));
        scratch_.h_next.resize(static_cast<size_t>(H));
        scratch_.h_normed.resize(static_cast<size_t>(H));

        const float* h_in = prev_hidden;
        int32_t tok_in = anchor_tok;

        for (int j = 0; j < K; ++j) {
            const int step_pos = pos0 + j;
            if (!run_layer_batch(pool, h_in, &tok_in, step_pos, 1, target,
                                 scratch_.h_next.data(), max_experts_override)) {
                if (auto_rollback_on_exit) rollback_to(pos0);
                return false;
            }

            float p1 = 1.0f;
            float* normed_out = cfg_.hidden_is_normed ? scratch_.h_normed.data() : nullptr;
            const int32_t pred = project_lm_head(pool, scratch_.h_next.data(), target,
                                                 &p1, nullptr, normed_out);
            if (pred < 0 || pred >= target.n_vocab) {
                if (auto_rollback_on_exit) rollback_to(pos0);
                return false;
            }

            out.tokens.push_back(pred);
            out.p_top1.push_back(p1);

            if (cfg_.hidden_is_normed) {
                std::memcpy(scratch_.h_cur.data(), scratch_.h_normed.data(), static_cast<size_t>(H) * sizeof(float));
            } else {
                std::memcpy(scratch_.h_cur.data(), scratch_.h_next.data(), static_cast<size_t>(H) * sizeof(float));
            }
            h_in = scratch_.h_cur.data();
            tok_in = pred;

            if (target.tokenizer && target.tokenizer->is_eos(pred)) break;
            if (conf_stop > 0.0f && (j + 1) >= std::max(1, min_k) && p1 < conf_stop) break;
        }

        out.last_hidden.assign(scratch_.h_cur.begin(), scratch_.h_cur.end());
        if (auto_rollback_on_exit) {
            rollback_to(pos0);
        }
        out.kv_pos_after = state_.cur_pos;
        out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return !out.tokens.empty();
    }

    // =========================================================================
    // Lossless Stochastic Multi-Step Drafting (Temperature > 0)
    //   Supports BOTH shared trunk lm_head (+ ActiveVocabShortlist) AND compact
    //   EAGLE-3 `draft_lm_head` + `d2t` sparse scatter into full target vocab `V`!
    // =========================================================================
    bool draft_k_stochastic(const float* prev_hidden,
                            int32_t anchor_tok,
                            int pos0,
                            int K,
                            const TrunkDraftViews& target,
                            float temperature,
                            float top_p,
                            int top_k,
                            std::mt19937_64& rng,
                            SpecHeadDraftOutput& out,
                            float conf_stop = 0.0f,
                            int min_k = 1,
                            bool auto_rollback_on_exit = false,
                            int max_experts_override = -1) {
        out.clear();
        if (!loaded_ || !prev_hidden || K <= 0 || !target.valid(cfg_.n_embd, has_own_lm_head()) || target.n_vocab <= 0) {
            return false;
        }
        if (temperature <= 1e-6f) {
            return draft_k(prev_hidden, anchor_tok, pos0, K, target, out,
                           conf_stop, min_k, auto_rollback_on_exit, max_experts_override);
        }

        const auto t0 = std::chrono::steady_clock::now();
        CpuPool& pool = resolve_pool(target);
        const int H = cfg_.n_embd;
        const int V = target.n_vocab;

        // Determine evaluated row count & draft-index -> target-vocab-ID mapping.
        // Compact draft LM heads (with `d2t` or `N != V`) run full draft rows; full-vocab
        // LM heads (either trunk `target.lm_head` or embedded `nextn.shared_head_head` with `N == V`)
        // share the L3-resident ActiveVocabShortlist fast path!
        const bool compact_own_lm = w_draft_lm_head_.valid() && (!d2t_.empty() || w_draft_lm_head_.N != V);
        const MatrixView& lm_mat  = w_draft_lm_head_.valid() ? w_draft_lm_head_ : target.lm_head;
        const int* sl_ids = nullptr;
        int sl_n = 0;
        if (!compact_own_lm) {
            if (target.shortlist != nullptr && !target.shortlist->empty() && !target.shortlist->covers_full_vocab()) {
                sl_ids = target.shortlist->data();
                sl_n   = target.shortlist->size();
            } else if (target.shortlist_ids != nullptr && target.shortlist_n > 0 && target.shortlist_n < V) {
                sl_ids = target.shortlist_ids;
                sl_n   = target.shortlist_n;
            } else if (target.shortlist_ids == nullptr && target.shortlist_n > 0 && target.shortlist_n < V) {
                sl_ids = nullptr;
                sl_n   = target.shortlist_n;
            }
        }
        const bool use_explicit_list = (!compact_own_lm && sl_ids != nullptr && sl_n > 0 && lm_mat.raw != nullptr);
        const int eval_n = compact_own_lm
                         ? w_draft_lm_head_.N
                         : (use_explicit_list ? sl_n : ((sl_n > 0 && sl_n < V) ? sl_n : V));

        out.kv_pos_before = state_.cur_pos;
        checkpoint_state();

        out.tokens.reserve(static_cast<size_t>(K));
        out.p_top1.reserve(static_cast<size_t>(K));
        out.distributions.reserve(static_cast<size_t>(K));

        scratch_.h_cur.resize(static_cast<size_t>(H));
        scratch_.h_next.resize(static_cast<size_t>(H));
        scratch_.h_normed.resize(static_cast<size_t>(H));
        scratch_.logits_buf.resize(static_cast<size_t>(eval_n));

        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(256);

        const float inv_t = 1.0f / std::max(temperature, 1e-6f);
        const float* h_in = prev_hidden;
        int32_t tok_in = anchor_tok;

        for (int j = 0; j < K; ++j) {
            const int step_pos = pos0 + j;
            if (!run_layer_batch(pool, h_in, &tok_in, step_pos, 1, target,
                                 scratch_.h_next.data(), max_experts_override)) {
                if (auto_rollback_on_exit) rollback_to(pos0);
                return false;
            }

            float p1 = 1.0f;
            float* normed_out = cfg_.hidden_is_normed ? scratch_.h_normed.data() : nullptr;
            const int32_t argmax_tok = project_lm_head(pool, scratch_.h_next.data(), target,
                                                       &p1, scratch_.logits_buf.data(), normed_out);
            if (argmax_tok < 0 || argmax_tok >= V) {
                if (auto_rollback_on_exit) rollback_to(pos0);
                return false;
            }

            const float* lg = scratch_.logits_buf.data();
            float max_s = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < eval_n; ++i) {
                const float s = lg[i] * inv_t;
                if (s > max_s) max_s = s;
            }
            const float thresh = max_s - 18.0f;
            cand.clear();
            for (int i = 0; i < eval_n; ++i) {
                const float s = lg[i] * inv_t;
                if (s > thresh) {
                    const int32_t vid = compact_own_lm
                        ? map_draft_to_target(static_cast<int32_t>(i), V)
                        : (use_explicit_list ? static_cast<int32_t>(sl_ids[i]) : static_cast<int32_t>(i));
                    if (vid >= 0 && vid < V) cand.emplace_back(s, vid);
                }
            }
            if (cand.empty()) {
                cand.emplace_back(0.0f, argmax_tok);
            }
            const int eff_k = (top_k > 0 && top_k < static_cast<int>(cand.size()))
                            ? top_k : static_cast<int>(cand.size());
            if (eff_k < static_cast<int>(cand.size())) {
                std::nth_element(cand.begin(), cand.begin() + eff_k, cand.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                cand.resize(static_cast<size_t>(eff_k));
            }
            std::sort(cand.begin(), cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

            double sum = 0.0;
            for (auto& kv : cand) {
                kv.first = std::exp(kv.first - max_s);
                sum += static_cast<double>(kv.first);
            }
            if (sum <= 0.0) {
                cand.resize(1);
                cand[0].first = 1.0f;
                sum = 1.0;
            }
            if (top_p > 0.0f && top_p < 1.0f && cand.size() > 1) {
                const double cutoff = static_cast<double>(top_p) * sum;
                double cum = 0.0;
                size_t keep = 0;
                for (size_t i = 0; i < cand.size(); ++i) {
                    cum += static_cast<double>(cand[i].first);
                    keep = i + 1;
                    if (cum >= cutoff) break;
                }
                cand.resize(std::max<size_t>(1, keep));
                sum = 0.0;
                for (const auto& kv : cand) sum += static_cast<double>(kv.first);
            }

            // Scatter normalized probabilities into full target vocab V (unmapped target tokens = 0.0f!)
            std::vector<float> q(static_cast<size_t>(V), 0.0f);
            const float inv_sum = static_cast<float>(1.0 / sum);
            for (auto& kv : cand) {
                kv.first *= inv_sum;
                q[static_cast<size_t>(kv.second)] += kv.first;
            }

            const double u = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
            double acc = 0.0;
            int32_t pred = cand.back().second;
            for (const auto& kv : cand) {
                acc += static_cast<double>(kv.first);
                if (u <= acc) {
                    pred = kv.second;
                    break;
                }
            }

            out.tokens.push_back(pred);
            out.p_top1.push_back(p1);
            out.distributions.push_back(std::move(q));

            if (cfg_.hidden_is_normed) {
                std::memcpy(scratch_.h_cur.data(), scratch_.h_normed.data(), static_cast<size_t>(H) * sizeof(float));
            } else {
                std::memcpy(scratch_.h_cur.data(), scratch_.h_next.data(), static_cast<size_t>(H) * sizeof(float));
            }
            h_in = scratch_.h_cur.data();
            tok_in = pred;

            if (target.tokenizer && target.tokenizer->is_eos(pred)) break;
            if (conf_stop > 0.0f && (j + 1) >= std::max(1, min_k) && p1 < conf_stop) break;
        }

        out.last_hidden.assign(scratch_.h_cur.begin(), scratch_.h_cur.end());
        if (auto_rollback_on_exit) {
            rollback_to(pos0);
        }
        out.kv_pos_after = state_.cur_pos;
        out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return !out.tokens.empty();
    }

private:
    struct TensorEntry {
        uint32_t ggml_type = 0;
        uint32_t n_dims = 0;
        uint64_t dims[4] = {};
        uint64_t data_offset = 0;
        uint64_t nbytes = 0;
    };

    struct ScopedKvSwap {
        UniversalSpecHeadDrafter& self;
        MtpKvState&               slot_kv;
        ScopedKvSwap(UniversalSpecHeadDrafter& s, MtpKvState& kv) : self(s), slot_kv(kv) {
            self.swap_state(slot_kv);
        }
        ~ScopedKvSwap() {
            self.swap_state(slot_kv);
        }
        ScopedKvSwap(const ScopedKvSwap&) = delete;
        ScopedKvSwap& operator=(const ScopedKvSwap&) = delete;
    };

    // Bound trunk engine & runtime knobs (optional; standalone callers pass TrunkDraftViews directly)
    CpuMoeEngine*               trunk_         = nullptr;
    const ActiveVocabShortlist* shortlist_     = nullptr;
    bool                        use_shortlist_ = true;
    int                         max_k_cap_     = 4;
    SpecHeadSlotState           default_slot_;
    SpecHeadDraftOutput         draft_out_;

    // MMap backing
    int            fd_ = -1;
    const uint8_t* mmap_ptr_ = nullptr;
    size_t         mmap_size_ = 0;
    bool           loaded_ = false;
    int            max_ctx_ = 262144;
    int            fallback_threads_ = 0;
    int            num_aux_taps_ = 0;

    SpecHeadConfig cfg_{};
    std::unordered_map<std::string, TensorEntry> tensors_;
    CpuWeightPacker weight_packer_;
    NumaWeightArena numa_arena_;

    void materialize_numa(CpuPool* pool, const char* numa_override) {
        numa_arena_.clear();
        if (!loaded_ || !pool) return;

        size_t est_bytes = 0;
        std::vector<NumaRowSplitTask> row_tasks;
        std::vector<NumaExpertBankTask> exp_tasks;
        auto add_mv = [&](MatrixView& mv) {
            if (mv.valid() && !mv.repacked && mv.raw) {
                const size_t rb = (mv.row_stride > 0) ? mv.row_stride : quant_row_bytes(mv.ggml_type, mv.K);
                if (rb > 0) {
                    row_tasks.push_back(NumaRowSplitTask{mv.raw, mv.N, rb, &mv.raw});
                    est_bytes += static_cast<size_t>(mv.N) * rb;
                }
            }
        };
        add_mv(w_fc_);
        add_mv(w_eh_proj_);
        add_mv(w_qkv_attn_);
        add_mv(w_q_); add_mv(w_k_); add_mv(w_v_); add_mv(w_o_);
        add_mv(w_router_);
        add_mv(w_sh_gate_); add_mv(w_sh_up_); add_mv(w_sh_down_);
        add_mv(w_draft_lm_head_);

        bool converting_fused_exps = false;
        if (cfg_.is_moe && cfg_.n_expert > 0 && cfg_.n_ff_exp > 0) {
            if (has_fused_gate_up_ && exps_packed_base_ && gate_rb_ > 0 && up_rb_ > 0) {
                converting_fused_exps = true;
                exp_tasks.push_back(NumaExpertBankTask{
                    exps_packed_base_, cfg_.n_expert, cfg_.n_ff_exp, gate_rb_, packed_exp_stride_,
                    &exps_gate_base_, &gate_exp_bytes_, true});
                exp_tasks.push_back(NumaExpertBankTask{
                    exps_packed_base_ + gate_exp_bytes_, cfg_.n_expert, cfg_.n_ff_exp, up_rb_, packed_exp_stride_,
                    &exps_up_base_, &up_exp_bytes_, true});
                est_bytes += static_cast<size_t>(cfg_.n_expert) * (gate_exp_bytes_ + up_exp_bytes_);
            } else {
                if (exps_gate_base_ && gate_rb_ > 0) {
                    exp_tasks.push_back(NumaExpertBankTask{
                        exps_gate_base_, cfg_.n_expert, cfg_.n_ff_exp, gate_rb_, gate_exp_bytes_,
                        &exps_gate_base_, &gate_exp_bytes_, false});
                    est_bytes += static_cast<size_t>(cfg_.n_expert) * gate_exp_bytes_;
                }
                if (exps_up_base_ && up_rb_ > 0) {
                    exp_tasks.push_back(NumaExpertBankTask{
                        exps_up_base_, cfg_.n_expert, cfg_.n_ff_exp, up_rb_, up_exp_bytes_,
                        &exps_up_base_, &up_exp_bytes_, false});
                    est_bytes += static_cast<size_t>(cfg_.n_expert) * up_exp_bytes_;
                }
            }
            if (exps_down_base_ && down_rb_ > 0) {
                exp_tasks.push_back(NumaExpertBankTask{
                    exps_down_base_, cfg_.n_expert, cfg_.n_embd, down_rb_, down_exp_bytes_,
                    &exps_down_base_, &down_exp_bytes_, false});
                est_bytes += static_cast<size_t>(cfg_.n_expert) * down_exp_bytes_;
            }
        }

        if (est_bytes == 0 || !NumaWeightArena::should_enable(*pool, est_bytes, numa_override)) {
            return;
        }
        if (numa_arena_.materialize_all(*pool, row_tasks, exp_tasks)) {
            if (converting_fused_exps) {
                has_fused_gate_up_ = false;
                exps_packed_base_  = nullptr;
                packed_exp_stride_ = 0;
            }
            // All packed dense views were copied into NUMA-local pages — release heap arena immediately!
            weight_packer_.clear();
            std::printf("[OROCHI-SPEC NUMA] Materialized %.1f MiB spec head NUMA-local (%zu VMA)\n",
                        static_cast<double>(numa_arena_.total_allocated_bytes()) / (1024.0 * 1024.0),
                        numa_arena_.region_count());
        }
    }

    // 1D FP32 norms / biases / scales & I32 d2t LUT (decoded once at load time)
    std::vector<float>   enorm_;
    std::vector<float>   hnorm_;
    std::vector<float>   eh_proj_bias_;
    std::vector<float>   fc_bias_;
    std::vector<float>   fc_norm_;
    std::vector<float>   attn_norm_;
    std::vector<float>   post_attn_norm_;
    std::vector<float>   q_norm_;
    std::vector<float>   k_norm_;
    std::vector<float>   q_bias_;
    std::vector<float>   k_bias_;
    std::vector<float>   v_bias_;
    std::vector<float>   o_bias_;
    std::vector<float>   rope_freqs_;
    std::vector<float>   rope_inv_freq_;
    std::vector<float>   router_bias_;
    std::vector<float>   sh_gate_inp_;
    std::vector<float>   mtp_norm_;
    std::vector<int32_t> d2t_;

    // 2D Zero-Copy MatrixViews (or packed via CpuWeightPacker)
    MatrixView w_fc_;
    MatrixView w_eh_proj_;
    MatrixView w_qkv_attn_;
    MatrixView w_q_, w_k_, w_v_, w_o_;
    MatrixView w_router_;
    MatrixView w_sh_gate_, w_sh_up_, w_sh_down_;
    MatrixView w_draft_lm_head_;
    const uint8_t* own_tok_embd_ptr_  = nullptr;
    uint32_t       own_tok_embd_type_ = GGML_F32;
    size_t         own_tok_embd_rb_   = 0;

    // 3D Routed MoE raw pointers & geometry
    bool           has_fused_gate_up_ = false;
    const uint8_t* exps_gate_base_ = nullptr;
    const uint8_t* exps_up_base_ = nullptr;
    const uint8_t* exps_down_base_ = nullptr;
    const uint8_t* exps_packed_base_ = nullptr;
    uint32_t       gate_type_ = 0, up_type_ = 0, down_type_ = 0;
    size_t         gate_rb_ = 0, up_rb_ = 0, down_rb_ = 0;
    size_t         gate_exp_bytes_ = 0, up_exp_bytes_ = 0, down_exp_bytes_ = 0;
    size_t         packed_exp_stride_ = 0;

    // Isolated 1-layer KV cache + fallback thread pool + reusable zero-alloc scratch
    MtpKvState state_;
    CpuPool    fallback_pool_;
    bool       fallback_pool_ready_ = false;

    struct SpecScratch {
        std::vector<float>   emb, en, hn, eh_cat;
        AlignedFloatVec      x, xn, sub;
        std::vector<float>   fc_cat, fused_taps, sync_h;
        std::vector<int32_t> sync_toks;
        AlignedFloatVec      q_all, k_all, v_all, fused_qkv, aout;
        AlignedFloatVec      rlog, sg, su, sd;
        std::vector<float>   rope_cos, rope_sin;
        std::vector<float>   h_step, h_cur, h_next, h_normed;
        AlignedFloatVec      logits_buf;
        std::vector<int>     eids;
        std::vector<float>   ewts;

        std::vector<ActQ8>        fc_xq, xq2h, xq, aq, mq, lm_xq;
        std::vector<const ActQ8*> fc_xptr, xq2h_ptrs, xq_ptrs, aq_ptrs, mq_ptrs, lm_xq_ptrs;
        std::vector<float*>       y_ptrs, pq, pk, pv, pf, sub_ptrs, pg, pu, pd, lg_ptrs;

        // Multi-slot batched drafting & verified-sync scratch (zero steady-state heap allocs)
        std::vector<const float*>        ms_h_ptrs;
        std::vector<int32_t>             ms_toks;
        std::vector<int>                 ms_pos;
        std::vector<int>                 ms_kv_slots;
        std::vector<TieredKvLayerCache*> ms_kv_ptrs;
        std::vector<float>               ms_h_cur, ms_h_next, ms_h_normed;
        std::vector<int32_t>             ms_preds;
        std::vector<float>               ms_p_top1;
    } scratch_;
    MoeScratch moe_scratch_;

    inline int draft_pos_offset() const {
        // EAGLE-3 pairs (h_aux[p], t[p+1]) at sequence pos = p + 1; 1-tap MTP uses pos = p.
        return (cfg_.fusion_mode == SpecFusionMode::MultiTapFcMidConcat2H) ? 1 : 0;
    }

    TrunkDraftViews make_bound_views() const {
        if (!trunk_) return {};
        const ActiveVocabShortlist* sl = (use_shortlist_ && shortlist_ && !shortlist_->empty()) ? shortlist_ : nullptr;
        return TrunkDraftViews::from_engine(*trunk_, sl);
    }

    const float* resolve_taps_to_hidden(const TrunkTapView& taps, const TrunkDraftViews& tv) {
        if (needs_fc_fusion()) {
            const int H = cfg_.n_embd;
            scratch_.fused_taps.resize(static_cast<size_t>(taps.n_tokens) * static_cast<size_t>(H));
            if (!fuse_aux_taps(taps, tv, scratch_.fused_taps.data())) return nullptr;
            return scratch_.fused_taps.data();
        }
        if (cfg_.capture_final_raw && taps.final_raw_ptr != nullptr) return taps.final_raw_ptr;
        return taps.final_normed_ptr;
    }

    // =========================================================================
    // Container Parsers: `.omtp` v1 AND Standard GGUF v3 (Direct MMap Cursor)
    // =========================================================================
    bool parse_omtp_v1_mmap(const uint8_t* mp, uint64_t fsz64) {
        if (fsz64 < sizeof(OmtpFileHeader)) return false;
        OmtpFileHeader hdr{};
        std::memcpy(&hdr, mp, sizeof(hdr));
        if (hdr.version != OMTP_VERSION) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Unsupported .omtp version %u (expected %u)\n",
                         hdr.version, OMTP_VERSION);
            return false;
        }
        if (hdr.n_embd == 0 || hdr.n_head == 0 || hdr.head_dim == 0) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Invalid .omtp dimensions (H=%u nH=%u hd=%u)\n",
                         hdr.n_embd, hdr.n_head, hdr.head_dim);
            return false;
        }
        const uint64_t meta_end = sizeof(OmtpFileHeader) + static_cast<uint64_t>(hdr.json_meta_bytes);
        const uint64_t table_bytes = static_cast<uint64_t>(hdr.n_tensors) * sizeof(OmtpTensorDesc);
        if (meta_end > fsz64 ||
            static_cast<uint64_t>(hdr.tensor_table_offset) < meta_end ||
            static_cast<uint64_t>(hdr.tensor_table_offset) + table_bytes > fsz64 ||
            hdr.data_offset < static_cast<uint64_t>(hdr.tensor_table_offset) + table_bytes ||
            hdr.data_offset > fsz64) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Corrupted .omtp header offsets\n");
            return false;
        }

        cfg_.loaded_from_gguf      = false;
        cfg_.fusion_mode           = SpecFusionMode::PreAttnConcat2H;
        cfg_.n_embd                = static_cast<int>(hdr.n_embd);
        cfg_.n_head                = static_cast<int>(hdr.n_head);
        cfg_.n_head_kv             = (hdr.n_head_kv > 0) ? static_cast<int>(hdr.n_head_kv) : cfg_.n_head;
        cfg_.head_dim              = static_cast<int>(hdr.head_dim);
        cfg_.n_rot                 = (hdr.n_rot > 0) ? static_cast<int>(hdr.n_rot) : cfg_.head_dim;
        cfg_.rope_theta            = (hdr.rope_theta > 0.0f) ? hdr.rope_theta : 1000000.0f;
        cfg_.rms_eps               = (hdr.rms_eps > 0.0f) ? hdr.rms_eps : 1e-6f;
        cfg_.n_expert              = static_cast<int>(hdr.n_expert);
        cfg_.n_expert_used         = static_cast<int>(hdr.n_expert_used);
        cfg_.n_ff_exp              = static_cast<int>(hdr.n_ff_exp);
        cfg_.n_ff_shared           = static_cast<int>(hdr.n_ff_shared);
        cfg_.n_vocab               = static_cast<int>(hdr.n_vocab);
        cfg_.n_mtp_layers          = (hdr.n_mtp_layers > 0) ? static_cast<int>(hdr.n_mtp_layers) : 1;
        cfg_.routed_scaling_factor = (hdr.routed_scaling_factor != 0.0f) ? hdr.routed_scaling_factor : 1.0f;
        cfg_.attn_scale_override   = hdr.attn_scale_override;

        cfg_.raw_flags          = hdr.flags;
        cfg_.is_moe             = (hdr.flags & OMTP_FLAG_IS_MOE) != 0;
        cfg_.has_shared_expert  = (hdr.flags & OMTP_FLAG_HAS_SHARED_EXPERT) != 0;
        cfg_.has_q_gate         = (hdr.flags & OMTP_FLAG_HAS_Q_GATE) != 0;
        cfg_.has_qk_norm        = (hdr.flags & OMTP_FLAG_HAS_QK_NORM) != 0;
        cfg_.hidden_is_normed   = (hdr.flags & OMTP_FLAG_HIDDEN_IS_NORMED) != 0;
        cfg_.concat_hn_first    = (hdr.flags & OMTP_FLAG_CONCAT_HN_FIRST) != 0;
        cfg_.norm_plus_one      = (hdr.flags & OMTP_FLAG_NORM_PLUS_ONE) != 0;
        cfg_.norm_topk_prob     = (hdr.flags & OMTP_FLAG_NORM_TOPK_PROB) != 0;
        cfg_.use_gelu           = (hdr.flags & OMTP_FLAG_USE_GELU) != 0;
        cfg_.router_sigmoid     = (hdr.flags & OMTP_FLAG_ROUTER_SIGMOID) != 0;
        cfg_.rope_interleaved   = (hdr.flags & OMTP_FLAG_ROPE_INTERLEAVED) != 0;
        cfg_.has_mtp_final_norm = (hdr.flags & OMTP_FLAG_HAS_MTP_FINAL_NORM) != 0;
        cfg_.capture_final_normed = cfg_.hidden_is_normed;
        cfg_.capture_final_raw    = !cfg_.hidden_is_normed;

        if (hdr.json_meta_bytes > 0) {
            cfg_.json_meta.assign(reinterpret_cast<const char*>(mp + sizeof(OmtpFileHeader)),
                                  static_cast<size_t>(hdr.json_meta_bytes));
        }

        tensors_.reserve(static_cast<size_t>(hdr.n_tensors) * 2 + 16);
        for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
            OmtpTensorDesc d{};
            std::memcpy(&d, mp + hdr.tensor_table_offset + static_cast<size_t>(i) * sizeof(OmtpTensorDesc),
                        sizeof(d));
            if (d.n_dims == 0 || d.n_dims > 4) return false;
            if ((d.data_offset % OMTP_DATA_ALIGN) != 0) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] .omtp tensor #%u offset %llu not 64B aligned\n",
                             i, static_cast<unsigned long long>(d.data_offset));
                return false;
            }
            if (d.data_offset < hdr.data_offset || d.data_offset > fsz64 || d.nbytes > fsz64 - d.data_offset) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] .omtp tensor #%u out of bounds\n", i);
                return false;
            }
            d.name[sizeof(d.name) - 1] = '\0';
            std::string tname(d.name);
            if (tname.empty()) return false;
            TensorEntry te;
            te.ggml_type   = d.ggml_type;
            te.n_dims      = d.n_dims;
            for (uint32_t k = 0; k < d.n_dims; ++k) te.dims[k] = d.dims[k];
            te.data_offset = d.data_offset;
            te.nbytes      = d.nbytes;
            tensors_[std::move(tname)] = te;
        }
        return true;
    }

    // Legacy GGUF metadata preset table (ONLY used for older GGUFs lacking explicit `spec_head.*` KVs)
    void apply_legacy_gguf_metadata_defaults(bool saw_hidden_is_normed,
                                             bool saw_concat_hn_first,
                                             bool saw_router_sigmoid,
                                             bool saw_capture_flags) {
        if (cfg_.arch == "spec_head" || !cfg_.aux_layer_ids.empty()) {
            if (!saw_capture_flags && !cfg_.aux_layer_ids.empty()) {
                cfg_.capture_final_normed = false;
                cfg_.capture_final_raw    = false;
            }
            return;
        }
        // Legacy MTP GGUF files without explicit spec_head.* metadata
        const bool legacy_post_norm_mtp = (cfg_.arch.rfind("qwen35", 0) == 0 ||
                                           cfg_.arch.rfind("qwen3_5", 0) == 0 ||
                                           cfg_.arch.rfind("qwen3", 0) == 0);
        const bool legacy_hn_first_mtp  = (cfg_.arch.rfind("deepseek", 0) == 0 ||
                                           cfg_.arch.rfind("glm5", 0) == 0);
        if (!saw_hidden_is_normed) cfg_.hidden_is_normed = legacy_post_norm_mtp;
        if (!saw_concat_hn_first)  cfg_.concat_hn_first  = legacy_hn_first_mtp;
        if (!saw_router_sigmoid)   cfg_.router_sigmoid   = legacy_hn_first_mtp;
        if (!saw_capture_flags) {
            cfg_.capture_final_normed = cfg_.hidden_is_normed || !legacy_hn_first_mtp;
            cfg_.capture_final_raw    = !cfg_.capture_final_normed;
        }
    }

    bool parse_gguf_v3_mmap(const uint8_t* mp, uint64_t fsz64, bool& explicit_fusion_mode) {
        uint64_t pos = 4; // skip "GGUF"
        bool ok = true;
        explicit_fusion_mode = false;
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
        rd(&ver, 4);
        rd(&n_tens, 8);
        rd(&n_kv, 8);
        if (!ok || (ver != 2u && ver != 3u)) {
            std::fprintf(stderr, "[OROCHI-SPEC ERR] Unsupported GGUF version %u\n", ver);
            return false;
        }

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
        auto rd_u64 = [&](uint32_t t) -> uint64_t {
            if (t == 0)  { uint8_t v = 0;  rd(&v, 1); return v; }
            if (t == 1)  { int8_t  v = 0;  rd(&v, 1); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
            if (t == 2)  { uint16_t v = 0; rd(&v, 2); return v; }
            if (t == 3)  { int16_t  v = 0; rd(&v, 2); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
            if (t == 4)  { uint32_t v = 0; rd(&v, 4); return v; }
            if (t == 5)  { int32_t  v = 0; rd(&v, 4); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
            if (t == 7)  { uint8_t  v = 0; rd(&v, 1); return v; }
            if (t == 10) { uint64_t v = 0; rd(&v, 8); return v; }
            if (t == 11) { int64_t  v = 0; rd(&v, 8); return static_cast<uint64_t>(v); }
            skip_val(t);
            return 0;
        };
        auto rd_f32 = [&](uint32_t t) -> float {
            if (t == 6)  { float v = 0.0f;  rd(&v, 4); return v; }
            if (t == 12) { double v = 0.0;  rd(&v, 8); return static_cast<float>(v); }
            return static_cast<float>(rd_u64(t));
        };
        auto rd_i_or_arr0 = [&](uint32_t t) -> int {
            if (t == 9) {
                uint32_t et = 0; uint64_t ln = 0;
                rd(&et, 4); rd(&ln, 8);
                int first = 0;
                for (uint64_t j = 0; j < ln && ok; ++j) {
                    const int v = static_cast<int>(rd_u64(et));
                    if (j == 0) first = v;
                }
                return first;
            }
            return static_cast<int>(rd_u64(t));
        };
        auto rd_i_arr = [&](uint32_t t) -> std::vector<int> {
            std::vector<int> out;
            if (t == 9) {
                uint32_t et = 0; uint64_t ln = 0;
                rd(&et, 4); rd(&ln, 8);
                if (!ok || ln > 4096ULL) { ok = false; return out; }
                out.reserve(static_cast<size_t>(ln));
                for (uint64_t j = 0; j < ln && ok; ++j) {
                    out.push_back(static_cast<int>(rd_u64(et)));
                }
            } else {
                out.push_back(static_cast<int>(rd_u64(t)));
            }
            return out;
        };
        auto ends_with = [](const std::string& s, const char* suf) -> bool {
            const size_t sl = std::strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };

        cfg_.loaded_from_gguf = true;
        cfg_.norm_topk_prob = true;
        cfg_.routed_scaling_factor = 1.0f;

        uint64_t alignment = 32;
        bool saw_norm_baked = false;
        bool norm_baked_val = true;
        bool saw_hidden_is_normed = false;
        bool saw_concat_hn_first = false;
        bool saw_router_sigmoid = false;
        bool saw_capture_flags = false;
        std::vector<int> aux_ids_0based;
        std::vector<int> aux_ids_generic;

        for (uint64_t i = 0; i < n_kv && ok; ++i) {
            std::string k = rd_str();
            uint32_t vt = 0;
            rd(&vt, 4);
            if (!ok) break;

            if (k == "general.alignment")                                    alignment = rd_u64(vt);
            else if (k == "general.architecture" && vt == 8)                 cfg_.arch = rd_str();
            else if (k == "general.name" && vt == 8)                         cfg_.model_name = rd_str();
            else if (k == "spec_head.family" && vt == 8)                     cfg_.family = rd_str();
            else if (k == "spec_head.fusion_mode" && vt == 8) {
                std::string fm = rd_str();
                explicit_fusion_mode = true;
                if (fm == "eagle3_mid_concat")      cfg_.fusion_mode = SpecFusionMode::MultiTapFcMidConcat2H;
                else if (fm == "eagle3_fc_pre_2h")  cfg_.fusion_mode = SpecFusionMode::MultiTapFcPreAttn2H;
                else                                cfg_.fusion_mode = SpecFusionMode::PreAttnConcat2H;
            }
            else if (k == "spec_head.aux_layer_ids_0based_post_blk")         aux_ids_0based = rd_i_arr(vt);
            else if (k == "spec_head.aux_layer_ids")                         aux_ids_generic = rd_i_arr(vt);
            else if (k == "spec_head.capture_final_normed") {
                saw_capture_flags = true;
                cfg_.capture_final_normed = (rd_u64(vt) != 0);
            } else if (k == "spec_head.capture_final_raw") {
                saw_capture_flags = true;
                cfg_.capture_final_raw = (rd_u64(vt) != 0);
            }
            else if (k == "spec_head.block_count" || ends_with(k, ".mtp_layers"))
                                                                             cfg_.n_mtp_layers = static_cast<int>(rd_u64(vt));
            else if (ends_with(k, ".embedding_length"))                      cfg_.n_embd = static_cast<int>(rd_u64(vt));
            else if (ends_with(k, ".attention.head_count"))                  cfg_.n_head = rd_i_or_arr0(vt);
            else if (ends_with(k, ".attention.head_count_kv"))               cfg_.n_head_kv = rd_i_or_arr0(vt);
            else if (ends_with(k, ".attention.key_length"))                  cfg_.head_dim = static_cast<int>(rd_u64(vt));
            else if (k == "spec_head.attention.scale")                       cfg_.attn_scale_override = rd_f32(vt);
            else if (k == "spec_head.rms_norm_eps" || ends_with(k, ".attention.layer_norm_rms_epsilon"))
                                                                             cfg_.rms_eps = rd_f32(vt);
            else if (ends_with(k, ".rope.dimension_count"))                  cfg_.n_rot = static_cast<int>(rd_u64(vt));
            else if (ends_with(k, ".rope.freq_base"))                        cfg_.rope_theta = rd_f32(vt);
            else if (k == "spec_head.rope.style" && vt == 8) {
                std::string rs = rd_str();
                cfg_.rope_interleaved = (rs == "interleaved" || rs == "normal");
            }
            else if (k == "spec_head.mlp_activation" && vt == 8) {
                std::string act = rd_str();
                cfg_.use_gelu = (act == "gelu" || act == "gelu_tanh" || act == "gelu_pytorch_tanh");
            }
            else if (k == "spec_head.norm_before_fc")                        cfg_.norm_before_fc = (rd_u64(vt) != 0);
            else if (k == "spec_head.norm_before_residual")                  cfg_.norm_before_residual = (rd_u64(vt) != 0);
            else if (k == "spec_head.norm_output" || k == "spec_head.chain_post_head_norm" ||
                     ends_with(k, ".mtp_hidden_is_normed")) {
                saw_hidden_is_normed = true;
                cfg_.hidden_is_normed = (rd_u64(vt) != 0);
            }
            else if (k == "spec_head.concat_hn_first" || ends_with(k, ".mtp_concat_hn_first")) {
                saw_concat_hn_first = true;
                cfg_.concat_hn_first = (rd_u64(vt) != 0);
            }
            else if (k == "spec_head.router_sigmoid" || ends_with(k, ".mtp_router_sigmoid")) {
                saw_router_sigmoid = true;
                cfg_.router_sigmoid = (rd_u64(vt) != 0);
            }
            else if (k == "spec_head.norm_plus_one_baked" || ends_with(k, ".mtp_norm_plus_one_baked")) {
                saw_norm_baked = true;
                norm_baked_val = (rd_u64(vt) != 0);
            }
            else if (k == "spec_head.draft_vocab_size")                      cfg_.draft_vocab_size = static_cast<int>(rd_u64(vt));
            else if (k == "spec_head.target_vocab_size" || ends_with(k, ".vocab_size"))
                                                                             cfg_.n_vocab = static_cast<int>(rd_u64(vt));
            else if (k == "spec_head.d2t_is_delta")                          cfg_.d2t_is_delta = (rd_u64(vt) != 0);
            else if (k == "spec_head.embed_scale") {
                cfg_.has_embed_scale_override = true;
                cfg_.embed_scale = rd_f32(vt);
            }
            else if (k == "spec_head.final_logit_softcapping") {
                cfg_.has_softcap_override = true;
                cfg_.final_logit_softcapping = rd_f32(vt);
            }
            else if (k == "spec_head.default_speculative_tokens")            cfg_.default_speculative_tokens = static_cast<int>(rd_u64(vt));
            else if (ends_with(k, ".expert_count"))                          cfg_.n_expert = static_cast<int>(rd_u64(vt));
            else if (ends_with(k, ".expert_used_count"))                     cfg_.n_expert_used = static_cast<int>(rd_u64(vt));
            else if (ends_with(k, ".expert_feed_forward_length"))            cfg_.n_ff_exp = rd_i_or_arr0(vt);
            else if (ends_with(k, ".expert_shared_feed_forward_length"))     cfg_.n_ff_shared = static_cast<int>(rd_u64(vt));
            else if (ends_with(k, ".feed_forward_length") && !ends_with(k, "_feed_forward_length"))
                                                                             cfg_.n_ff_shared = rd_i_or_arr0(vt);
            else if (ends_with(k, ".expert_weights_norm"))                   cfg_.norm_topk_prob = (rd_u64(vt) != 0);
            else if (ends_with(k, ".expert_weights_scale"))                  cfg_.routed_scaling_factor = rd_f32(vt);
            else {
                skip_val(vt);
            }
        }
        if (!ok) return false;

        // 0-based post-block layer IDs always take priority over HF 1-based aux_layer_ids!
        cfg_.aux_layer_ids = !aux_ids_0based.empty() ? std::move(aux_ids_0based) : std::move(aux_ids_generic);
        cfg_.norm_plus_one = saw_norm_baked ? !norm_baked_val : false;

        apply_legacy_gguf_metadata_defaults(saw_hidden_is_normed, saw_concat_hn_first,
                                            saw_router_sigmoid, saw_capture_flags);

        // Read GGUF tensor descriptors
        struct LocalGgufTensor {
            std::string name;
            TensorEntry entry;
        };
        std::vector<LocalGgufTensor> local_tens;
        local_tens.reserve(static_cast<size_t>(std::min<uint64_t>(n_tens, 65536ULL)));
        for (uint64_t i = 0; i < n_tens && ok; ++i) {
            LocalGgufTensor lt;
            lt.name = rd_str();
            uint32_t nd = 0;
            rd(&nd, 4);
            if (!ok || nd == 0 || nd > 4u) { ok = false; break; }
            lt.entry.n_dims = nd;
            for (uint32_t d = 0; d < nd; ++d) rd(&lt.entry.dims[d], 8);
            rd(&lt.entry.ggml_type, 4);
            rd(&lt.entry.data_offset, 8);
            if (!ok) break;
            uint64_t nrows = 1;
            for (uint32_t d = 1; d < nd; ++d) nrows *= lt.entry.dims[d];
            const size_t rb = quant_row_bytes(lt.entry.ggml_type, static_cast<int64_t>(lt.entry.dims[0]));
            lt.entry.nbytes = static_cast<uint64_t>(rb) * nrows;
            local_tens.push_back(std::move(lt));
        }
        if (!ok) return false;

        if (alignment == 0) alignment = 32;
        const uint64_t data_base = ((pos + alignment - 1ULL) / alignment) * alignment;
        tensors_.reserve(local_tens.size() * 2 + 16);
        for (auto& lt : local_tens) {
            lt.entry.data_offset += data_base;
            if (lt.entry.data_offset > fsz64 || lt.entry.nbytes > fsz64 - lt.entry.data_offset) {
                std::fprintf(stderr, "[OROCHI-SPEC ERR] GGUF tensor '%s' out of bounds\n", lt.name.c_str());
                return false;
            }
            tensors_[std::move(lt.name)] = lt.entry;
        }
        return true;
    }

    CpuPool& resolve_pool(const TrunkDraftViews& target) {
        if (target.pool != nullptr && target.pool->n_threads > 0) {
            return *target.pool;
        }
        if (!fallback_pool_ready_) {
            const int nt = (fallback_threads_ > 0)
                         ? fallback_threads_
                         : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            fallback_pool_.init(nt);
            fallback_pool_ready_ = true;
        }
        return fallback_pool_;
    }

    const TensorEntry* find_tensor_any(std::initializer_list<const char*> names) const {
        for (const char* nm : names) {
            auto it = tensors_.find(nm);
            if (it != tensors_.end()) return &it->second;
        }
        return nullptr;
    }

    MatrixView make_mat_view_any(std::initializer_list<const char*> names) const {
        MatrixView mv;
        const TensorEntry* d = find_tensor_any(names);
        if (!d || d->n_dims < 2) return mv;
        mv.raw        = mmap_ptr_ + d->data_offset;
        mv.ggml_type  = d->ggml_type;
        mv.K          = static_cast<int>(d->dims[0]);
        mv.N          = static_cast<int>(d->dims[1]);
        mv.row_stride = quant_row_bytes(mv.ggml_type, mv.K);
        if (mv.row_stride == 0 || d->nbytes < mv.row_stride * static_cast<size_t>(mv.N)) {
            return MatrixView{};
        }
        return mv;
    }

    bool read_tensor_f32_any(std::initializer_list<const char*> names,
                             std::vector<float>& out,
                             bool add_one) const {
        const TensorEntry* d = find_tensor_any(names);
        if (!d) return false;
        const uint8_t* ptr = mmap_ptr_ + d->data_offset;
        uint64_t total = 1;
        for (uint32_t i = 0; i < d->n_dims; ++i) total *= d->dims[i];
        if (total == 0) return false;
        out.resize(static_cast<size_t>(total));

        if (d->ggml_type == GGML_F32) {
            if (d->nbytes < total * 4ULL) return false;
            std::memcpy(out.data(), ptr, static_cast<size_t>(total) * sizeof(float));
        } else {
            const int64_t K = static_cast<int64_t>(d->dims[0]);
            const int64_t rows = (K > 0) ? static_cast<int64_t>(total / static_cast<uint64_t>(K)) : 0;
            const size_t rb = quant_row_bytes(d->ggml_type, K);
            if (rb == 0 || d->nbytes < rb * static_cast<size_t>(rows)) return false;
            for (int64_t r = 0; r < rows; ++r) {
                if (!dequant_row_any(ptr + static_cast<size_t>(r) * rb, d->ggml_type,
                                     static_cast<int>(K), out.data() + static_cast<size_t>(r) * static_cast<size_t>(K))) {
                    return false;
                }
            }
        }
        if (add_one) {
            for (float& v : out) v += 1.0f;
        }
        return true;
    }

    bool read_tensor_i32_any(std::initializer_list<const char*> names,
                             std::vector<int32_t>& out) const {
        const TensorEntry* d = find_tensor_any(names);
        if (!d) return false;
        uint64_t total = 1;
        for (uint32_t i = 0; i < d->n_dims; ++i) total *= d->dims[i];
        if (total == 0) return false;
        const uint8_t* ptr = mmap_ptr_ + d->data_offset;
        out.resize(static_cast<size_t>(total));
        if (d->ggml_type == GGML_I32) {
            if (d->nbytes < total * 4ULL) return false;
            std::memcpy(out.data(), ptr, static_cast<size_t>(total) * sizeof(int32_t));
            return true;
        }
        if (d->ggml_type == GGML_I64) {
            if (d->nbytes < total * 8ULL) return false;
            for (uint64_t i = 0; i < total; ++i) {
                int64_t v = 0;
                std::memcpy(&v, ptr + i * 8ULL, 8);
                out[static_cast<size_t>(i)] = static_cast<int32_t>(v);
            }
            return true;
        }
        return false;
    }

    ExpertWeightSlice make_expert_slice(int eid) const {
        ExpertWeightSlice ew;
        ew.gate_type = gate_type_;
        ew.up_type   = up_type_;
        ew.down_type = down_type_;
        ew.gate_rb   = gate_rb_;
        ew.up_rb     = up_rb_;
        ew.down_rb   = down_rb_;
        if (has_fused_gate_up_) {
            const uint8_t* gu = exps_packed_base_ + static_cast<size_t>(eid) * packed_exp_stride_;
            ew.gate = gu;
            ew.up   = gu + gate_exp_bytes_;
            ew.down = exps_down_base_ + static_cast<size_t>(eid) * down_exp_bytes_;
        } else {
            ew.gate = exps_gate_base_ + static_cast<size_t>(eid) * gate_exp_bytes_;
            ew.up   = exps_up_base_   + static_cast<size_t>(eid) * up_exp_bytes_;
            ew.down = exps_down_base_ + static_cast<size_t>(eid) * down_exp_bytes_;
        }
        return ew;
    }

    void route_experts(const float* rlog, int NE, int TK, int* out_ids, float* out_wts) const {
        std::pair<float, int> sc_stk[512];
        std::vector<std::pair<float, int>> sc_dyn;
        std::pair<float, int>* sc = sc_stk;
        if (NE > 512) {
            sc_dyn.resize(static_cast<size_t>(NE));
            sc = sc_dyn.data();
        }

        if (cfg_.router_sigmoid) {
            float probs_stk[512];
            std::vector<float> probs_dyn;
            float* probs = probs_stk;
            if (NE > 512) {
                probs_dyn.resize(static_cast<size_t>(NE));
                probs = probs_dyn.data();
            }
            const bool has_bias = (static_cast<int>(router_bias_.size()) >= NE);
            for (int e = 0; e < NE; ++e) {
                const float p = 1.0f / (1.0f + fast_exp_clamped_f32(-rlog[e]));
                probs[e] = p;
                const float sel = has_bias ? (p + router_bias_[static_cast<size_t>(e)]) : p;
                sc[e] = {sel, e};
            }
            std::partial_sort(sc, sc + TK, sc + NE,
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
            double sum_w = 0.0;
            for (int k = 0; k < TK; ++k) sum_w += static_cast<double>(probs[sc[k].second]);
            const double inv = cfg_.norm_topk_prob ? (1.0 / std::max(1e-12, sum_w)) : 1.0;
            for (int k = 0; k < TK; ++k) {
                const int eid = sc[k].second;
                out_ids[k] = eid;
                out_wts[k] = static_cast<float>(static_cast<double>(probs[eid]) * inv) * cfg_.routed_scaling_factor;
            }
            return;
        }

        // Standard Softmax Top-K routing
        float mx = -1e30f;
        for (int e = 0; e < NE; ++e) {
            if (rlog[e] > mx) mx = rlog[e];
        }
        double total_exp = 0.0;
        for (int e = 0; e < NE; ++e) {
            const float v = std::exp(rlog[e] - mx);
            sc[e] = {v, e};
            total_exp += static_cast<double>(v);
        }
        std::partial_sort(sc, sc + TK, sc + NE,
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        double denom = 0.0;
        if (cfg_.norm_topk_prob) {
            for (int k = 0; k < TK; ++k) denom += static_cast<double>(sc[k].first);
        } else {
            denom = total_exp;
        }
        const double inv = 1.0 / std::max(1e-12, denom);
        for (int k = 0; k < TK; ++k) {
            out_ids[k] = sc[k].second;
            out_wts[k] = static_cast<float>(static_cast<double>(sc[k].first) * inv) * cfg_.routed_scaling_factor;
        }
    }

    // =========================================================================
    // Core Unified 1-Layer Forward (Supports BOTH Single-Slot AND Multi-Slot
    // Batched PreAttnConcat2H & EAGLE-3 MidConcat2H!)
    // =========================================================================
    static bool align_kv_for_write(MtpKvState& st, int pos0, int count, int& out_kv_slot0) {
        if (pos0 < 0 || count <= 0) return false;
        // Align KV cache base offset cleanly so cold-starts at pos0 > 0 NEVER attend over empty zero slots!
        if (st.kv_base_pos < 0 || st.kv_cache.cur_len() == 0) {
            st.kv_cache.reset();
            st.kv_base_pos = pos0;
            st.cur_pos = pos0;
        } else if (pos0 < st.kv_base_pos || pos0 > st.kv_base_pos + st.kv_cache.cur_len()) {
            st.kv_cache.reset();
            st.kv_base_pos = pos0;
            st.cur_pos = pos0;
        } else if (pos0 < st.kv_base_pos + st.kv_cache.cur_len()) {
            st.kv_cache.rollback_to(pos0 - st.kv_base_pos);
            st.cur_pos = pos0;
        }
        const int kv_slot0 = pos0 - st.kv_base_pos;
        if (kv_slot0 + count > st.kv_cache.max_slots()) {
            return false;
        }
        out_kv_slot0 = kv_slot0;
        return true;
    }

    bool run_layer_multi_slot(CpuPool& pool,
                              const float* const* prev_hiddens,
                              const int32_t* tok_ids,
                              const int* pos_arr,
                              const int* kv_slot_arr,
                              TieredKvLayerCache* const* kv_ptrs,
                              int B,
                              const TrunkDraftViews& target,
                              float* out_hiddens,
                              int max_experts_override) {
        if (B <= 0 || !prev_hiddens || !tok_ids || !pos_arr || !kv_slot_arr || !kv_ptrs) return false;
        const int H = cfg_.n_embd;
        const int V = target.n_vocab;

        auto& emb       = scratch_.emb;       emb.resize(static_cast<size_t>(H));
        auto& en        = scratch_.en;        en.resize(static_cast<size_t>(H));
        auto& hn        = scratch_.hn;        hn.resize(static_cast<size_t>(H));
        auto& eh_cat    = scratch_.eh_cat;    eh_cat.resize(static_cast<size_t>(B) * static_cast<size_t>(2 * H));
        auto& x         = scratch_.x;         x.resize(static_cast<size_t>(B) * static_cast<size_t>(H));
        auto& xn        = scratch_.xn;        xn.resize(static_cast<size_t>(B) * static_cast<size_t>(H));
        auto& sub       = scratch_.sub;       sub.resize(static_cast<size_t>(B) * static_cast<size_t>(H));

        auto& xq2h      = scratch_.xq2h;      if (static_cast<int>(xq2h.size()) < B) xq2h.resize(static_cast<size_t>(B));
        auto& xq2h_ptrs = scratch_.xq2h_ptrs; xq2h_ptrs.resize(static_cast<size_t>(B));
        auto& y_ptrs    = scratch_.y_ptrs;    y_ptrs.resize(static_cast<size_t>(B));

        const float* enorm_p = enorm_.empty() ? nullptr : enorm_.data();
        const float* hnorm_p = hnorm_.empty() ? nullptr : hnorm_.data();
        const float  emb_sc  = cfg_.has_embed_scale_override ? cfg_.embed_scale : target.embed_scale;
        const bool   is_mid_concat = (cfg_.fusion_mode == SpecFusionMode::MultiTapFcMidConcat2H);

        const uint8_t* emb_ptr  = (own_tok_embd_ptr_ != nullptr && own_tok_embd_rb_ > 0) ? own_tok_embd_ptr_  : target.tok_embd_ptr;
        const uint32_t emb_type = (own_tok_embd_ptr_ != nullptr && own_tok_embd_rb_ > 0) ? own_tok_embd_type_ : target.tok_embd_type;
        const size_t   emb_rb   = (own_tok_embd_ptr_ != nullptr && own_tok_embd_rb_ > 0) ? own_tok_embd_rb_   : target.tok_embd_rb;

        for (int t = 0; t < B; ++t) {
            const int tid = (tok_ids[t] >= 0 && tok_ids[t] < V) ? static_cast<int>(tok_ids[t]) : 0;
            dequant_row_any(emb_ptr + static_cast<size_t>(tid) * emb_rb,
                            emb_type, H, emb.data());
            if (emb_sc != 1.0f) {
                for (int i = 0; i < H; ++i) emb[static_cast<size_t>(i)] *= emb_sc;
            }
            const float* h_in_t = prev_hiddens[t];
            rmsnorm_f32(emb.data(), enorm_p, H, cfg_.rms_eps, en.data());
            rmsnorm_f32(h_in_t,     hnorm_p, H, cfg_.rms_eps, hn.data());

            float* cat_dst = eh_cat.data() + static_cast<size_t>(t) * static_cast<size_t>(2 * H);
            if (cfg_.concat_hn_first) {
                std::memcpy(cat_dst,     hn.data(), static_cast<size_t>(H) * sizeof(float));
                std::memcpy(cat_dst + H, en.data(), static_cast<size_t>(H) * sizeof(float));
            } else {
                std::memcpy(cat_dst,     en.data(), static_cast<size_t>(H) * sizeof(float));
                std::memcpy(cat_dst + H, hn.data(), static_cast<size_t>(H) * sizeof(float));
            }
            xq2h[static_cast<size_t>(t)].prepare(cat_dst, 2 * H);
            xq2h_ptrs[static_cast<size_t>(t)] = &xq2h[static_cast<size_t>(t)];
            float* x_t = x.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            y_ptrs[static_cast<size_t>(t)] = x_t;

            if (is_mid_concat) {
                // EAGLE-3 residual anchor: `norm_before_residual ? hn : h_in_t`
                const float* res_src = cfg_.norm_before_residual ? hn.data() : h_in_t;
                std::memcpy(x_t, res_src, static_cast<size_t>(H) * sizeof(float));
            }
        }

        if (is_mid_concat) {
            // EAGLE-3: Q/K/V projections take 2*H directly (`xq2h_ptrs`)!
            run_attention_subblock_multi_slot(pool, pos_arr, kv_slot_arr, kv_ptrs, B, xq2h_ptrs.data(), sub.data());
            vec_add_inplace(x.data(), sub.data(), B * H);
        } else {
            // 1-tap MTP: eh_proj (2H->H) -> attn_norm -> Q/K/V (H)
            cpu_gemm_batch(pool, w_eh_proj_, xq2h_ptrs.data(), B, y_ptrs.data(), false, 1.0f);
            if (static_cast<int>(eh_proj_bias_.size()) >= H) {
                for (int t = 0; t < B; ++t) {
                    vec_add_inplace(x.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                                    eh_proj_bias_.data(), H);
                }
            }
            auto& xq      = scratch_.xq;      if (static_cast<int>(xq.size()) < B) xq.resize(static_cast<size_t>(B));
            auto& xq_ptrs = scratch_.xq_ptrs; xq_ptrs.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                rmsnorm_f32(x.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                            attn_norm_.data(), H, cfg_.rms_eps,
                            xn.data() + static_cast<size_t>(t) * static_cast<size_t>(H));
                xq[static_cast<size_t>(t)].prepare(xn.data() + static_cast<size_t>(t) * static_cast<size_t>(H), H);
                xq_ptrs[static_cast<size_t>(t)] = &xq[static_cast<size_t>(t)];
            }
            run_attention_subblock_multi_slot(pool, pos_arr, kv_slot_arr, kv_ptrs, B, xq_ptrs.data(), sub.data());
            vec_add_inplace(x.data(), sub.data(), B * H);
        }

        // Single Transformer Layer — Sparse-MoE or Dense SwiGLU/GeGLU FFN
        run_ffn_subblock(pool, B, x.data(), sub.data(), xn.data(), max_experts_override);

        if (out_hiddens) {
            std::memcpy(out_hiddens, x.data(), static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(float));
        }
        return true;
    }

    bool run_layer_batch(CpuPool& pool,
                         const float* prev_hiddens,
                         const int32_t* tok_ids,
                         int pos0,
                         int B,
                         const TrunkDraftViews& target,
                         float* out_hiddens,
                         int max_experts_override) {
        int kv_slot0 = 0;
        if (!align_kv_for_write(state_, pos0, B, kv_slot0)) return false;

        const int H = cfg_.n_embd;
        scratch_.ms_h_ptrs.resize(static_cast<size_t>(B));
        scratch_.ms_pos.resize(static_cast<size_t>(B));
        scratch_.ms_kv_slots.resize(static_cast<size_t>(B));
        scratch_.ms_kv_ptrs.resize(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            scratch_.ms_h_ptrs[static_cast<size_t>(t)]   = prev_hiddens + static_cast<size_t>(t) * static_cast<size_t>(H);
            scratch_.ms_pos[static_cast<size_t>(t)]      = pos0 + t;
            scratch_.ms_kv_slots[static_cast<size_t>(t)] = kv_slot0 + t;
            scratch_.ms_kv_ptrs[static_cast<size_t>(t)]  = &state_.kv_cache;
        }
        if (!run_layer_multi_slot(pool,
                                  scratch_.ms_h_ptrs.data(),
                                  tok_ids,
                                  scratch_.ms_pos.data(),
                                  scratch_.ms_kv_slots.data(),
                                  scratch_.ms_kv_ptrs.data(),
                                  B,
                                  target,
                                  out_hiddens,
                                  max_experts_override)) {
            return false;
        }
        state_.cur_pos = pos0 + B;
        return true;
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

    void run_attention_subblock_multi_slot(CpuPool& pool,
                                           const int* pos_arr,
                                           const int* kv_slot_arr,
                                           TieredKvLayerCache* const* kv_ptrs,
                                           int B,
                                           const ActQ8* const* xq_ptrs,
                                           float* sub_out) {
        const int H   = cfg_.n_embd;
        const int nq  = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int hd  = cfg_.head_dim;
        const int q_stride_per_head = cfg_.has_q_gate ? (hd * 2) : hd;
        const int q_dim  = nq * q_stride_per_head;
        const int kv_dim = nkv * hd;

        auto& q_all = scratch_.q_all; q_all.resize(static_cast<size_t>(B) * static_cast<size_t>(q_dim));
        auto& k_all = scratch_.k_all; k_all.resize(static_cast<size_t>(B) * static_cast<size_t>(kv_dim));
        auto& v_all = scratch_.v_all; v_all.resize(static_cast<size_t>(B) * static_cast<size_t>(kv_dim));
        auto& pq    = scratch_.pq;    pq.resize(static_cast<size_t>(B));
        auto& pk    = scratch_.pk;    pk.resize(static_cast<size_t>(B));
        auto& pv    = scratch_.pv;    pv.resize(static_cast<size_t>(B));

        for (int t = 0; t < B; ++t) {
            pq[static_cast<size_t>(t)] = q_all.data() + static_cast<size_t>(t) * static_cast<size_t>(q_dim);
            pk[static_cast<size_t>(t)] = k_all.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
            pv[static_cast<size_t>(t)] = v_all.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
        }

        const bool has_q_bias = (static_cast<int>(q_bias_.size()) >= q_dim);
        const bool has_k_bias = (static_cast<int>(k_bias_.size()) >= kv_dim);
        const bool has_v_bias = (static_cast<int>(v_bias_.size()) >= kv_dim);
        bool qkv_bias_done = false;

        if (w_qkv_attn_.valid()) {
            const int qkv_d = q_dim + 2 * kv_dim;
            auto& fused = scratch_.fused_qkv; fused.resize(static_cast<size_t>(B) * static_cast<size_t>(qkv_d));
            auto& pf    = scratch_.pf;        pf.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                pf[static_cast<size_t>(t)] = fused.data() + static_cast<size_t>(t) * static_cast<size_t>(qkv_d);
            }
            cpu_gemm_batch(pool, w_qkv_attn_, xq_ptrs, B, pf.data());
            for (int t = 0; t < B; ++t) {
                std::memcpy(pq[static_cast<size_t>(t)], pf[static_cast<size_t>(t)], static_cast<size_t>(q_dim) * sizeof(float));
                std::memcpy(pk[static_cast<size_t>(t)], pf[static_cast<size_t>(t)] + q_dim, static_cast<size_t>(kv_dim) * sizeof(float));
                std::memcpy(pv[static_cast<size_t>(t)], pf[static_cast<size_t>(t)] + q_dim + kv_dim, static_cast<size_t>(kv_dim) * sizeof(float));
            }
        } else if (w_v_.valid()) {
            if (B <= 9 && (has_q_bias || has_k_bias || has_v_bias)) {
                pool.run([&](int tid, int nt) {
                    cpu_gemm_batch_slice(w_q_, tid, nt, xq_ptrs, B, pq.data(), false, 1.0f);
                    if (has_q_bias) {
                        int r0 = 0, r1 = 0;
                        gemm_slice_row_range(w_q_, tid, nt, r0, r1);
                        r1 = std::min(r1, q_dim);
                        const int rlen = r1 - r0;
                        if (rlen > 0) {
                            const float* qb = q_bias_.data() + r0;
                            for (int t = 0; t < B; ++t) vec_add_inplace(pq[static_cast<size_t>(t)] + r0, qb, rlen);
                        }
                    }
                    cpu_gemm_batch_slice(w_k_, tid, nt, xq_ptrs, B, pk.data(), false, 1.0f);
                    if (has_k_bias) {
                        int r0 = 0, r1 = 0;
                        gemm_slice_row_range(w_k_, tid, nt, r0, r1);
                        r1 = std::min(r1, kv_dim);
                        const int rlen = r1 - r0;
                        if (rlen > 0) {
                            const float* kb = k_bias_.data() + r0;
                            for (int t = 0; t < B; ++t) vec_add_inplace(pk[static_cast<size_t>(t)] + r0, kb, rlen);
                        }
                    }
                    cpu_gemm_batch_slice(w_v_, tid, nt, xq_ptrs, B, pv.data(), false, 1.0f);
                    if (has_v_bias) {
                        int r0 = 0, r1 = 0;
                        gemm_slice_row_range(w_v_, tid, nt, r0, r1);
                        r1 = std::min(r1, kv_dim);
                        const int rlen = r1 - r0;
                        if (rlen > 0) {
                            const float* vb = v_bias_.data() + r0;
                            for (int t = 0; t < B; ++t) vec_add_inplace(pv[static_cast<size_t>(t)] + r0, vb, rlen);
                        }
                    }
                });
                qkv_bias_done = true;
            } else {
                MultiGemmJob qkv_jobs[3] = {
                    { &w_q_, pq.data() },
                    { &w_k_, pk.data() },
                    { &w_v_, pv.data() }
                };
                cpu_gemm_batch_multi(pool, qkv_jobs, 3, xq_ptrs, B);
            }
        } else {
            MultiGemmJob qk_jobs[2] = {
                { &w_q_, pq.data() },
                { &w_k_, pk.data() }
            };
            cpu_gemm_batch_multi(pool, qk_jobs, 2, xq_ptrs, B);
            std::memcpy(v_all.data(), k_all.data(), static_cast<size_t>(B) * static_cast<size_t>(kv_dim) * sizeof(float));
        }

        if (!qkv_bias_done) {
            if (has_k_bias) {
                for (int t = 0; t < B; ++t) vec_add_inplace(pk[static_cast<size_t>(t)], k_bias_.data(), kv_dim);
            }
            if (has_v_bias) {
                for (int t = 0; t < B; ++t) vec_add_inplace(pv[static_cast<size_t>(t)], v_bias_.data(), kv_dim);
            }
        }
        const bool q_bias_pending = has_q_bias && !qkv_bias_done;

        const int half = static_cast<int>(rope_inv_freq_.size());
        scratch_.rope_cos.resize(static_cast<size_t>(B) * static_cast<size_t>(half));
        scratch_.rope_sin.resize(static_cast<size_t>(B) * static_cast<size_t>(half));

        const bool interleaved = cfg_.rope_interleaved;
        auto apply_rope_cs = [&](float* v, const float* rcos, const float* rsin) {
            if (interleaved) {
                for (int d = 0; d < half; ++d) {
                    const float c = rcos[d], s = rsin[d];
                    const float x0 = v[2 * d], x1 = v[2 * d + 1];
                    v[2 * d]     = x0 * c - x1 * s;
                    v[2 * d + 1] = x0 * s + x1 * c;
                }
            } else {
                for (int d = 0; d < half; ++d) {
                    const float c = rcos[d], s = rsin[d];
                    const float x0 = v[d], x1 = v[d + half];
                    v[d]        = x0 * c - x1 * s;
                    v[d + half] = x0 * s + x1 * c;
                }
            }
        };

        for (int t = 0; t < B; ++t) {
            const int pos     = pos_arr[t];
            const int kv_slot = kv_slot_arr[t];
            TieredKvLayerCache& kvc = *kv_ptrs[t];
            float* rcos = scratch_.rope_cos.data() + static_cast<size_t>(t) * static_cast<size_t>(half);
            float* rsin = scratch_.rope_sin.data() + static_cast<size_t>(t) * static_cast<size_t>(half);
            for (int d = 0; d < half; ++d) {
                const float inv_f = rope_inv_freq_[static_cast<size_t>(d)];
                if (inv_f == 0.0f) {
                    rcos[d] = 1.0f;
                    rsin[d] = 0.0f;
                } else {
                    const float ang = static_cast<float>(pos) * inv_f;
                    rcos[d] = std::cos(ang);
                    rsin[d] = std::sin(ang);
                }
            }
            for (int hk = 0; hk < nkv; ++hk) {
                float* kh_p = k_all.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim) +
                              static_cast<size_t>(hk) * static_cast<size_t>(hd);
                float* vh_p = v_all.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim) +
                              static_cast<size_t>(hk) * static_cast<size_t>(hd);
                if (!k_norm_.empty()) rmsnorm_f32(kh_p, k_norm_.data(), hd, cfg_.rms_eps, kh_p);
                apply_rope_cs(kh_p, rcos, rsin);
                kvc.write_head(kv_slot, hk, kh_p, vh_p);
            }
            kvc.commit_token(kv_slot);
        }

        const float attn_scale = (cfg_.attn_scale_override > 0.0f)
                               ? cfg_.attn_scale_override
                               : (1.0f / std::sqrt(static_cast<float>(hd)));
        const int g_mul = std::max(1, nq / nkv);
        const int a_dim = nq * hd;
        auto& aout = scratch_.aout;
        aout.resize(static_cast<size_t>(B) * static_cast<size_t>(a_dim));

        // GQA batched attention + FUSED parallel Q-bias/Q-norm/Q-RoPE across all nq heads!
        pool.run([&](int tid, int nt) {
            const int n_groups_per_kv = std::max(1, std::min(g_mul, (nt + nkv - 1) / nkv));
            const int total_jobs = nkv * n_groups_per_kv;
            const int j0 = (tid * total_jobs) / nt;
            const int j1 = ((tid + 1) * total_jobs) / nt;

            constexpr int MAX_Q_BATCH = 64;
            int          pos_buf[MAX_Q_BATCH];
            const float* qv_buf[MAX_Q_BATCH];
            float*       out_buf[MAX_Q_BATCH];
            const bool   has_q_norm = !q_norm_.empty();
            const float* qn_w = has_q_norm ? q_norm_.data() : nullptr;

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

                TieredKvLayerCache* cur_kvc = nullptr;
                int n_q = 0;
                auto flush_batch = [&]() {
                    if (n_q == 0 || !cur_kvc) return;
                    if (n_q == 1) {
                        cur_kvc->attend_query_head(pos_buf[0], hk, qv_buf[0], attn_scale,
                                                   TieredKvLayerCache::DEFAULT_TOP_COLD_PAGES, out_buf[0]);
                    } else {
                        cur_kvc->attend_query_heads_batch(pos_buf, hk, qv_buf, n_q, attn_scale,
                                                          TieredKvLayerCache::DEFAULT_TOP_COLD_PAGES, out_buf);
                    }
                    if (cfg_.has_q_gate) {
                        for (int i = 0; i < n_q; ++i) {
                            const float* gv = qv_buf[i] + hd;
                            float* dst = out_buf[i];
                            for (int d = 0; d < hd; ++d) {
                                dst[d] /= (1.0f + std::exp(-gv[d]));
                            }
                        }
                    }
                    n_q = 0;
                };
                for (int t = 0; t < B; ++t) {
                    TieredKvLayerCache* kvc_t = kv_ptrs[t];
                    if (n_q > 0 && kvc_t != cur_kvc) {
                        flush_batch();
                    }
                    cur_kvc = kvc_t;
                    const int kv_slot = kv_slot_arr[t];
                    const float* rcos = scratch_.rope_cos.data() + static_cast<size_t>(t) * static_cast<size_t>(half);
                    const float* rsin = scratch_.rope_sin.data() + static_cast<size_t>(t) * static_cast<size_t>(half);
                    for (int qh = q0; qh < q1; ++qh) {
                        float* qh_p = q_all.data() + static_cast<size_t>(t) * static_cast<size_t>(q_dim) +
                                      static_cast<size_t>(qh) * static_cast<size_t>(q_stride_per_head);
                        if (q_bias_pending) {
                            vec_add_inplace(qh_p, q_bias_.data() + static_cast<size_t>(qh) * static_cast<size_t>(q_stride_per_head), q_stride_per_head);
                        }
                        if (has_q_norm) rmsnorm_f32(qh_p, qn_w, hd, cfg_.rms_eps, qh_p);
                        apply_rope_cs(qh_p, rcos, rsin);
                        pos_buf[n_q] = kv_slot;
                        qv_buf[n_q]  = qh_p;
                        out_buf[n_q] = aout.data() + static_cast<size_t>(t) * static_cast<size_t>(a_dim) +
                                       static_cast<size_t>(qh) * static_cast<size_t>(hd);
                        if (++n_q == MAX_Q_BATCH) flush_batch();
                    }
                }
                flush_batch();
            }
        });

        auto& aq       = scratch_.aq;       if (static_cast<int>(aq.size()) < B) aq.resize(static_cast<size_t>(B));
        auto& aq_ptrs  = scratch_.aq_ptrs;  aq_ptrs.resize(static_cast<size_t>(B));
        auto& sub_ptrs = scratch_.sub_ptrs; sub_ptrs.resize(static_cast<size_t>(B));
        if (pool.n_threads > 1 && (B >= 16 || (B >= 2 && a_dim >= 4096 && pool.n_threads >= 4))) {
            pool.run([&](int tid, int nt) {
                for (int t = tid; t < B; t += nt) {
                    aq[static_cast<size_t>(t)].prepare(aout.data() + static_cast<size_t>(t) * static_cast<size_t>(a_dim), a_dim);
                    aq_ptrs[static_cast<size_t>(t)]  = &aq[static_cast<size_t>(t)];
                    sub_ptrs[static_cast<size_t>(t)] = sub_out + static_cast<size_t>(t) * static_cast<size_t>(H);
                }
            });
        } else {
            for (int t = 0; t < B; ++t) {
                aq[static_cast<size_t>(t)].prepare(aout.data() + static_cast<size_t>(t) * static_cast<size_t>(a_dim), a_dim);
                aq_ptrs[static_cast<size_t>(t)]  = &aq[static_cast<size_t>(t)];
                sub_ptrs[static_cast<size_t>(t)] = sub_out + static_cast<size_t>(t) * static_cast<size_t>(H);
            }
        }
        if (static_cast<int>(o_bias_.size()) >= H && B <= 9 && w_o_.valid()) {
            pool.run([&](int tid, int nt) {
                cpu_gemm_batch_slice(w_o_, tid, nt, aq_ptrs.data(), B, sub_ptrs.data(), false, 1.0f);
                int r0 = 0, r1 = 0;
                gemm_slice_row_range(w_o_, tid, nt, r0, r1);
                r1 = std::min(r1, H);
                const int rlen = r1 - r0;
                if (rlen > 0) {
                    const float* ob = o_bias_.data() + r0;
                    for (int t = 0; t < B; ++t) vec_add_inplace(sub_ptrs[static_cast<size_t>(t)] + r0, ob, rlen);
                }
            });
        } else {
            cpu_gemm_batch(pool, w_o_, aq_ptrs.data(), B, sub_ptrs.data());
            if (static_cast<int>(o_bias_.size()) >= H) {
                for (int t = 0; t < B; ++t) {
                    vec_add_inplace(sub_ptrs[static_cast<size_t>(t)], o_bias_.data(), H);
                }
            }
        }
    }

    void run_ffn_subblock(CpuPool& pool,
                          int B,
                          float* x,
                          float* sub,
                          float* xn,
                          int max_experts_override) {
        const int H  = cfg_.n_embd;
        const int NE = std::max(1, cfg_.n_expert);

        auto& rlog    = scratch_.rlog;    rlog.resize(static_cast<size_t>(B) * static_cast<size_t>(NE));
        auto& xq      = scratch_.xq;      if (static_cast<int>(xq.size()) < B) xq.resize(static_cast<size_t>(B));
        auto& xq_ptrs = scratch_.xq_ptrs; xq_ptrs.resize(static_cast<size_t>(B));
        auto& y_ptrs  = scratch_.y_ptrs;  y_ptrs.resize(static_cast<size_t>(B));

        auto prep_tok = [&](int t) {
            float* xt  = x + static_cast<size_t>(t) * static_cast<size_t>(H);
            float* xnt = xn + static_cast<size_t>(t) * static_cast<size_t>(H);
            float* st  = sub + static_cast<size_t>(t) * static_cast<size_t>(H);
            rmsnorm_f32(xt, post_attn_norm_.data(), H, cfg_.rms_eps, xnt);
            xq[static_cast<size_t>(t)].prepare(xnt, H);
            std::memset(st, 0, static_cast<size_t>(H) * sizeof(float));
            xq_ptrs[static_cast<size_t>(t)] = &xq[static_cast<size_t>(t)];
            y_ptrs[static_cast<size_t>(t)]  = rlog.data() + static_cast<size_t>(t) * static_cast<size_t>(NE);
        };
        if (pool.n_threads > 1 && (B >= 16 || (B >= 2 && H >= 2048 && pool.n_threads >= 4))) {
            pool.run([&](int tid, int nt) {
                for (int t = tid; t < B; t += nt) prep_tok(t);
            });
        } else {
            for (int t = 0; t < B; ++t) prep_tok(t);
        }

        const bool use_routed = cfg_.is_moe && (max_experts_override != 0);
        const int raw_tk = (max_experts_override > 0)
                         ? std::min(cfg_.n_expert_used, max_experts_override)
                         : cfg_.n_expert_used;
        const int TK = std::max(1, std::min(cfg_.n_expert, raw_tk));

        // Case A: Routed MoE + Shared Expert (Fused Barrier 1 + work-balanced Shared Down!)
        if (use_routed && cfg_.has_shared_expert) {
            const int SI = w_sh_gate_.N;
            auto& sg = scratch_.sg; sg.resize(static_cast<size_t>(B) * static_cast<size_t>(SI));
            auto& su = scratch_.su; su.resize(static_cast<size_t>(B) * static_cast<size_t>(SI));
            auto& sd = scratch_.sd; sd.resize(static_cast<size_t>(B) * static_cast<size_t>(H));
            auto& pg = scratch_.pg; pg.resize(static_cast<size_t>(B));
            auto& pu = scratch_.pu; pu.resize(static_cast<size_t>(B));
            auto& pd = scratch_.pd; pd.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                pg[static_cast<size_t>(t)] = sg.data() + static_cast<size_t>(t) * static_cast<size_t>(SI);
                pu[static_cast<size_t>(t)] = su.data() + static_cast<size_t>(t) * static_cast<size_t>(SI);
                pd[static_cast<size_t>(t)] = sd.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            }

            const bool both_raw = (!w_sh_gate_.repacked && !w_sh_up_.repacked);
            const bool both_rep = (w_sh_gate_.repacked && w_sh_gate_.repacked->valid() &&
                                   w_sh_up_.repacked   && w_sh_up_.repacked->valid());
            const bool fuse_act = (B <= 9) && (both_raw || both_rep);
            if (fuse_act) {
                pool.run([&](int tid, int nt) {
                    cpu_gemm_batch_slice(w_router_,  tid, nt, xq_ptrs.data(), B, y_ptrs.data(), false, 1.0f);
                    cpu_gemm_batch_slice(w_sh_gate_, tid, nt, xq_ptrs.data(), B, pg.data(),     false, 1.0f);
                    cpu_gemm_batch_slice(w_sh_up_,   tid, nt, xq_ptrs.data(), B, pu.data(),     false, 1.0f);
                    int r0 = 0, r1 = 0;
                    gemm_slice_row_range(w_sh_gate_, tid, nt, r0, r1);
                    const int rlen = r1 - r0;
                    if (rlen > 0) {
                        for (int t = 0; t < B; ++t) {
                            vec_act_mul_inplace(pg[static_cast<size_t>(t)] + r0,
                                                pu[static_cast<size_t>(t)] + r0, rlen, cfg_.use_gelu);
                        }
                    }
                });
            } else {
                MultiGemmJob jobs[3] = {
                    { &w_router_,  y_ptrs.data() },
                    { &w_sh_gate_, pg.data()     },
                    { &w_sh_up_,   pu.data()     }
                };
                cpu_gemm_batch_multi(pool, jobs, 3, xq_ptrs.data(), B);
                for (int t = 0; t < B; ++t) {
                    vec_act_mul_inplace(pg[static_cast<size_t>(t)], pu[static_cast<size_t>(t)], SI, cfg_.use_gelu);
                }
            }

            auto& eids    = scratch_.eids;    eids.resize(static_cast<size_t>(B) * static_cast<size_t>(TK));
            auto& ewts    = scratch_.ewts;    ewts.resize(static_cast<size_t>(B) * static_cast<size_t>(TK));
            auto& mq      = scratch_.mq;      if (static_cast<int>(mq.size()) < B) mq.resize(static_cast<size_t>(B));
            auto& mq_ptrs = scratch_.mq_ptrs; mq_ptrs.resize(static_cast<size_t>(B));

            for (int t = 0; t < B; ++t) {
                route_experts(rlog.data() + static_cast<size_t>(t) * static_cast<size_t>(NE),
                              cfg_.n_expert, TK,
                              eids.data() + static_cast<size_t>(t) * static_cast<size_t>(TK),
                              ewts.data() + static_cast<size_t>(t) * static_cast<size_t>(TK));
                mq[static_cast<size_t>(t)].prepare(pg[static_cast<size_t>(t)], SI);
                mq_ptrs[static_cast<size_t>(t)] = &mq[static_cast<size_t>(t)];
            }

            // Work-balanced Shared Down overlap check (prevents 45-core Stage-1 stall on high-core CPUs!)
            bool overlap_sh_down = false;
            if (B <= 8) {
                const int nt = std::max(1, pool.n_threads);
                if (nt == 1) {
                    overlap_sh_down = true;
                } else {
                    const int total_a = B * TK;
                    int n_unique = 0;
                    int max_m = 1;
                    if (total_a > 0 && total_a <= 128) {
                        int tmp_ids[128];
                        std::memcpy(tmp_ids, eids.data(), static_cast<size_t>(total_a) * sizeof(int));
                        std::sort(tmp_ids, tmp_ids + total_a);
                        int run = 1;
                        n_unique = 1;
                        for (int i = 1; i < total_a; ++i) {
                            if (tmp_ids[i] == tmp_ids[i - 1]) {
                                ++run;
                                if (run > max_m) max_m = run;
                            } else {
                                ++n_unique;
                                run = 1;
                            }
                        }
                    } else {
                        n_unique = nt;
                    }
                    const int64_t I_exp = std::max<int64_t>(1, cfg_.n_ff_exp);
                    const int64_t SI64  = std::max<int64_t>(1, SI);
                    const bool path_3a  = (n_unique >= nt) || (n_unique >= 8 && cfg_.n_ff_exp <= 512 && B <= 4);
                    if (path_3a) {
                        if (n_unique >= nt) {
                            overlap_sh_down = (SI64 * (nt - 1) <= 3LL * static_cast<int64_t>(n_unique) * I_exp) &&
                                              (SI64 * (nt - 1) <= 3LL * static_cast<int64_t>(TK) * I_exp);
                        } else {
                            overlap_sh_down = (static_cast<int64_t>(B) * SI64 <= 3LL * I_exp * static_cast<int64_t>(max_m));
                        }
                    } else {
                        overlap_sh_down = (SI64 * (nt - 1) <= 2LL * static_cast<int64_t>(n_unique) * I_exp) &&
                                          (SI64 * (nt - 1) <= 2LL * static_cast<int64_t>(TK) * I_exp);
                    }
                }
            }

            if (overlap_sh_down) {
                cpu_moe_experts_batched(
                    pool, B, H, cfg_.n_ff_exp, TK, cfg_.use_gelu,
                    xn, eids.data(), ewts.data(), sub,
                    [this](int eid) { return make_expert_slice(eid); },
                    moe_scratch_,
                    [&]() {
                        cpu_gemm_batch_slice(w_sh_down_, 0, 1, mq_ptrs.data(), B, pd.data(), false, 1.0f);
                    });
            } else {
                cpu_moe_experts_batched(
                    pool, B, H, cfg_.n_ff_exp, TK, cfg_.use_gelu,
                    xn, eids.data(), ewts.data(), sub,
                    [this](int eid) { return make_expert_slice(eid); },
                    moe_scratch_);
                cpu_gemm_batch(pool, w_sh_down_, mq_ptrs.data(), B, pd.data(), false, 1.0f);
            }

            const bool has_sh_gate = (static_cast<int>(sh_gate_inp_.size()) >= H);
            for (int t = 0; t < B; ++t) {
                float sh_sc = 1.0f;
                if (has_sh_gate) {
                    float dot = 0.0f;
                    const float* xt = xn + static_cast<size_t>(t) * static_cast<size_t>(H);
                    for (int i = 0; i < H; ++i) dot += sh_gate_inp_[static_cast<size_t>(i)] * xt[i];
                    sh_sc = 1.0f / (1.0f + std::exp(-dot));
                }
                float* st = sub + static_cast<size_t>(t) * static_cast<size_t>(H);
                vec_add_inplace(st, pd[static_cast<size_t>(t)], H, sh_sc);
                vec_add_inplace(x + static_cast<size_t>(t) * static_cast<size_t>(H), st, H);
            }
            return;
        }

        // Case B: Routed MoE only
        if (use_routed) {
            cpu_gemm_batch(pool, w_router_, xq_ptrs.data(), B, y_ptrs.data());
            auto& eids = scratch_.eids; eids.resize(static_cast<size_t>(B) * static_cast<size_t>(TK));
            auto& ewts = scratch_.ewts; ewts.resize(static_cast<size_t>(B) * static_cast<size_t>(TK));
            for (int t = 0; t < B; ++t) {
                route_experts(rlog.data() + static_cast<size_t>(t) * static_cast<size_t>(NE),
                              cfg_.n_expert, TK,
                              eids.data() + static_cast<size_t>(t) * static_cast<size_t>(TK),
                              ewts.data() + static_cast<size_t>(t) * static_cast<size_t>(TK));
            }
            cpu_moe_experts_batched(
                pool, B, H, cfg_.n_ff_exp, TK, cfg_.use_gelu,
                xn, eids.data(), ewts.data(), sub,
                [this](int eid) { return make_expert_slice(eid); },
                moe_scratch_);
        }

        // Case C: Shared Expert only / Dense FFN (EAGLE-3 SwiGLU / GeGLU!)
        if (cfg_.has_shared_expert) {
            const int SI = w_sh_gate_.N;
            auto& sg = scratch_.sg; sg.resize(static_cast<size_t>(B) * static_cast<size_t>(SI));
            auto& su = scratch_.su; su.resize(static_cast<size_t>(B) * static_cast<size_t>(SI));
            auto& sd = scratch_.sd; sd.resize(static_cast<size_t>(B) * static_cast<size_t>(H));
            auto& pg = scratch_.pg; pg.resize(static_cast<size_t>(B));
            auto& pu = scratch_.pu; pu.resize(static_cast<size_t>(B));
            auto& pd = scratch_.pd; pd.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                pg[static_cast<size_t>(t)] = sg.data() + static_cast<size_t>(t) * static_cast<size_t>(SI);
                pu[static_cast<size_t>(t)] = su.data() + static_cast<size_t>(t) * static_cast<size_t>(SI);
                pd[static_cast<size_t>(t)] = sd.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            }
            const bool both_raw = (!w_sh_gate_.repacked && !w_sh_up_.repacked);
            const bool both_rep = (w_sh_gate_.repacked && w_sh_gate_.repacked->valid() &&
                                   w_sh_up_.repacked   && w_sh_up_.repacked->valid());
            if (B <= 9 && (both_raw || both_rep)) {
                pool.run([&](int tid, int nt) {
                    cpu_gemm_batch_slice(w_sh_gate_, tid, nt, xq_ptrs.data(), B, pg.data(), false, 1.0f);
                    cpu_gemm_batch_slice(w_sh_up_,   tid, nt, xq_ptrs.data(), B, pu.data(), false, 1.0f);
                    int r0 = 0, r1 = 0;
                    gemm_slice_row_range(w_sh_gate_, tid, nt, r0, r1);
                    const int rlen = r1 - r0;
                    if (rlen > 0) {
                        for (int t = 0; t < B; ++t) {
                            vec_act_mul_inplace(pg[static_cast<size_t>(t)] + r0,
                                                pu[static_cast<size_t>(t)] + r0, rlen, cfg_.use_gelu);
                        }
                    }
                });
            } else {
                MultiGemmJob sh_jobs[2] = {
                    { &w_sh_gate_, pg.data() },
                    { &w_sh_up_,   pu.data() }
                };
                cpu_gemm_batch_multi(pool, sh_jobs, 2, xq_ptrs.data(), B);
                for (int t = 0; t < B; ++t) {
                    vec_act_mul_inplace(pg[static_cast<size_t>(t)], pu[static_cast<size_t>(t)], SI, cfg_.use_gelu);
                }
            }
            auto& mq      = scratch_.mq;      if (static_cast<int>(mq.size()) < B) mq.resize(static_cast<size_t>(B));
            auto& mq_ptrs = scratch_.mq_ptrs; mq_ptrs.resize(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                mq[static_cast<size_t>(t)].prepare(pg[static_cast<size_t>(t)], SI);
                mq_ptrs[static_cast<size_t>(t)] = &mq[static_cast<size_t>(t)];
            }
            cpu_gemm_batch(pool, w_sh_down_, mq_ptrs.data(), B, pd.data(), false, 1.0f);
            for (int t = 0; t < B; ++t) {
                float sh_sc = 1.0f;
                if (static_cast<int>(sh_gate_inp_.size()) >= H) {
                    float dot = 0.0f;
                    const float* xt = xn + static_cast<size_t>(t) * static_cast<size_t>(H);
                    for (int i = 0; i < H; ++i) dot += sh_gate_inp_[static_cast<size_t>(i)] * xt[i];
                    sh_sc = 1.0f / (1.0f + std::exp(-dot));
                }
                float* st = sub + static_cast<size_t>(t) * static_cast<size_t>(H);
                vec_add_inplace(st, pd[static_cast<size_t>(t)], H, sh_sc);
                vec_add_inplace(x + static_cast<size_t>(t) * static_cast<size_t>(H), st, H);
            }
            return;
        }

        vec_add_inplace(x, sub, B * H);
    }

    // =========================================================================
    // Final RMSNorm + Compact Draft LM Head (with `d2t`) OR Shared Trunk LM Head
    // =========================================================================
    int32_t project_lm_head(CpuPool& pool,
                            const float* h_pre,
                            const TrunkDraftViews& target,
                            float* out_p_top1,
                            float* out_logits,
                            float* out_normed_hidden) {
        const int H = cfg_.n_embd;
        const int V = target.n_vocab;
        const bool has_own_lm     = w_draft_lm_head_.valid();
        const bool compact_own_lm = has_own_lm && (!d2t_.empty() || w_draft_lm_head_.N != V);
        const MatrixView& lm_mat  = has_own_lm ? w_draft_lm_head_ : target.lm_head;
        if (V <= 0 || !lm_mat.valid()) return -1;

        const float* head_norm = !mtp_norm_.empty() ? mtp_norm_.data() : target.shared_head_norm;
        auto& xn = scratch_.xn;
        xn.resize(static_cast<size_t>(H));
        rmsnorm_f32(h_pre, head_norm, H, cfg_.rms_eps, xn.data());
        if (out_normed_hidden) {
            std::memcpy(out_normed_hidden, xn.data(), static_cast<size_t>(H) * sizeof(float));
        }

        if (scratch_.lm_xq.empty()) scratch_.lm_xq.resize(1);
        scratch_.lm_xq[0].prepare(xn.data(), H);
        const ActQ8* xp = &scratch_.lm_xq[0];

        const float softcap = cfg_.has_softcap_override ? cfg_.final_logit_softcapping : target.final_logit_softcapping;

        if (compact_own_lm) {
            const int eval_n = w_draft_lm_head_.N;
            if (eval_n <= 0) return -1;
            float* lg_dst = out_logits
                          ? out_logits
                          : (scratch_.logits_buf.resize(static_cast<size_t>(eval_n)), scratch_.logits_buf.data());
            cpu_gemv(pool, w_draft_lm_head_, *xp, lg_dst, false, 1.0f);
            if (softcap > 0.0f && (out_p_top1 != nullptr || out_logits != nullptr)) {
                vec_softcap_inplace(lg_dst, eval_n, softcap);
            }
            int best_i = 0;
            float best_v = lg_dst[0];
            for (int i = 1; i < eval_n; ++i) {
                if (lg_dst[i] > best_v) {
                    best_v = lg_dst[i];
                    best_i = i;
                }
            }
            if (out_p_top1) {
                const float thresh = best_v - 14.0f;
                float sum_exp = 0.0f;
                for (int i = 0; i < eval_n; ++i) {
                    if (lg_dst[i] > thresh) sum_exp += std::exp(lg_dst[i] - best_v);
                }
                *out_p_top1 = (sum_exp > 1e-12f) ? (1.0f / sum_exp) : 0.0f;
            }
            return map_draft_to_target(static_cast<int32_t>(best_i), V);
        }

        // Full-vocab LM head (shared trunk OR embedded `nextn.shared_head_head`) + optional ActiveVocabShortlist
        const int* sl_ids = nullptr;
        int sl_n = 0;
        if (target.shortlist != nullptr && !target.shortlist->empty() && !target.shortlist->covers_full_vocab()) {
            sl_ids = target.shortlist->data();
            sl_n   = target.shortlist->size();
        } else if (target.shortlist_ids != nullptr && target.shortlist_n > 0 && target.shortlist_n < V) {
            sl_ids = target.shortlist_ids;
            sl_n   = target.shortlist_n;
        } else if (target.shortlist_ids == nullptr && target.shortlist_n > 0 && target.shortlist_n < V) {
            sl_ids = nullptr;
            sl_n   = target.shortlist_n;
        }

        const bool use_explicit_list = (sl_ids != nullptr && sl_n > 0 && lm_mat.raw != nullptr);
        const int eval_n = use_explicit_list ? sl_n : ((sl_n > 0 && sl_n < V) ? sl_n : V);
        float* lg_dst = out_logits
                      ? out_logits
                      : (scratch_.logits_buf.resize(static_cast<size_t>(eval_n)), scratch_.logits_buf.data());

        if (use_explicit_list) {
            const MatrixView& lm = lm_mat;
            const size_t rb = (lm.row_stride > 0) ? lm.row_stride : quant_row_bytes(lm.ggml_type, lm.K);
            const uint8_t* raw_base = lm.raw;
            const uint32_t ltype = lm.ggml_type;
            const int lK = lm.K;
            pool.run([&](int tid, int nt) {
                const int i0 = (tid * eval_n) / nt;
                const int i1 = ((tid + 1) * eval_n) / nt;
                int i = i0;
                while (i < i1) {
                    const int id0 = sl_ids[i];
                    if (id0 < 0 || id0 >= V) {
                        lg_dst[i++] = -1e30f;
                        continue;
                    }
                    int run = 1;
                    while (i + run < i1 && sl_ids[i + run] == id0 + run && id0 + run < V) {
                        ++run;
                    }
                    float* out_run = lg_dst + i;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
                    if (cpu_has_avx512_vnni() && gemm_rows_avx512_vnni_supported(ltype)) {
                        gemm_rows_avx512_vnni<1>(raw_base + static_cast<size_t>(id0) * rb, rb, ltype, lK,
                                                 0, run, &xp, &out_run, 0, false, 1.0f);
                        i += run;
                        continue;
                    }
#endif
                    int k = 0;
                    for (; k + 4 <= run; k += 4) {
                        dot4x1_raw(raw_base + static_cast<size_t>(id0 + k) * rb, rb, ltype, lK, *xp, out_run + k);
                    }
                    for (; k < run; ++k) {
                        dot1xM_raw(raw_base + static_cast<size_t>(id0 + k) * rb, ltype, lK, &xp, 1, out_run + k);
                    }
                    i += run;
                }
            });
        } else {
            MatrixView sub_lm = lm_mat;
            sub_lm.N = eval_n;
            cpu_gemv(pool, sub_lm, *xp, lg_dst, false, 1.0f);
        }

        if (softcap > 0.0f && (out_p_top1 != nullptr || out_logits != nullptr)) {
            vec_softcap_inplace(lg_dst, eval_n, softcap);
        }

        int best_i = 0;
        float best_v = lg_dst[0];
        for (int i = 1; i < eval_n; ++i) {
            if (lg_dst[i] > best_v) {
                best_v = lg_dst[i];
                best_i = i;
            }
        }
        if (out_p_top1) {
            const float thresh = best_v - 14.0f;
            float sum_exp = 0.0f;
            for (int i = 0; i < eval_n; ++i) {
                if (lg_dst[i] > thresh) sum_exp += std::exp(lg_dst[i] - best_v);
            }
            *out_p_top1 = (sum_exp > 1e-12f) ? (1.0f / sum_exp) : 0.0f;
        }
        return use_explicit_list ? static_cast<int32_t>(sl_ids[best_i]) : static_cast<int32_t>(best_i);
    }

    // Batched Final RMSNorm + LM Head Projection across B independent slots (reads LM head ONCE!)
    void project_lm_head_batch(CpuPool& pool,
                               const float* h_pre_batch,
                               int B,
                               const TrunkDraftViews& target,
                               int32_t* out_preds,
                               float* out_p_top1,
                               float* out_normed_hiddens) {
        if (!out_preds || B <= 0) return;
        for (int b = 0; b < B; ++b) {
            out_preds[b] = -1;
            if (out_p_top1) out_p_top1[b] = 0.0f;
        }
        const int H = cfg_.n_embd;
        const int V = target.n_vocab;
        const bool has_own_lm     = w_draft_lm_head_.valid();
        const bool compact_own_lm = has_own_lm && (!d2t_.empty() || w_draft_lm_head_.N != V);
        const MatrixView& lm_mat  = has_own_lm ? w_draft_lm_head_ : target.lm_head;
        if (V <= 0 || !lm_mat.valid()) return;

        const float* head_norm = !mtp_norm_.empty() ? mtp_norm_.data() : target.shared_head_norm;
        auto& xn         = scratch_.xn;         xn.resize(static_cast<size_t>(B) * static_cast<size_t>(H));
        auto& lm_xq      = scratch_.lm_xq;      if (static_cast<int>(lm_xq.size()) < B) lm_xq.resize(static_cast<size_t>(B));
        auto& lm_xq_ptrs = scratch_.lm_xq_ptrs; lm_xq_ptrs.resize(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            float* xn_b = xn.data() + static_cast<size_t>(b) * static_cast<size_t>(H);
            rmsnorm_f32(h_pre_batch + static_cast<size_t>(b) * static_cast<size_t>(H),
                        head_norm, H, cfg_.rms_eps, xn_b);
            if (out_normed_hiddens) {
                std::memcpy(out_normed_hiddens + static_cast<size_t>(b) * static_cast<size_t>(H),
                            xn_b, static_cast<size_t>(H) * sizeof(float));
            }
            lm_xq[static_cast<size_t>(b)].prepare(xn_b, H);
            lm_xq_ptrs[static_cast<size_t>(b)] = &lm_xq[static_cast<size_t>(b)];
        }

        const float softcap = cfg_.has_softcap_override ? cfg_.final_logit_softcapping : target.final_logit_softcapping;

        const int* sl_ids = nullptr;
        int sl_n = 0;
        if (!compact_own_lm) {
            if (target.shortlist != nullptr && !target.shortlist->empty() && !target.shortlist->covers_full_vocab()) {
                sl_ids = target.shortlist->data();
                sl_n   = target.shortlist->size();
            } else if (target.shortlist_ids != nullptr && target.shortlist_n > 0 && target.shortlist_n < V) {
                sl_ids = target.shortlist_ids;
                sl_n   = target.shortlist_n;
            } else if (target.shortlist_ids == nullptr && target.shortlist_n > 0 && target.shortlist_n < V) {
                sl_ids = nullptr;
                sl_n   = target.shortlist_n;
            }
        }

        const bool use_explicit_list = (!compact_own_lm && sl_ids != nullptr && sl_n > 0 && lm_mat.raw != nullptr);
        const int eval_n = compact_own_lm
                         ? w_draft_lm_head_.N
                         : (use_explicit_list ? sl_n : ((sl_n > 0 && sl_n < V) ? sl_n : V));
        if (eval_n <= 0) return;

        scratch_.logits_buf.resize(static_cast<size_t>(B) * static_cast<size_t>(eval_n));
        scratch_.lg_ptrs.resize(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            scratch_.lg_ptrs[static_cast<size_t>(b)] =
                scratch_.logits_buf.data() + static_cast<size_t>(b) * static_cast<size_t>(eval_n);
        }

        if (compact_own_lm) {
            cpu_gemm_batch(pool, w_draft_lm_head_, lm_xq_ptrs.data(), B, scratch_.lg_ptrs.data(), false, 1.0f);
        } else if (use_explicit_list) {
            const MatrixView& lm = lm_mat;
            const size_t rb = (lm.row_stride > 0) ? lm.row_stride : quant_row_bytes(lm.ggml_type, lm.K);
            const uint8_t* raw_base = lm.raw;
            const uint32_t ltype = lm.ggml_type;
            const int lK = lm.K;
            float* const* lg_ptrs = scratch_.lg_ptrs.data();
            const ActQ8* const* xp_arr = lm_xq_ptrs.data();

            pool.run([&](int tid, int nt) {
                const int i0 = (tid * eval_n) / nt;
                const int i1 = ((tid + 1) * eval_n) / nt;
                float* out_run_stk[32];
                std::vector<float*> out_run_dyn;
                float** out_run = out_run_stk;
                if (B > 32) {
                    out_run_dyn.resize(static_cast<size_t>(B));
                    out_run = out_run_dyn.data();
                }

                int i = i0;
                while (i < i1) {
                    const int id0 = sl_ids[i];
                    if (id0 < 0 || id0 >= V) {
                        for (int b = 0; b < B; ++b) lg_ptrs[b][i] = -1e30f;
                        ++i;
                        continue;
                    }
                    int run = 1;
                    while (i + run < i1 && sl_ids[i + run] == id0 + run && id0 + run < V) {
                        ++run;
                    }
                    for (int b = 0; b < B; ++b) out_run[b] = lg_ptrs[b] + i;
                    MatrixView run_lm;
                    run_lm.raw        = raw_base + static_cast<size_t>(id0) * rb;
                    run_lm.ggml_type  = ltype;
                    run_lm.K          = lK;
                    run_lm.N          = run;
                    run_lm.row_stride = rb;
                    run_lm.repacked   = nullptr;
                    cpu_gemm_batch_row_range(run_lm, 0, run, xp_arr, B, out_run, false, 1.0f);
                    i += run;
                }
            });
        } else {
            MatrixView sub_lm = lm_mat;
            sub_lm.N = eval_n;
            cpu_gemm_batch(pool, sub_lm, lm_xq_ptrs.data(), B, scratch_.lg_ptrs.data(), false, 1.0f);
        }

        for (int b = 0; b < B; ++b) {
            float* lg_b = scratch_.lg_ptrs[static_cast<size_t>(b)];
            if (softcap > 0.0f && out_p_top1 != nullptr) {
                vec_softcap_inplace(lg_b, eval_n, softcap);
            }
            int best_i = 0;
            float best_v = lg_b[0];
            for (int i = 1; i < eval_n; ++i) {
                if (lg_b[i] > best_v) {
                    best_v = lg_b[i];
                    best_i = i;
                }
            }
            if (out_p_top1) {
                const float thresh = best_v - 14.0f;
                float sum_exp = 0.0f;
                for (int i = 0; i < eval_n; ++i) {
                    if (lg_b[i] > thresh) sum_exp += std::exp(lg_b[i] - best_v);
                }
                out_p_top1[b] = (sum_exp > 1e-12f) ? (1.0f / sum_exp) : 0.0f;
            }
            out_preds[b] = compact_own_lm
                         ? map_draft_to_target(static_cast<int32_t>(best_i), V)
                         : (use_explicit_list ? static_cast<int32_t>(sl_ids[best_i]) : static_cast<int32_t>(best_i));
        }
    }
};

} // namespace orochi::cpu_moe
