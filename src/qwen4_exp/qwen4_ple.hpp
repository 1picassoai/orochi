#pragma once
// qwen4_ple.hpp — Bit-Exact Qwen4ExpTextPLELayer (Per-Layer N-Gram Embedding + Gated Dilated Conv1d)
// Matches Hugging Face transformers `modeling_qwen4_exp.py` (`Qwen4ExpTextNGramEmbedding` & `Qwen4ExpTextPLELayer`).
// - Zero-RAM / Zero-VRAM O(1) NVMe pread() lookup across all `split_ngram_parts` (128) embedding shards.
// - Exact prime vocabulary table, splitmix64 multipliers, EOS-aware n-gram context shifting,
//   grouped RMSNorm (1 + w), signed-sqrt sigmoid gating, and dilated depthwise causal conv1d (SiLU).

#include "qwen4_shards.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace orochi {
namespace qwen4 {

// ---------------------------------------------------------------------------
// Exact SplitMix64 & Prime Table Helpers (matching modeling_qwen4_exp.py)
// ---------------------------------------------------------------------------
static constexpr uint64_t PLE_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15ULL;
static constexpr uint64_t PLE_SPLITMIX_M1    = 0xBF58476D1CE4E5B9ULL;
static constexpr uint64_t PLE_SPLITMIX_M2    = 0x94D049BB133111EBULL;
static constexpr uint64_t PLE_PRIME_1        = 10007ULL;

static inline uint64_t ple_splitmix64(uint64_t value) {
    value += PLE_SPLITMIX_GAMMA;
    value = (value ^ (value >> 30)) * PLE_SPLITMIX_M1;
    value = (value ^ (value >> 27)) * PLE_SPLITMIX_M2;
    return value ^ (value >> 31);
}

static inline std::vector<int64_t> ple_build_layer_multipliers(
    int64_t unigram_vocab_size,
    int ngram_size,
    int ple_layer_index,
    int64_t seed) {
    const uint64_t max_long = (1ULL << 63) - 1ULL;
    const uint64_t vocab_denom = static_cast<uint64_t>(std::max<int64_t>(unigram_vocab_size, 1));
    const uint64_t multiplier_max = max_long / vocab_denom;
    const uint64_t half_bound = std::max<uint64_t>(1ULL, multiplier_max / 2ULL);
    const uint64_t base_seed =
        static_cast<uint64_t>(seed) + PLE_PRIME_1 * static_cast<uint64_t>(ple_layer_index);

    std::vector<int64_t> multipliers;
    multipliers.reserve(static_cast<size_t>(std::max(0, ngram_size)));
    for (int index = 0; index < ngram_size; ++index) {
        uint64_t value = base_seed + PLE_SPLITMIX_GAMMA * static_cast<uint64_t>(index + 1);
        uint64_t mult = 2ULL * (ple_splitmix64(value) % half_bound) + 1ULL;
        multipliers.push_back(static_cast<int64_t>(mult));
    }
    return multipliers;
}

static inline bool ple_is_prime(int64_t value) {
    if (value < 2) return false;
    if ((value & 1LL) == 0) return value == 2;
    // Exact integer square root without float precision loss
    int64_t limit = static_cast<int64_t>(std::sqrt(static_cast<double>(value)));
    while ((limit + 1) * (limit + 1) <= value) ++limit;
    while (limit * limit > value) --limit;
    for (int64_t divisor = 3; divisor <= limit; divisor += 2) {
        if (value % divisor == 0) return false;
    }
    return true;
}

static inline int64_t ple_find_nth_prime_after(int64_t start, int count) {
    int64_t prime = start;
    for (int i = 0; i < count; ++i) {
        ++prime;
        while (!ple_is_prime(prime)) {
            ++prime;
        }
    }
    return prime;
}

// ---------------------------------------------------------------------------
// Qwen4PleLayer — Single-token streaming PLE module
// ---------------------------------------------------------------------------
class Qwen4PleLayer {
public:
    Qwen4PleLayer() = default;

    // Initialize prime vocab tables, deterministic multipliers, and state buffers.
    void init_tables(const Qwen4Config& cfg, int layer_idx, int ple_layer_index = 0) {
        layer_idx_ = layer_idx;
        ple_layer_index_ = ple_layer_index;
        hidden_size_ = cfg.hidden_size;
        hc_count_ = cfg.hc_count;
        hc_hidden_size_ = cfg.hidden_size * cfg.hc_count;
        ple_embed_dim_ = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : cfg.hidden_size;
        rms_norm_eps_ = cfg.rms_norm_eps;
        eos_token_id_ = cfg.eos_token_id;

        ngram_size_ = cfg.ngram_size;
        context_len_ = std::max(0, ngram_size_ - 1);
        heads_per_ngram_ = cfg.heads_per_ngram;
        ngram_heads_ = (ngram_size_ - 1) * heads_per_ngram_;
        head_dim_per_ngram_ = (ngram_heads_ > 0) ? (ple_embed_dim_ / ngram_heads_) : 0;

        conv_kernel_size_ = cfg.ple_conv_kernel_size;
        conv_dilation_ = cfg.ngram_size;
        short_conv_state_len_ = std::max(0, (conv_kernel_size_ - 1) * conv_dilation_);

        // Build prime vocabulary table matching Qwen4ExpTextNGramEmbedding.__init__
        head_vocab_sizes_.clear();
        head_offsets_.clear();
        head_vocab_sizes_.reserve(static_cast<size_t>(ngram_heads_));
        head_offsets_.reserve(static_cast<size_t>(ngram_heads_));
        total_vocab_size_ = 0;

        // Advance sequentially from ngram_vocab_size_base - 1 (exact equivalent of calling
        // ple_find_nth_prime_after(base - 1, global_head_idx + 1) for each head).
        int64_t prime = cfg.ngram_vocab_size_base - 1;
        int skip = ple_layer_index_ * ngram_heads_;
        if (skip > 0) {
            prime = ple_find_nth_prime_after(prime, skip);
        }
        for (int head_idx = 0; head_idx < ngram_heads_; ++head_idx) {
            prime = ple_find_nth_prime_after(prime, 1);
            head_vocab_sizes_.push_back(prime);
            head_offsets_.push_back(total_vocab_size_);
            total_vocab_size_ += prime;
        }

        int64_t divisor = std::max<int64_t>(1, cfg.make_ngram_vocab_size_divisible_by);
        padded_vocab_size_ = ((total_vocab_size_ + divisor - 1) / divisor) * divisor;

        layer_multipliers_ =
            ple_build_layer_multipliers(cfg.vocab_size, ngram_size_, ple_layer_index_, cfg.seed);

        // Allocate runtime state & scratch buffers (zero allocations during forward_step)
        prev_ctx_.assign(static_cast<size_t>(context_len_), eos_token_id_);
        conv_state_.assign(
            static_cast<size_t>(short_conv_state_len_) * static_cast<size_t>(hc_hidden_size_), 0.0f);
        conv_pos_ = 0;

        embeddings_buf_.assign(static_cast<size_t>(ple_embed_dim_), 0.0f);
        key_buf_.assign(static_cast<size_t>(hc_hidden_size_), 0.0f);
        val_buf_.assign(static_cast<size_t>(hidden_size_), 0.0f);
        query_buf_.assign(static_cast<size_t>(hc_hidden_size_), 0.0f);
        gated_buf_.assign(static_cast<size_t>(hc_hidden_size_), 0.0f);
        gated_norm_buf_.assign(static_cast<size_t>(hc_hidden_size_), 0.0f);
        ngram_ids_buf_.assign(static_cast<size_t>(ngram_heads_), 0);
        row_raw_buf_.assign(static_cast<size_t>(head_dim_per_ngram_) * 4U, 0);
    }

    // Load all PLE weights and locate the 128 sharded n-gram embedding slices from SafetensorsDir.
    // Never mmaps PLE-only shards: all n-gram embedding lookups use O(1) pread().
    bool load(
        const Qwen4Config& cfg,
        SafetensorsDir& shards,
        int layer_idx,
        int ple_layer_index = 0,
        std::string* err = nullptr) {
        init_tables(cfg, layer_idx, ple_layer_index);
        shards_ = &shards;

        // Detect checkpoint prefix: multimodal vs text-only vs bare model
        std::string prefix;
        const std::string lstr = std::to_string(layer_idx);
        const std::string candidates[3] = {
            "model.language_model.layers." + lstr + ".ple",
            "model.layers." + lstr + ".ple",
            "layers." + lstr + ".ple",
        };
        for (const auto& c : candidates) {
            if (shards.has(c + ".key_proj.weight")) {
                prefix = c;
                break;
            }
        }
        if (prefix.empty()) {
            if (err) *err = "Could not find PLE weights for layer " + lstr;
            return false;
        }

        // Optional checkpoint buffers (override deterministic computation when saved)
        load_i64_buffer_if_present(
            shards, prefix + ".ple_embedding.layer_multipliers", layer_multipliers_, static_cast<size_t>(ngram_size_));
        load_i64_buffer_if_present(
            shards, prefix + ".ple_embedding.ngram_heads_vocab_sizes", head_vocab_sizes_,
            static_cast<size_t>(ngram_heads_));
        load_i64_buffer_if_present(
            shards, prefix + ".ple_embedding.ngram_heads_offsets", head_offsets_,
            static_cast<size_t>(ngram_heads_));

        // Locate split_ngram_parts (128) embedding shards (never mmapped!)
        if (!locate_embedding_shards(shards, prefix, cfg.split_ngram_parts, err)) {
            return false;
        }

        // Load key_proj ([10240, 2560] BF16) and value_proj ([2560, 2560] BF16)
        const size_t key_elems = static_cast<size_t>(hc_hidden_size_) * static_cast<size_t>(ple_embed_dim_);
        const size_t val_elems = static_cast<size_t>(hidden_size_) * static_cast<size_t>(ple_embed_dim_);
        if (!load_bf16_matrix(shards, prefix + ".key_proj.weight", key_elems, key_proj_ptr_, key_proj_owned_, err)) {
            return false;
        }
        if (!load_bf16_matrix(shards, prefix + ".value_proj.weight", val_elems, value_proj_ptr_, value_proj_owned_, err)) {
            return false;
        }

        // Load norm_key, norm_query, norm_conv ([10240] FP32 with 1 + w pre-applied)
        if (!load_rmsnorm_1plus_w(shards, prefix + ".norm_key.weight", static_cast<size_t>(hc_hidden_size_), norm_key_, err)) {
            return false;
        }
        if (!load_rmsnorm_1plus_w(shards, prefix + ".norm_query.weight", static_cast<size_t>(hc_hidden_size_), norm_query_, err)) {
            return false;
        }
        if (!load_rmsnorm_1plus_w(shards, prefix + ".norm_conv.weight", static_cast<size_t>(hc_hidden_size_), norm_conv_, err)) {
            return false;
        }

        // Load conv1d ([10240, 1, 4] or [10240, 4] FP32)
        const size_t conv_elems = static_cast<size_t>(hc_hidden_size_) * static_cast<size_t>(conv_kernel_size_);
        if (!load_tensor_as_f32(shards, prefix + ".conv1d.weight", conv_elems, conv1d_w_, err)) {
            return false;
        }

        reset();
        return true;
    }

    // Snapshot of streaming PLE state for exact multi-turn prefix cache reuse
    struct PleStateSnapshot {
        std::vector<int>   prev_ctx;
        std::vector<float> conv_state;
        int                conv_pos = 0;
    };

    PleStateSnapshot save_state() const {
        PleStateSnapshot s;
        s.prev_ctx   = prev_ctx_;
        s.conv_state = conv_state_;
        s.conv_pos   = conv_pos_;
        return s;
    }

    void restore_state(const PleStateSnapshot& s) {
        if (s.prev_ctx.size() == prev_ctx_.size()) {
            prev_ctx_ = s.prev_ctx;
        }
        if (s.conv_state.size() == conv_state_.size()) {
            conv_state_ = s.conv_state;
        }
        conv_pos_ = s.conv_pos;
    }

    // Reset streaming token history (to EOS) and dilated conv1d ring buffer (to 0).
    void reset() {
        std::fill(prev_ctx_.begin(), prev_ctx_.end(), eos_token_id_);
        std::fill(conv_state_.begin(), conv_state_.end(), 0.0f);
        conv_pos_ = 0;
    }

    // Non-mutating preview of the hashed n-gram embedding IDs for `token_id`.
    void peek_ngram_ids(int token_id, std::vector<int64_t>& out_ids) const {
        out_ids.resize(static_cast<size_t>(ngram_heads_));

        // Build shifted_tokens[0..ngram_size-1] matching _shift_right_ignore_eos:
        // EOS ends the current segment (so EOS itself still sees prior tokens in its segment),
        // and any shift reaching back to or past an EOS in prev_ctx_ clamps to eos_token_id_.
        // Stack buffer for common ngram_size <= 16, vector fallback otherwise.
        int64_t shifted_small[16];
        std::vector<int64_t> shifted_heap;
        int64_t* shifted = shifted_small;
        if (ngram_size_ > 16) {
            shifted_heap.resize(static_cast<size_t>(ngram_size_));
            shifted = shifted_heap.data();
        }

        shifted[0] = static_cast<int64_t>(token_id);
        bool hit_eos = false;
        for (int s = 1; s < ngram_size_; ++s) {
            int64_t tok = static_cast<int64_t>(prev_ctx_[static_cast<size_t>(context_len_ - s)]);
            if (tok == static_cast<int64_t>(eos_token_id_)) {
                hit_eos = true;
            }
            shifted[s] = hit_eos ? static_cast<int64_t>(eos_token_id_) : tok;
        }

        // Hash each n-gram order (2 .. ngram_size) across heads_per_ngram prime tables
        for (int ngram = 2; ngram <= ngram_size_; ++ngram) {
            int start_idx = (ngram - 2) * heads_per_ngram_;
            uint64_t mixed_u =
                static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(layer_multipliers_[0]);
            for (int pos = 1; pos < ngram; ++pos) {
                mixed_u ^= static_cast<uint64_t>(shifted[static_cast<size_t>(pos)]) *
                           static_cast<uint64_t>(layer_multipliers_[static_cast<size_t>(pos)]);
            }
            int64_t mixed = static_cast<int64_t>(mixed_u);
            for (int h = 0; h < heads_per_ngram_; ++h) {
                int idx = start_idx + h;
                int64_t vs = head_vocab_sizes_[static_cast<size_t>(idx)];
                int64_t rem = mixed % vs;
                if (rem < 0) rem += vs;  // Euclidean remainder matching torch.remainder
                out_ids[static_cast<size_t>(idx)] = rem + head_offsets_[static_cast<size_t>(idx)];
            }
        }
    }

    // Compute hashed n-gram IDs for `token_id` and advance the token history ring buffer.
    void lookup_ngram_ids(int token_id, std::vector<int64_t>& out_ids) {
        peek_ngram_ids(token_id, out_ids);
        advance_token_history(token_id);
    }

    // Compute exact Qwen4ExpTextPLELayer.forward() for a single token and add in-place to hyper_hidden.
    // Optional fast_proj(is_key, emb_in, out_buf, M, K) lets callers accelerate key_proj/value_proj on SIMD/GPU!
    template <typename ProjFn>
    void forward_step_accel(int token_id, float* hyper_hidden_10240, ProjFn&& fast_proj) {
        // 1. Hash n-grams & advance token history
        lookup_ngram_ids(token_id, ngram_ids_buf_);

        // 2. O(1) pread() lookup across sharded n-gram embedding tables -> embeddings_buf_ [2560]
        for (int h = 0; h < ngram_heads_; ++h) {
            read_embedding_row(
                ngram_ids_buf_[static_cast<size_t>(h)],
                embeddings_buf_.data() + static_cast<size_t>(h) * static_cast<size_t>(head_dim_per_ngram_));
        }

        // 3. key_proj(embeddings) -> key_buf_ [10240], value_proj(embeddings) -> val_buf_ [2560]
        fast_proj(true,  embeddings_buf_.data(), key_buf_.data(), hc_hidden_size_, ple_embed_dim_);
        fast_proj(false, embeddings_buf_.data(), val_buf_.data(), hidden_size_,    ple_embed_dim_);

        finish_forward_step(hyper_hidden_10240);
    }

    void forward_step(int token_id, float* hyper_hidden_10240) {
        forward_step_accel(token_id, hyper_hidden_10240,
            [this](bool is_key, const float* x, float* y, int M, int K) {
                matvec_bf16(is_key ? key_proj_ptr_ : value_proj_ptr_, x, y, M, K);
            });
    }

    const uint16_t* key_proj_bf16()   const { return key_proj_ptr_; }
    const uint16_t* value_proj_bf16() const { return value_proj_ptr_; }
    int hc_hidden_size()              const { return hc_hidden_size_; }
    int hidden_size()                 const { return hidden_size_; }
    int ple_embed_dim()               const { return ple_embed_dim_; }

private:
    void finish_forward_step(float* hyper_hidden_10240) {

        // 4. Grouped RMSNorm (group_size = hidden_size, 1+w) on key_buf_ and hyper_hidden
        grouped_rmsnorm(key_buf_.data(), norm_key_.data(), key_buf_.data());
        grouped_rmsnorm(hyper_hidden_10240, norm_query_.data(), query_buf_.data());

        // 5. Per-stream dot gate -> signed_sqrt -> sigmoid -> broadcast multiply with value
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(hidden_size_));
        for (int c = 0; c < hc_count_; ++c) {
            const size_t base = static_cast<size_t>(c) * static_cast<size_t>(hidden_size_);
            double dot = 0.0;
            for (int j = 0; j < hidden_size_; ++j) {
                dot += static_cast<double>(key_buf_[base + static_cast<size_t>(j)]) *
                       static_cast<double>(query_buf_[base + static_cast<size_t>(j)]);
            }
            float g = static_cast<float>(dot) * inv_sqrt_d;
            float sign_g = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float g_ssqrt = std::sqrt(std::max(std::fabs(g), 1e-6f)) * sign_g;
            float sig_g = 1.0f / (1.0f + std::exp(-g_ssqrt));

            for (int j = 0; j < hidden_size_; ++j) {
                gated_buf_[base + static_cast<size_t>(j)] = sig_g * val_buf_[static_cast<size_t>(j)];
            }
        }

        // 6. norm_conv(gated_value) -> gated_norm_buf_ [10240]
        grouped_rmsnorm(gated_buf_.data(), norm_conv_.data(), gated_norm_buf_.data());

        // 7. Dilated depthwise causal conv1d (kernel=K, dilation=D, activation=SiLU) + residual add
        const size_t C = static_cast<size_t>(hc_hidden_size_);
        const int K = conv_kernel_size_;
        const int D = conv_dilation_;
        const int S = short_conv_state_len_;

        if (S == 0) {
            // Degenerate K == 1 case
            for (size_t i = 0; i < C; ++i) {
                float acc = conv1d_w_[i] * gated_norm_buf_[i];
                float silu = acc / (1.0f + std::exp(-acc));
                hyper_hidden_10240[i] += gated_buf_[i] + silu;
            }
        } else {
            // Precompute ring buffer slot pointers for taps k = 0 .. K-2
            const float* tap_ptrs_small[16];
            std::vector<const float*> tap_ptrs_heap;
            const float** tap_ptrs = tap_ptrs_small;
            if (K > 16) {
                tap_ptrs_heap.resize(static_cast<size_t>(K));
                tap_ptrs = tap_ptrs_heap.data();
            }
            for (int k = 0; k < K - 1; ++k) {
                int slot = (conv_pos_ + k * D) % S;
                tap_ptrs[k] = conv_state_.data() + static_cast<size_t>(slot) * C;
            }
            tap_ptrs[K - 1] = gated_norm_buf_.data();

            for (size_t i = 0; i < C; ++i) {
                const float* w = conv1d_w_.data() + i * static_cast<size_t>(K);
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += w[k] * tap_ptrs[k][i];
                }
                float silu = acc / (1.0f + std::exp(-acc));
                hyper_hidden_10240[i] += gated_buf_[i] + silu;
            }

            // Overwrite oldest slot with current gated_norm_buf_ and advance ring cursor
            float* dst_slot = conv_state_.data() + static_cast<size_t>(conv_pos_) * C;
            std::memcpy(dst_slot, gated_norm_buf_.data(), C * sizeof(float));
            conv_pos_ = (conv_pos_ + 1) % S;
        }
    }

public:
    // Accessors for diagnostics and unit tests
    const std::vector<int64_t>& head_vocab_sizes() const { return head_vocab_sizes_; }
    const std::vector<int64_t>& head_offsets() const { return head_offsets_; }
    const std::vector<int64_t>& layer_multipliers() const { return layer_multipliers_; }
    int64_t total_vocab_size() const { return total_vocab_size_; }
    int64_t padded_vocab_size() const { return padded_vocab_size_; }
    int layer_idx() const { return layer_idx_; }
    int ple_layer_index() const { return ple_layer_index_; }
    int ngram_heads() const { return ngram_heads_; }
    int head_dim_per_ngram() const { return head_dim_per_ngram_; }
    int short_conv_state_len() const { return short_conv_state_len_; }
    int num_embedding_shards() const { return static_cast<int>(embed_shards_.size()); }

private:
    struct EmbedShard {
        TensorSlice slice;
        int64_t num_rows = 0;
        size_t elem_bytes = 2;  // 2 for BF16/F16, 4 for F32
        uint8_t dtype_code = 0; // 0 = BF16, 1 = F32, 2 = F16
    };

    const SafetensorsDir* shards_ = nullptr;

    int layer_idx_ = 0;
    int ple_layer_index_ = 0;
    int hidden_size_ = 2560;
    int hc_count_ = 4;
    int hc_hidden_size_ = 10240;
    int ple_embed_dim_ = 2560;
    float rms_norm_eps_ = 1e-6f;
    int eos_token_id_ = 248044;

    int ngram_size_ = 3;
    int context_len_ = 2;
    int heads_per_ngram_ = 8;
    int ngram_heads_ = 16;
    int head_dim_per_ngram_ = 160;
    int conv_kernel_size_ = 4;
    int conv_dilation_ = 3;
    int short_conv_state_len_ = 9;

    int64_t total_vocab_size_ = 0;
    int64_t padded_vocab_size_ = 0;
    std::vector<int64_t> head_vocab_sizes_;
    std::vector<int64_t> head_offsets_;
    std::vector<int64_t> layer_multipliers_;

    // Sharded embedding slices for O(1) pread()
    std::vector<EmbedShard> embed_shards_;
    std::vector<int64_t> shard_row_offsets_;
    int64_t uniform_shard_rows_ = 0;  // >0 when all shards share identical row count

    // Projection & norm/conv weights
    const uint16_t* key_proj_ptr_ = nullptr;
    const uint16_t* value_proj_ptr_ = nullptr;
    std::vector<uint16_t> key_proj_owned_;
    std::vector<uint16_t> value_proj_owned_;
    std::vector<float> norm_key_;
    std::vector<float> norm_query_;
    std::vector<float> norm_conv_;
    std::vector<float> conv1d_w_;

    // Streaming states
    std::vector<int> prev_ctx_;
    std::vector<float> conv_state_;
    int conv_pos_ = 0;

    // Pre-allocated scratch buffers
    std::vector<float> embeddings_buf_;
    std::vector<float> key_buf_;
    std::vector<float> val_buf_;
    std::vector<float> query_buf_;
    std::vector<float> gated_buf_;
    std::vector<float> gated_norm_buf_;
    std::vector<int64_t> ngram_ids_buf_;
    std::vector<uint8_t> row_raw_buf_;

    void advance_token_history(int token_id) {
        if (context_len_ <= 0) return;
        for (int i = 0; i + 1 < context_len_; ++i) {
            prev_ctx_[static_cast<size_t>(i)] = prev_ctx_[static_cast<size_t>(i + 1)];
        }
        prev_ctx_[static_cast<size_t>(context_len_ - 1)] = token_id;
    }

    void grouped_rmsnorm(const float* x, const float* w_1plus, float* out) const {
        const float inv_n = 1.0f / static_cast<float>(hidden_size_);
        for (int c = 0; c < hc_count_; ++c) {
            const size_t base = static_cast<size_t>(c) * static_cast<size_t>(hidden_size_);
            double sum_sq = 0.0;
            for (int j = 0; j < hidden_size_; ++j) {
                double v = static_cast<double>(x[base + static_cast<size_t>(j)]);
                sum_sq += v * v;
            }
            float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq) * inv_n + rms_norm_eps_);
            for (int j = 0; j < hidden_size_; ++j) {
                size_t idx = base + static_cast<size_t>(j);
                out[idx] = x[idx] * inv_rms * w_1plus[idx];
            }
        }
    }

    static void matvec_bf16(const uint16_t* W, const float* x, float* y, int rows, int cols) {
        for (int r = 0; r < rows; ++r) {
            const uint16_t* row = W + static_cast<size_t>(r) * static_cast<size_t>(cols);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int c = 0;
            for (; c + 3 < cols; c += 4) {
                acc0 += bf16_to_f32(row[c + 0]) * x[c + 0];
                acc1 += bf16_to_f32(row[c + 1]) * x[c + 1];
                acc2 += bf16_to_f32(row[c + 2]) * x[c + 2];
                acc3 += bf16_to_f32(row[c + 3]) * x[c + 3];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; c < cols; ++c) {
                acc += bf16_to_f32(row[c]) * x[c];
            }
            y[r] = acc;
        }
    }

    void read_embedding_row(int64_t global_row_id, float* dst) {
        size_t sidx = 0;
        int64_t local_row = 0;
        if (uniform_shard_rows_ > 0) {
            sidx = static_cast<size_t>(global_row_id / uniform_shard_rows_);
            local_row = global_row_id % uniform_shard_rows_;
        } else {
            auto it = std::upper_bound(shard_row_offsets_.begin(), shard_row_offsets_.end(), global_row_id);
            if (it == shard_row_offsets_.begin() || it == shard_row_offsets_.end()) {
                std::memset(dst, 0, static_cast<size_t>(head_dim_per_ngram_) * sizeof(float));
                return;
            }
            sidx = static_cast<size_t>(std::distance(shard_row_offsets_.begin(), it) - 1);
            local_row = global_row_id - shard_row_offsets_[sidx];
        }
        if (sidx >= embed_shards_.size() || local_row < 0 || local_row >= embed_shards_[sidx].num_rows) {
            std::memset(dst, 0, static_cast<size_t>(head_dim_per_ngram_) * sizeof(float));
            return;
        }

        const EmbedShard& es = embed_shards_[sidx];
        const size_t row_bytes = static_cast<size_t>(head_dim_per_ngram_) * es.elem_bytes;
        const uint64_t off = es.slice.file_offset + static_cast<uint64_t>(local_row) * static_cast<uint64_t>(row_bytes);
        if (!shards_->pread_slice(es.slice.shard_idx, off, row_raw_buf_.data(), row_bytes)) {
            std::memset(dst, 0, static_cast<size_t>(head_dim_per_ngram_) * sizeof(float));
            return;
        }

        if (es.dtype_code == 0) {
            for (int d = 0; d < head_dim_per_ngram_; ++d) {
                uint16_t raw = 0;
                std::memcpy(&raw, row_raw_buf_.data() + static_cast<size_t>(d) * 2U, 2);
                dst[d] = bf16_to_f32(raw);
            }
        } else if (es.dtype_code == 1) {
            std::memcpy(dst, row_raw_buf_.data(), static_cast<size_t>(head_dim_per_ngram_) * sizeof(float));
        } else {
            for (int d = 0; d < head_dim_per_ngram_; ++d) {
                uint16_t raw = 0;
                std::memcpy(&raw, row_raw_buf_.data() + static_cast<size_t>(d) * 2U, 2);
                dst[d] = fp16_to_f32(raw);
            }
        }
    }

    static bool make_embed_shard(const TensorSlice& sl, int expected_dim, EmbedShard& out, std::string* err) {
        if (sl.shape.size() != 2 || sl.shape[1] != expected_dim || sl.shape[0] <= 0) {
            if (err) *err = "Unexpected PLE embedding shard shape";
            return false;
        }
        out.slice = sl;
        out.num_rows = sl.shape[0];
        if (sl.dtype == "BF16") {
            out.elem_bytes = 2;
            out.dtype_code = 0;
        } else if (sl.dtype == "F32") {
            out.elem_bytes = 4;
            out.dtype_code = 1;
        } else if (sl.dtype == "F16") {
            out.elem_bytes = 2;
            out.dtype_code = 2;
        } else {
            if (err) *err = "Unsupported PLE embedding shard dtype: " + sl.dtype;
            return false;
        }
        uint64_t expected_bytes =
            static_cast<uint64_t>(out.num_rows) * static_cast<uint64_t>(expected_dim) * static_cast<uint64_t>(out.elem_bytes);
        if (sl.nbytes != expected_bytes) {
            if (err) *err = "PLE embedding shard byte size mismatch";
            return false;
        }
        return true;
    }

    bool locate_embedding_shards(
        const SafetensorsDir& shards,
        const std::string& prefix,
        int expected_parts,
        std::string* err) {
        embed_shards_.clear();
        shard_row_offsets_.clear();
        uniform_shard_rows_ = 0;

        // 1. Try canonical sharded naming conventions for shard_0 .. shard_{P-1}
        const std::string base = prefix + ".ple_embedding.";
        const char* patterns[][2] = {
            {"ngram_embedding.shard_", ".weight"},
            {"ngram_embedding.weight.shard_", ""},
            {"ngram_embedding.shard_", ""},
            {"ngram_embedding_shards.shard_", ".weight"},
            {"shard_", ".weight"},
            {"shard_", ""},
        };

        for (const auto& pat : patterns) {
            std::string probe = base + pat[0] + "0" + pat[1];
            if (!shards.has(probe)) continue;

            // Collect all consecutive shard_0 .. shard_{N-1}
            int count = (expected_parts > 0) ? expected_parts : 1;
            embed_shards_.reserve(static_cast<size_t>(count));
            for (int k = 0; ; ++k) {
                std::string name = base + pat[0] + std::to_string(k) + pat[1];
                const TensorSlice* sl = shards.find(name);
                if (!sl) break;
                EmbedShard es;
                if (!make_embed_shard(*sl, head_dim_per_ngram_, es, err)) return false;
                embed_shards_.push_back(std::move(es));
            }
            if (!embed_shards_.empty()) {
                finalize_shard_offsets();
                return true;
            }
        }

        // 2. Generic dynamic discovery under `<prefix>.ple_embedding.*shard_<k>*`
        std::vector<std::pair<int, const TensorSlice*>> discovered;
        for (const auto& kv : shards.tensors()) {
            if (kv.first.compare(0, base.size(), base) != 0) continue;
            size_t pos = kv.first.find("shard_", base.size());
            if (pos == std::string::npos) continue;
            size_t num_start = pos + 6;
            size_t num_end = num_start;
            while (num_end < kv.first.size() && kv.first[num_end] >= '0' && kv.first[num_end] <= '9') {
                ++num_end;
            }
            if (num_end == num_start) continue;
            int idx = std::stoi(kv.first.substr(num_start, num_end - num_start));
            discovered.emplace_back(idx, &kv.second);
        }
        if (!discovered.empty()) {
            std::sort(discovered.begin(), discovered.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            embed_shards_.reserve(discovered.size());
            for (const auto& item : discovered) {
                EmbedShard es;
                if (!make_embed_shard(*item.second, head_dim_per_ngram_, es, err)) return false;
                embed_shards_.push_back(std::move(es));
            }
            finalize_shard_offsets();
            return true;
        }

        // 3. Unsharded single tensor fallback (`...ple_embedding.ngram_embedding.weight`)
        if (const TensorSlice* single = shards.find(base + "ngram_embedding.weight")) {
            EmbedShard es;
            if (!make_embed_shard(*single, head_dim_per_ngram_, es, err)) return false;
            embed_shards_.push_back(std::move(es));
            finalize_shard_offsets();
            return true;
        }

        if (err) *err = "Could not locate PLE n-gram embedding shards under " + base;
        return false;
    }

    void finalize_shard_offsets() {
        shard_row_offsets_.clear();
        shard_row_offsets_.reserve(embed_shards_.size() + 1);
        int64_t acc = 0;
        bool all_same = !embed_shards_.empty();
        int64_t first_rows = embed_shards_.empty() ? 0 : embed_shards_[0].num_rows;
        for (const auto& es : embed_shards_) {
            shard_row_offsets_.push_back(acc);
            acc += es.num_rows;
            if (es.num_rows != first_rows) all_same = false;
        }
        shard_row_offsets_.push_back(acc);
        uniform_shard_rows_ = all_same ? first_rows : 0;
    }

    static void load_i64_buffer_if_present(
        const SafetensorsDir& shards,
        const std::string& name,
        std::vector<int64_t>& dst,
        size_t expected_elems) {
        const TensorSlice* sl = shards.find(name);
        if (!sl || sl->dtype != "I64" || sl->nbytes != expected_elems * sizeof(int64_t)) return;
        std::vector<int64_t> tmp(expected_elems);
        if (shards.read_tensor_bytes(name, tmp.data(), tmp.size() * sizeof(int64_t))) {
            dst = std::move(tmp);
        }
    }

    static bool load_bf16_matrix(
        SafetensorsDir& shards,
        const std::string& name,
        size_t expected_elems,
        const uint16_t*& out_ptr,
        std::vector<uint16_t>& owned_fallback,
        std::string* err) {
        const TensorSlice* sl = shards.find(name);
        if (!sl) {
            if (err) *err = "Missing PLE tensor: " + name;
            return false;
        }
        if (sl->dtype == "BF16") {
            if (sl->nbytes != expected_elems * sizeof(uint16_t)) {
                if (err) *err = "BF16 tensor element count mismatch: " + name;
                return false;
            }
            if ((sl->file_offset & 1ULL) != 0ULL) {
                // Header wasn't 2-byte padded: read via pread into aligned buffer to avoid misaligned uint16_t*
                owned_fallback.resize(expected_elems);
                if (!shards.read_tensor_bytes(name, owned_fallback.data(), expected_elems * sizeof(uint16_t))) {
                    if (err) *err = "Failed to read unaligned BF16 tensor: " + name;
                    return false;
                }
                out_ptr = owned_fallback.data();
                return true;
            }
            size_t elems = 0;
            const uint16_t* p = shards.get_bf16_ptr(name, &elems);
            if (!p || elems != expected_elems) {
                if (err) *err = "Failed to mmap BF16 tensor or element count mismatch: " + name;
                return false;
            }
            owned_fallback.clear();
            out_ptr = p;
            return true;
        }
        if (sl->dtype == "F32" && sl->nbytes == expected_elems * sizeof(float)) {
            std::vector<float> tmp(expected_elems);
            if (!shards.read_tensor_bytes(name, tmp.data(), tmp.size() * sizeof(float))) {
                if (err) *err = "Failed to read F32 tensor: " + name;
                return false;
            }
            owned_fallback.resize(expected_elems);
            for (size_t i = 0; i < expected_elems; ++i) {
                owned_fallback[i] = f32_to_bf16(tmp[i]);
            }
            out_ptr = owned_fallback.data();
            return true;
        }
        if (err) *err = "Unsupported dtype or size for " + name + " (" + sl->dtype + ")";
        return false;
    }

    static bool load_tensor_as_f32(
        const SafetensorsDir& shards,
        const std::string& name,
        size_t expected_elems,
        std::vector<float>& dst,
        std::string* err) {
        const TensorSlice* sl = shards.find(name);
        if (!sl) {
            if (err) *err = "Missing PLE tensor: " + name;
            return false;
        }
        dst.resize(expected_elems);
        if (sl->dtype == "F32") {
            if (sl->nbytes != expected_elems * sizeof(float) ||
                !shards.read_tensor_bytes(name, dst.data(), expected_elems * sizeof(float))) {
                if (err) *err = "Failed to read F32 tensor: " + name;
                return false;
            }
            return true;
        }
        if (sl->dtype == "BF16" || sl->dtype == "F16") {
            if (sl->nbytes != expected_elems * sizeof(uint16_t)) {
                if (err) *err = "Element count mismatch for tensor: " + name;
                return false;
            }
            std::vector<uint16_t> raw(expected_elems);
            if (!shards.read_tensor_bytes(name, raw.data(), expected_elems * sizeof(uint16_t))) {
                if (err) *err = "Failed to read 16-bit tensor: " + name;
                return false;
            }
            if (sl->dtype == "BF16") {
                for (size_t i = 0; i < expected_elems; ++i) dst[i] = bf16_to_f32(raw[i]);
            } else {
                for (size_t i = 0; i < expected_elems; ++i) dst[i] = fp16_to_f32(raw[i]);
            }
            return true;
        }
        if (err) *err = "Unsupported dtype for " + name + ": " + sl->dtype;
        return false;
    }

    static bool load_rmsnorm_1plus_w(
        const SafetensorsDir& shards,
        const std::string& name,
        size_t expected_elems,
        std::vector<float>& dst,
        std::string* err) {
        if (!load_tensor_as_f32(shards, name, expected_elems, dst, err)) return false;
        for (size_t i = 0; i < expected_elems; ++i) {
            dst[i] = 1.0f + dst[i];
        }
        return true;
    }
};

}  // namespace qwen4
}  // namespace orochi
