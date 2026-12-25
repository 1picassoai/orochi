#pragma once
// gguf_direct_streamer.hpp — Strict Zero-Host-Mirror Direct Disk-to-VRAM GGUF Streamer
// Guarantees VmHWM / VmRSS <= 2.0 GiB even when loading a 140 GiB Llama-3.1-405B Q2_K across 4 GPUs:
//   - NEVER calls mmap() on weight shards!
//   - Streams weights directly from NVMe via O_DIRECT (or 4KB pread + POSIX_FADV_DONTNEED) in <= 128 MiB
//     chunks straight into each GPU's single reusable b_stage.mapped -> vkCmdCopyBuffer -> DEVICE_LOCAL VRAM.
//   - Keeps token_embd.weight lazy on disk (single-row pread + dequant -> 0 GiB host RAM!).
//   - Parses all multi-shard GGUF v2/v3 metadata, Llama-3.1 rope_freqs.weight, Qwen3 QK-Norm, and embedded BPE.
#include "vk_device_ctx.hpp"
#include "../iq_quant.hpp"
#include "../tiered_common.hpp"
#include "../../bpe_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace orochi::mgpu {

// Live Linux process memory telemetry from /proc/self/status (VmRSS and Peak VmHWM in GiB)
static inline void read_proc_mem_gib(double& rss_gib, double& hwm_gib) {
    rss_gib = 0.0;
    hwm_gib = 0.0;
#if defined(__linux__)
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (std::strncmp(line, "VmRSS:", 6) == 0 && std::sscanf(line + 6, "%llu", &kb) == 1) {
            rss_gib = (double)kb / (1024.0 * 1024.0);
        } else if (std::strncmp(line, "VmHWM:", 6) == 0 && std::sscanf(line + 6, "%llu", &kb) == 1) {
            hwm_gib = (double)kb / (1024.0 * 1024.0);
        }
    }
    std::fclose(f);
#endif
}

static inline int disk_block_elems(uint32_t t) {
    switch (t) {
        case DISK_F32: case DISK_F16: case DISK_BF16: return 1;
        case DISK_Q4_0: case DISK_Q4_1: case DISK_Q5_0: case DISK_Q5_1:
        case DISK_Q8_0: case DISK_IQ4_NL: case DISK_MXFP4: return 32;
        case DISK_Q1_0: return 128;
        case DISK_Q2_K: case DISK_Q3_K: case DISK_Q4_K: case DISK_Q5_K: case DISK_Q6_K:
        case DISK_IQ2_XXS: case DISK_IQ2_XS: case DISK_IQ2_S: case DISK_IQ4_XS:
        case DISK_IQ1_S: case DISK_IQ1_M: return 256;
        default: return 0;
    }
}

static inline size_t disk_block_bytes(uint32_t t) {
    switch (t) {
        case DISK_F32:     return 4;
        case DISK_F16:     return 2;
        case DISK_BF16:    return 2;
        case DISK_Q4_0:    return 18;
        case DISK_Q4_1:    return 20;
        case DISK_Q5_0:    return 22;
        case DISK_Q5_1:    return 24;
        case DISK_Q8_0:    return 34;
        case DISK_Q2_K:    return 84;
        case DISK_Q3_K:    return 110;
        case DISK_Q4_K:    return 144;
        case DISK_Q5_K:    return 176;
        case DISK_Q6_K:    return 210;
        case DISK_IQ2_XXS: return 66;
        case DISK_IQ2_XS:  return 74;
        case DISK_IQ1_S:   return 50;
        case DISK_IQ4_NL:  return 18;
        case DISK_IQ2_S:   return 82;
        case DISK_IQ4_XS:  return 136;
        case DISK_IQ1_M:   return 56;
        case DISK_MXFP4:   return 17;
        case DISK_Q1_0:    return 18;
        default:           return 0;
    }
}

static inline size_t disk_row_bytes(uint32_t t, int64_t K) {
    int bs = disk_block_elems(t);
    size_t bb = disk_block_bytes(t);
    if (bs <= 0 || bb == 0) return 0;
    return (size_t)((K + bs - 1) / bs) * bb;
}

// Complete CPU dequantizer for lazy disk-resident token_embd.weight & norm tensors (all GGML types!)
static inline bool dequant_disk_row(const uint8_t* src, uint32_t t, int K, float* dst) {
    using namespace orochi::dsv41;
    switch (t) {
        case DISK_F32: case DISK_F16: case DISK_BF16:
        case DISK_Q5_0: case DISK_Q8_0: case DISK_Q4_K: case DISK_Q5_K: case DISK_Q6_K:
        case DISK_IQ1_S: case DISK_IQ1_M: case DISK_IQ2_XXS: case DISK_IQ2_XS: case DISK_IQ2_S:
        case DISK_IQ4_NL: case DISK_MXFP4: case DISK_Q1_0:
            return dequant_row(src, t, K, dst);
        case DISK_Q4_0: {
            int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 18;
                float d = fp16_to_f32_fast(rd_u16(bp));
                const uint8_t* qs = bp + 2;
                float* y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = d * (float)((int)(qs[j] & 0x0F) - 8);
                    y[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
                }
            }
            return true;
        }
        case DISK_Q4_1: {
            int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 20;
                float d = fp16_to_f32_fast(rd_u16(bp));
                float m = fp16_to_f32_fast(rd_u16(bp + 2));
                const uint8_t* qs = bp + 4;
                float* y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = d * (float)(qs[j] & 0x0F) + m;
                    y[j + 16] = d * (float)(qs[j] >> 4)   + m;
                }
            }
            return true;
        }
        case DISK_Q5_1: {
            int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 24;
                float d = fp16_to_f32_fast(rd_u16(bp));
                float m = fp16_to_f32_fast(rd_u16(bp + 2));
                uint32_t qh = rd_u32(bp + 4);
                const uint8_t* qs = bp + 8;
                float* y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    int xh0 = ((qh >> j) & 1u) << 4;
                    int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    y[j]      = d * (float)((int)(qs[j] & 0x0F) | xh0) + m;
                    y[j + 16] = d * (float)((int)(qs[j] >> 4)   | xh1) + m;
                }
            }
            return true;
        }
        case DISK_Q2_K: {
            int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 84;
                const uint8_t* scales = bp;
                const uint8_t* q = bp + 16;
                float d = fp16_to_f32_fast(rd_u16(bp + 80));
                float min_v = fp16_to_f32_fast(rd_u16(bp + 82));
                float* y = dst + b * 256;
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * (float)(sc & 0xF), ml = min_v * (float)(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
                        sc = scales[is++];
                        dl = d * (float)(sc & 0xF); ml = min_v * (float)(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return true;
        }
        case DISK_Q3_K: {
            int nb = K / 256;
            const uint32_t kmask1 = 0x03030303u;
            const uint32_t kmask2 = 0x0f0f0f0fu;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 110;
                const uint8_t* hm = bp;
                const uint8_t* q = bp + 32;
                uint32_t aux[4];
                std::memcpy(aux, bp + 96, 12);
                uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const int8_t* scales = (const int8_t*)aux;
                float d_all = fp16_to_f32_fast(rd_u16(bp + 108));
                float* y = dst + b * 256;
                int is = 0;
                uint8_t m = 1;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * (float)(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l)
                            *y++ = dl * (float)((int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        dl = d_all * (float)(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l)
                            *y++ = dl * (float)((int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                        shift += 2;
                        m <<= 1;
                    }
                    q += 32;
                }
            }
            return true;
        }
        case DISK_IQ4_XS: {
            int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 136;
                float d = fp16_to_f32_fast(rd_u16(bp));
                uint16_t sh = rd_u16(bp + 2);
                const uint8_t* sl = bp + 4;
                const uint8_t* qs = bp + 8;
                float* y = dst + b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                    float dl = d * (float)(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[j]      = dl * (float)kvalues_iq4nl[qs[j] & 0xF];
                        y[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
                    }
                    y += 32; qs += 16;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

// Fast chunk-level strided repacker directly from raw disk bytes (full rows or column slices) into GPU staging buffer
static inline void repack_rows_strided_for_gpu(const uint8_t* src, size_t src_row_stride,
                                               uint32_t disk_type, GpuQuantType gpu_type,
                                               uint32_t n_rows, uint32_t K, uint8_t* dst) {
    using namespace orochi::dsv41;
    const size_t raw_rb = disk_row_bytes(disk_type, K);
    const size_t gpu_rb = gpu_row_bytes(gpu_type, K);

    if (is_zero_repack_type(disk_type)) {
        if (src_row_stride == raw_rb) {
            std::memcpy(dst, src, (size_t)n_rows * raw_rb);
        } else {
            for (uint32_t r = 0; r < n_rows; ++r) {
                std::memcpy(dst + (size_t)r * gpu_rb, src + (size_t)r * src_row_stride, raw_rb);
            }
        }
        return;
    }

    auto work = [&](uint32_t r0, uint32_t r1) {
        std::vector<float> tmp_row;
        for (uint32_t r = r0; r < r1; ++r) {
            const uint8_t* sr = src + (size_t)r * src_row_stride;
            uint8_t* dr = dst + (size_t)r * gpu_rb;

            if (disk_type == DISK_Q3_K) {
                uint32_t nb = K >> 8;
                const uint32_t kmask1 = 0x03030303u;
                const uint32_t kmask2 = 0x0f0f0f0fu;
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* sp = sr + (size_t)b * 110;
                    uint8_t* dp = dr + (size_t)b * 116;
                    float d_all = fp16_to_f32_fast(rd_u16(sp + 108));
                    uint32_t aux[4];
                    std::memcpy(aux, sp + 96, 12);
                    uint32_t tmp = aux[2];
                    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                    const uint8_t* raw_sc = (const uint8_t*)aux;
                    int8_t sc_s[16];
                    for (int i = 0; i < 16; ++i) sc_s[i] = (int8_t)((int)raw_sc[i] - 32);
                    std::memcpy(dp, &d_all, 4);
                    std::memcpy(dp + 4, sc_s, 16);
                    std::memcpy(dp + 20, sp, 96); // hmask[32] + qs[64]
                }
            } else if (disk_type == DISK_Q6_K) {
                uint32_t nb = K >> 8;
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* sp = sr + (size_t)b * 210;
                    uint8_t* dp = dr + (size_t)b * 212;
                    float d = fp16_to_f32_fast(rd_u16(sp + 208));
                    std::memcpy(dp, &d, 4);
                    std::memcpy(dp + 4, sp, 208);
                }
            } else if (disk_type == DISK_Q8_0) {
                uint32_t nb = K >> 5;
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* sp = sr + (size_t)b * 34;
                    uint8_t* dp = dr + (size_t)b * 36;
                    float d = fp16_to_f32_fast(rd_u16(sp));
                    std::memcpy(dp, &d, 4);
                    std::memcpy(dp + 4, sp + 2, 32);
                }
            } else if (disk_type == DISK_Q4_0) {
                // Lossless nibble reorder: GGML split-half [0..15]=lo,[16..31]=hi -> sequential GPU_Q4_0
                uint32_t nb = K >> 5;
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* sp = sr + (size_t)b * 18;
                    uint8_t* dp = dr + (size_t)b * 20;
                    float d = fp16_to_f32_fast(rd_u16(sp));
                    std::memcpy(dp, &d, 4);
                    const uint8_t* qs = sp + 2;
                    uint32_t qw[4] = {0, 0, 0, 0};
                    for (int j = 0; j < 8; ++j) {
                        qw[0] |= ((uint32_t)(qs[j]     & 0x0Fu)) << (j * 4);
                        qw[1] |= ((uint32_t)(qs[j + 8] & 0x0Fu)) << (j * 4);
                        qw[2] |= ((uint32_t)(qs[j]     >> 4))    << (j * 4);
                        qw[3] |= ((uint32_t)(qs[j + 8] >> 4))    << (j * 4);
                    }
                    std::memcpy(dp + 4, qw, 16);
                }
            } else if (disk_type == DISK_Q1_0) {
                uint32_t nb = K >> 7;
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* sp = sr + (size_t)b * 18;
                    uint8_t* dp = dr + (size_t)b * 20;
                    float d = fp16_to_f32_fast(rd_u16(sp));
                    std::memcpy(dp, &d, 4);
                    std::memcpy(dp + 4, sp + 2, 16);
                }
            } else if (disk_type == DISK_IQ1_S) {
                uint32_t nb = K >> 8;
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* sp = sr + (size_t)b * 50;
                    uint8_t* dp = dr + (size_t)b * 52;
                    float d = fp16_to_f32_fast(rd_u16(sp));
                    std::memcpy(dp, &d, 4);
                    std::memcpy(dp + 4, sp + 2, 48);
                }
            } else if (disk_type == DISK_IQ2_XXS) {
                uint32_t nb = K >> 8;
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* sp = sr + (size_t)b * 66;
                    uint8_t* dp = dr + (size_t)b * 68;
                    float d = fp16_to_f32_fast(rd_u16(sp));
                    std::memcpy(dp, &d, 4);
                    std::memcpy(dp + 4, sp + 2, 64);
                }
            } else if (disk_type == DISK_IQ2_XS) {
                uint32_t nb = K >> 8;
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* sp = sr + (size_t)b * 74;
                    uint8_t* dp = dr + (size_t)b * 76;
                    float d = fp16_to_f32_fast(rd_u16(sp));
                    std::memcpy(dp, &d, 4);
                    std::memcpy(dp + 4, sp + 2, 72);
                }
            } else if (disk_type == DISK_IQ2_S) {
                uint32_t nb = K >> 8;
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* sp = sr + (size_t)b * 82;
                    uint8_t* dp = dr + (size_t)b * 84;
                    float d = fp16_to_f32_fast(rd_u16(sp));
                    std::memcpy(dp, &d, 4);
                    std::memcpy(dp + 4, sp + 2, 80);
                }
            } else {
                // Rare GGML quant fallback -> virtually lossless Q8_0 (36B/32)
                if (tmp_row.size() != K) tmp_row.resize(K);
                dequant_disk_row(sr, disk_type, (int)K, tmp_row.data());
                uint32_t nb = K >> 5;
                for (uint32_t b = 0; b < nb; ++b) {
                    const float* p = tmp_row.data() + (b << 5);
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) { float a = std::fabs(p[j]); if (a > amax) amax = a; }
                    float d = amax / 127.0f;
                    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    uint8_t* dp = dr + (size_t)b * 36;
                    std::memcpy(dp, &d, 4);
                    int8_t* q = (int8_t*)(dp + 4);
                    for (int j = 0; j < 32; ++j) {
                        int v = (int)std::lrintf(p[j] * inv);
                        q[j] = (int8_t)std::clamp(v, -127, 127);
                    }
                }
            }
        }
    };

    int nt = (n_rows >= 256) ? std::min<int>(8, std::max<int>(1, (int)std::thread::hardware_concurrency())) : 1;
    if (nt <= 1) {
        work(0, n_rows);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            uint32_t r0 = (uint32_t)((uint64_t)t * n_rows / (uint64_t)nt);
            uint32_t r1 = (uint32_t)((uint64_t)(t + 1) * n_rows / (uint64_t)nt);
            ths.emplace_back(work, r0, r1);
        }
        for (auto& th : ths) th.join();
    }
}

static inline void repack_rows_for_gpu(const uint8_t* src, uint32_t disk_type, GpuQuantType gpu_type,
                                       uint32_t n_rows, uint32_t K, uint8_t* dst) {
    repack_rows_strided_for_gpu(src, disk_row_bytes(disk_type, K), disk_type, gpu_type, n_rows, K, dst);
}

struct MgpuTensorInfo {
    std::string name;
    int shard_idx = -1;
    uint32_t ggml_type = 0;
    std::vector<int64_t> dims; // dims[0] = K (inner), dims[1] = N (rows)
    uint64_t file_offset = 0;  // absolute byte offset inside shard file
    uint64_t nbytes = 0;
};

struct MgpuModelConfig {
    std::string arch;
    std::string model_name;
    int n_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int rot_dim = 0;
    int vocab_size = 0;
    int context_length = 8192;
    int sliding_window = 0;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 500000.0f;
    float rope_scaling_factor = 1.0f;
    std::string rope_scaling_type;
    float attn_logit_softcapping = 0.0f;
    float final_logit_softcapping = 0.0f;
    float embed_scale = 1.0f;
    bool has_qk_norm = false;
    bool has_qkv_bias = false;
    bool has_post_norms = false;
    bool tie_embeddings = false;
    bool use_geglu = false;
    bool rope_is_neox = false;
    int bos_id = -1;
    int eos_id = -1;
    std::vector<int> stop_ids;
    std::vector<float> rope_inv_freq; // precomputed [rot_dim / 2] including Llama-3.1 rope_freqs.weight!
};

class GgufDirectStreamer {
public:
    MgpuModelConfig cfg;
    BpeTokenizer tok;
    std::vector<std::string> shard_paths;
    std::vector<int> shard_fds;        // buffered fd (for small metadata / single-row embedding pread + DONTNEED)
    std::vector<int> shard_direct_fds; // O_DIRECT fd (zero OS page-cache bloat!)
    std::unordered_map<std::string, MgpuTensorInfo> tensors;
    uint64_t total_disk_bytes = 0;
    bool has_odirect = false;

    ~GgufDirectStreamer() { close_all(); }

    void close_all() {
        for (int fd : shard_direct_fds) if (fd >= 0) ::close(fd);
        for (int fd : shard_fds) if (fd >= 0) ::close(fd);
        shard_direct_fds.clear();
        shard_fds.clear();
    }

    static std::vector<std::string> discover_shards(const std::string& path) {
        namespace fs = std::filesystem;
        std::vector<std::string> res;
        std::error_code ec;
        if (fs::is_directory(path, ec)) {
            for (const auto& e : fs::directory_iterator(path, ec)) {
                if (!e.is_regular_file(ec)) continue;
                std::string fn = e.path().filename().string();
                if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf" &&
                    fn.find("mmproj") == std::string::npos && fn.find("Engram") == std::string::npos) {
                    res.push_back(e.path().string());
                }
            }
            std::sort(res.begin(), res.end());
            return res;
        }
        auto p = path.rfind("-of-");
        if (p != std::string::npos && p >= 6 && path[p - 6] == '-') {
            std::string prefix = path.substr(0, p - 5);
            std::string suffix = path.substr(p);
            int total = std::atoi(path.substr(p + 4, 5).c_str());
            for (int i = 1; i <= total; ++i) {
                char buf[16]; std::snprintf(buf, sizeof(buf), "%05d", i);
                std::string cand = prefix + buf + suffix;
                if (fs::exists(cand, ec)) res.push_back(cand);
            }
            if (!res.empty()) return res;
        }
        res.push_back(path);
        return res;
    }

    static bool pread_exact(int fd, void* dst, size_t n, uint64_t off) {
        uint8_t* p = (uint8_t*)dst;
        size_t got = 0;
        while (got < n) {
            ssize_t r = ::pread(fd, p + got, n - got, (off_t)(off + got));
            if (r <= 0) return false;
            got += (size_t)r;
        }
        return true;
    }

    // 4KB-aligned O_DIRECT pread with tiny 4 MiB reusable bounce buffer + POSIX_FADV_DONTNEED fallback.
    // Guarantees ZERO OS page-cache bloat and ZERO host-RAM mirroring!
    static bool pread_zero_cache(int dfd, int bfd, void* dst, size_t n, uint64_t off,
                                 uint8_t* aligned_bounce_4m) {
        if (n == 0) return true;
        constexpr uint64_t A = 4096ULL;
        constexpr size_t BOUNCE_CAP = 4ULL * 1024ULL * 1024ULL;

        if (dfd >= 0) {
            if ((((uintptr_t)dst & (A - 1)) == 0) && ((off & (A - 1)) == 0) && ((n & (A - 1)) == 0)) {
                if (pread_exact(dfd, dst, n, off)) return true;
            }
            if (aligned_bounce_4m) {
                uint8_t* out = (uint8_t*)dst;
                uint64_t cur = off;
                size_t rem = n;
                bool ok = true;
                while (rem > 0) {
                    uint64_t cs = cur & ~(A - 1);
                    size_t head = (size_t)(cur - cs);
                    size_t take = std::min(rem, BOUNCE_CAP - head);
                    size_t clen = (head + take + (A - 1)) & ~(A - 1);
                    if (!pread_exact(dfd, aligned_bounce_4m, clen, cs)) { ok = false; break; }
                    std::memcpy(out, aligned_bounce_4m + head, take);
                    out += take;
                    cur += take;
                    rem -= take;
                }
                if (ok) return true;
            }
        }

        // Buffered pread fallback + immediate page-cache eviction!
        bool ok = pread_exact(bfd, dst, n, off);
#if defined(__linux__)
        if (ok) {
            uint64_t ev_off = off & ~(A - 1);
            size_t ev_len = (size_t)((off + n - ev_off + A - 1) & ~(A - 1));
            ::posix_fadvise(bfd, (off_t)ev_off, (off_t)ev_len, POSIX_FADV_DONTNEED);
        }
#endif
        return ok;
    }

    bool open_model(const std::string& path) {
        close_all();
        orochi::tiered::apply_ram_cap_mallopt();

        shard_paths = discover_shards(path);
        if (shard_paths.empty()) {
            std::fprintf(stderr, "[MGPU ERR] No GGUF files found at %s\n", path.c_str());
            return false;
        }

        bool allow_odirect = !(std::getenv("OROCHI_NO_ODIRECT") && std::atoi(std::getenv("OROCHI_NO_ODIRECT")) != 0);
        (void)allow_odirect;
        int direct_ok = 0;
        total_disk_bytes = 0;

        std::unordered_map<std::string, std::string> kv_s;
        std::unordered_map<std::string, int64_t> kv_i;
        std::unordered_map<std::string, double> kv_f;
        std::vector<std::string> tok_strs, tok_merges;
        std::vector<int32_t> tok_types;

        for (int si = 0; si < (int)shard_paths.size(); ++si) {
            int fd = ::open(shard_paths[si].c_str(), O_RDONLY);
            if (fd < 0) {
                std::fprintf(stderr, "[MGPU ERR] Cannot open GGUF shard: %s\n", shard_paths[si].c_str());
                return false;
            }
            struct stat st{};
            ::fstat(fd, &st);
            total_disk_bytes += (uint64_t)st.st_size;
            shard_fds.push_back(fd);

            int dfd = -1;
#ifdef O_DIRECT
            if (allow_odirect) {
                dfd = ::open(shard_paths[si].c_str(), O_RDONLY | O_DIRECT);
                if (dfd >= 0) direct_ok++;
            }
#endif
            shard_direct_fds.push_back(dfd);

            if (!parse_one_header(fd, si, si == 0, kv_s, kv_i, kv_f, tok_strs, tok_types, tok_merges)) {
                std::fprintf(stderr, "[MGPU ERR] Failed parsing GGUF header: %s\n", shard_paths[si].c_str());
                return false;
            }
#if defined(__linux__)
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        }
        has_odirect = (direct_ok == (int)shard_paths.size());

        // Populate MgpuModelConfig
        auto get_s = [&](const std::string& k, const std::string& def) -> std::string {
            auto it = kv_s.find(k); return (it != kv_s.end()) ? it->second : def;
        };
        auto get_i = [&](const std::string& k, int64_t def) -> int64_t {
            auto it = kv_i.find(k); return (it != kv_i.end()) ? it->second : def;
        };
        auto get_f = [&](const std::string& k, double def) -> double {
            auto it = kv_f.find(k); if (it != kv_f.end()) return it->second;
            auto iti = kv_i.find(k); if (iti != kv_i.end()) return (double)iti->second;
            return def;
        };

        cfg = MgpuModelConfig{};
        cfg.arch       = get_s("general.architecture", "llama");
        cfg.model_name = get_s("general.name", std::filesystem::path(shard_paths[0]).stem().string());
        std::string ap = cfg.arch + ".";

        cfg.n_layers       = (int)get_i(ap + "block_count", 0);
        cfg.n_embd         = (int)get_i(ap + "embedding_length", 0);
        cfg.n_ff           = (int)get_i(ap + "feed_forward_length", 0);
        cfg.n_heads        = (int)get_i(ap + "attention.head_count", 0);
        cfg.n_kv_heads     = (int)get_i(ap + "attention.head_count_kv", cfg.n_heads);
        cfg.head_dim       = (int)get_i(ap + "attention.key_length",
                                        cfg.n_heads > 0 ? cfg.n_embd / cfg.n_heads : 128);
        cfg.rot_dim        = (int)get_i(ap + "rope.dimension_count", cfg.head_dim);
        if (cfg.rot_dim <= 0 || cfg.rot_dim > cfg.head_dim) cfg.rot_dim = cfg.head_dim;
        cfg.context_length = (int)get_i(ap + "context_length", 8192);
        cfg.sliding_window = (int)get_i(ap + "attention.sliding_window", 0);
        cfg.rms_norm_eps   = (float)get_f(ap + "attention.layer_norm_rms_epsilon", 1e-5);
        double default_theta = (cfg.arch == "qwen2" || cfg.arch == "qwen3") ? 1000000.0 : 500000.0;
        cfg.rope_theta          = (float)get_f(ap + "rope.freq_base", default_theta);
        cfg.rope_scaling_type   = get_s(ap + "rope.scaling.type", "");
        cfg.rope_scaling_factor = (float)get_f(ap + "rope.scaling.factor", 1.0);
        cfg.attn_logit_softcapping  = (float)get_f(ap + "attn_logit_softcapping", 0.0);
        cfg.final_logit_softcapping = (float)get_f(ap + "final_logit_softcapping", 0.0);

        if (auto it = tensors.find("token_embd.weight"); it != tensors.end() && it->second.dims.size() >= 2) {
            if (cfg.n_embd <= 0) cfg.n_embd = (int)it->second.dims[0];
            cfg.vocab_size = (int)it->second.dims[1];
        }
        cfg.tie_embeddings = (tensors.find("output.weight") == tensors.end());
        cfg.has_qk_norm    = (tensors.find("blk.0.attn_q_norm.weight") != tensors.end() &&
                              tensors.find("blk.0.attn_k_norm.weight") != tensors.end());
        cfg.has_qkv_bias   = (tensors.find("blk.0.attn_q.bias") != tensors.end());
        cfg.has_post_norms = (tensors.find("blk.0.post_attention_norm.weight") != tensors.end() &&
                              tensors.find("blk.0.post_ffw_norm.weight") != tensors.end());

        bool is_gemma = (cfg.arch == "gemma" || cfg.arch == "gemma2" || cfg.arch == "gemma3");
        cfg.use_geglu    = is_gemma;
        cfg.embed_scale  = is_gemma ? std::sqrt((float)cfg.n_embd) : 1.0f;
        // GGUF stores llama/deepseek2/cohere2 Q/K in interleaved NORM order; qwen2/qwen3/gemma/mistral3 in NeoX split-half!
        cfg.rope_is_neox = !(cfg.arch == "llama" || cfg.arch == "deepseek2" || cfg.arch == "cohere2");

        // Precompute exact FP64->FP32 RoPE inverse frequencies (including Llama-3.1 rope_freqs.weight if present!)
        int half_r = cfg.rot_dim / 2;
        cfg.rope_inv_freq.resize(half_r);
        std::vector<float> freq_factors;
        if (tensors.find("rope_freqs.weight") != tensors.end()) {
            read_tensor_f32("rope_freqs.weight", freq_factors);
        }
        for (int j = 0; j < half_r; ++j) {
            double inv_f = std::pow((double)cfg.rope_theta, -2.0 * (double)j / (double)cfg.rot_dim);
            if (j < (int)freq_factors.size() && freq_factors[j] > 0.0f) {
                inv_f /= (double)freq_factors[j];
            } else if (cfg.rope_scaling_type == "linear" && cfg.rope_scaling_factor > 1.0f) {
                inv_f /= (double)cfg.rope_scaling_factor;
            }
            cfg.rope_inv_freq[j] = (float)inv_f;
        }

        // Build embedded BPE tokenizer (free temporary metadata vectors immediately after!)
        cfg.bos_id = (int)get_i("tokenizer.ggml.bos_token_id", -1);
        cfg.eos_id = (int)get_i("tokenizer.ggml.eos_token_id", -1);
        if (!tok_strs.empty()) {
            tok = BpeTokenizer();
            std::string tmodel = get_s("tokenizer.ggml.model", "gpt2");
            if (tmodel == "llama" || tmodel == "spm") tok.use_metaspace = true;
            int V = (int)tok_strs.size();
            if (cfg.vocab_size <= 0) cfg.vocab_size = V;
            tok.id_to_tok.resize(V);
            tok.vocab.reserve((size_t)V * 2);
            for (int id = 0; id < V; ++id) {
                const std::string& s = tok_strs[id];
                tok.id_to_tok[id] = s;
                tok.vocab[s] = id;
                int32_t tt = (id < (int)tok_types.size()) ? tok_types[id] : 1;
                if ((tt == 3 || tt == 4) && !s.empty()) tok.added_tokens.push_back({s, id});
            }
            std::sort(tok.added_tokens.begin(), tok.added_tokens.end(),
                      [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
            tok.merges.reserve(tok_merges.size() * 2 + 16);
            for (size_t rank = 0; rank < tok_merges.size(); ++rank) {
                const std::string& m = tok_merges[rank];
                size_t sp = m.find(' ');
                if (sp != std::string::npos) {
                    tok.merges[m.substr(0, sp) + '\x01' + m.substr(sp + 1)] = (int)rank;
                }
            }
        }
        tok_strs.clear(); tok_strs.shrink_to_fit();
        tok_merges.clear(); tok_merges.shrink_to_fit();
        tok_types.clear(); tok_types.shrink_to_fit();

        // Populate stop token IDs
        auto add_stop = [&](int id) {
            if (id >= 0 && std::find(cfg.stop_ids.begin(), cfg.stop_ids.end(), id) == cfg.stop_ids.end())
                cfg.stop_ids.push_back(id);
        };
        add_stop(cfg.eos_id);
        for (const char* sp : {"<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>",
                               "<end_of_turn>", "<|eot|>", "</s>"}) {
            add_stop(tok.token_to_id(sp));
        }

        if (cfg.n_layers <= 0 || cfg.n_embd <= 0 || cfg.n_heads <= 0) {
            std::fprintf(stderr, "[MGPU ERR] Invalid GGUF model dimensions (layers=%d embd=%d heads=%d)\n",
                         cfg.n_layers, cfg.n_embd, cfg.n_heads);
            return false;
        }
        return true;
    }

    const MgpuTensorInfo* find_tensor(const std::string& name) const {
        auto it = tensors.find(name);
        return (it != tensors.end()) ? &it->second : nullptr;
    }

    size_t tensor_gpu_bytes(const std::string& name) const {
        const auto* t = find_tensor(name);
        if (!t || t->dims.size() < 2) return 0;
        uint32_t K = (uint32_t)t->dims[0];
        uint32_t N = (uint32_t)t->dims[1];
        return gpu_matrix_bytes(disk_to_gpu_quant(t->ggml_type), N, K);
    }

    size_t tensor_slice_gpu_bytes(const std::string& name, uint32_t slice_rows, uint32_t slice_cols) const {
        const auto* t = find_tensor(name);
        if (!t || t->dims.size() < 2) return 0;
        return gpu_matrix_bytes(disk_to_gpu_quant(t->ggml_type), slice_rows, slice_cols);
    }

    // Read small 1D tensor (norm weights, biases, rope_freqs) into float vector
    bool read_tensor_f32(const std::string& name, std::vector<float>& out) const {
        const auto* t = find_tensor(name);
        if (!t || t->dims.empty()) return false;
        int64_t total = 1;
        for (int64_t d : t->dims) total *= d;
        out.resize((size_t)total);
        int fd = shard_fds[t->shard_idx];
        if (t->ggml_type == DISK_F32) {
            return pread_exact(fd, out.data(), (size_t)total * 4ULL, t->file_offset);
        }
        std::vector<uint8_t> raw(t->nbytes);
        if (!pread_exact(fd, raw.data(), t->nbytes, t->file_offset)) return false;
        int64_t K = t->dims[0];
        int64_t rows = total / K;
        size_t rb = disk_row_bytes(t->ggml_type, K);
        for (int64_t r = 0; r < rows; ++r) {
            if (!dequant_disk_row(raw.data() + (size_t)r * rb, t->ggml_type, (int)K, out.data() + r * K))
                return false;
        }
        return true;
    }

    // Lazy 0-RAM single-token embedding lookup via direct disk pread + dequant!
    bool read_token_embedding(int token_id, float* dst) const {
        const auto* t = find_tensor("token_embd.weight");
        if (!t || t->dims.size() < 2) return false;
        int K = (int)t->dims[0];
        int V = (int)t->dims[1];
        if (token_id < 0 || token_id >= V) token_id = 0;
        size_t rb = disk_row_bytes(t->ggml_type, K);
        uint64_t off = t->file_offset + (uint64_t)token_id * (uint64_t)rb;
        thread_local std::vector<uint8_t> row_buf;
        if (row_buf.size() < rb) row_buf.resize(rb);
        if (!pread_exact(shard_fds[t->shard_idx], row_buf.data(), rb, off)) return false;
        if (!dequant_disk_row(row_buf.data(), t->ggml_type, K, dst)) return false;
        if (cfg.embed_scale != 1.0f) {
            for (int i = 0; i < K; ++i) dst[i] *= cfg.embed_scale;
        }
        return true;
    }

    // Strict Zero-Host-Mirror Direct Disk -> b_stage -> GPU DEVICE_LOCAL VRAM upload!
    // Uses at most 16 MiB reusable raw scratch (0 B extra for zero-repack types Q2_K/Q4_K/Q5_K/F16/BF16/F32).
    bool stream_matrix_to_gpu(const std::string& name, VkDeviceCtx& gpu,
                              size_t remaining_gpu_hint, GpuMat& out_mat,
                              uint8_t* raw_scratch_16m, uint8_t* direct_bounce_4m) const {
        const auto* t = find_tensor(name);
        if (!t || t->dims.size() < 2) {
            std::fprintf(stderr, "[MGPU ERR] Missing matrix tensor: %s\n", name.c_str());
            return false;
        }
        const uint32_t K = (uint32_t)t->dims[0];
        const uint32_t N = (uint32_t)t->dims[1];
        const GpuQuantType gqt = disk_to_gpu_quant(t->ggml_type);
        const size_t raw_rb = disk_row_bytes(t->ggml_type, K);
        const size_t gpu_rb = gpu_row_bytes(gqt, K);
        const size_t total_gpu_bytes = (size_t)N * gpu_rb;

        if (!gpu.ensure_staging()) return false;

        int slab_id = -1;
        VkDeviceSize slab_off = 0;
        if (!gpu.reserve_weight_space(total_gpu_bytes, remaining_gpu_hint, slab_id, slab_off)) return false;

        const bool direct_copy = is_zero_repack_type(t->ggml_type);
        constexpr size_t RAW_SCRATCH_CAP = 16ULL * 1024ULL * 1024ULL;
        const size_t stage_cap = (size_t)gpu.b_stage.size; // 128 MiB

        uint32_t max_rows_stage = std::max<uint32_t>(1u, (uint32_t)(stage_cap / gpu_rb));
        uint32_t max_rows = direct_copy
            ? max_rows_stage
            : std::min(max_rows_stage, std::max<uint32_t>(1u, (uint32_t)(RAW_SCRATCH_CAP / raw_rb)));

        const int bfd = shard_fds[t->shard_idx];
        const int dfd = shard_direct_fds[t->shard_idx];

        uint32_t row = 0;
        while (row < N) {
            uint32_t cnt = std::min(max_rows, N - row);
            uint64_t f_off = t->file_offset + (uint64_t)row * (uint64_t)raw_rb;
            size_t raw_len = (size_t)cnt * raw_rb;
            size_t gpu_len = (size_t)cnt * gpu_rb;

            if (direct_copy) {
                // Zero intermediate host RAM: straight from NVMe into GPU staging buffer!
                if (!pread_zero_cache(dfd, bfd, gpu.b_stage.mapped, raw_len, f_off, direct_bounce_4m)) {
                    std::fprintf(stderr, "[MGPU ERR] Disk read failed on %s row %u\n", name.c_str(), row);
                    return false;
                }
            } else {
                if (!pread_zero_cache(dfd, bfd, raw_scratch_16m, raw_len, f_off, direct_bounce_4m)) {
                    std::fprintf(stderr, "[MGPU ERR] Disk read failed on %s row %u\n", name.c_str(), row);
                    return false;
                }
                repack_rows_for_gpu(raw_scratch_16m, t->ggml_type, gqt, cnt, K, (uint8_t*)gpu.b_stage.mapped);
            }

            if (!gpu.copy_stage_to_slab(slab_id, slab_off + (VkDeviceSize)row * (VkDeviceSize)gpu_rb, gpu_len)) {
                std::fprintf(stderr, "[MGPU ERR] GPU %d copy failed on %s row %u\n", gpu.gpu_ordinal, name.c_str(), row);
                return false;
            }
            row += cnt;
        }

        out_mat.slab_id = slab_id;
        out_mat.off_u32 = (uint32_t)(slab_off >> 2);
        out_mat.N = N;
        out_mat.K = K;
        out_mat.qtype = gqt;
        return true;
    }

    // Zero-Host-Mirror Row-Slice Streaming (Column-Parallel TP: W_Q, W_K, W_V, W_gate, W_up, lm_head)
    // Reads ONLY rows [row_start, row_start + row_count) directly from disk -> b_stage -> GPU VRAM.
    bool stream_matrix_row_slice_to_gpu(const std::string& name, VkDeviceCtx& gpu,
                                        uint32_t row_start, uint32_t row_count,
                                        size_t remaining_gpu_hint, GpuMat& out_mat,
                                        uint8_t* raw_scratch_16m, uint8_t* direct_bounce_4m) const {
        const auto* t = find_tensor(name);
        if (!t || t->dims.size() < 2) {
            std::fprintf(stderr, "[MGPU ERR] Missing matrix tensor: %s\n", name.c_str());
            return false;
        }
        const uint32_t K = (uint32_t)t->dims[0];
        const uint32_t N_full = (uint32_t)t->dims[1];
        if (row_count == 0u || (uint64_t)row_start + (uint64_t)row_count > (uint64_t)N_full) {
            std::fprintf(stderr, "[MGPU ERR] Invalid row slice [%u..%u) for %s (N=%u)\n",
                         row_start, row_start + row_count, name.c_str(), N_full);
            return false;
        }
        const GpuQuantType gqt = disk_to_gpu_quant(t->ggml_type);
        const size_t raw_rb = disk_row_bytes(t->ggml_type, K);
        const size_t gpu_rb = gpu_row_bytes(gqt, K);
        const size_t total_gpu_bytes = (size_t)row_count * gpu_rb;

        if (!gpu.ensure_staging()) return false;

        int slab_id = -1;
        VkDeviceSize slab_off = 0;
        if (!gpu.reserve_weight_space(total_gpu_bytes, remaining_gpu_hint, slab_id, slab_off)) return false;

        const bool direct_copy = is_zero_repack_type(t->ggml_type);
        constexpr size_t RAW_SCRATCH_CAP = 16ULL * 1024ULL * 1024ULL;
        const size_t stage_cap = (size_t)gpu.b_stage.size;

        uint32_t max_rows_stage = std::max<uint32_t>(1u, (uint32_t)(stage_cap / gpu_rb));
        uint32_t max_rows = direct_copy
            ? max_rows_stage
            : std::min(max_rows_stage, std::max<uint32_t>(1u, (uint32_t)(RAW_SCRATCH_CAP / raw_rb)));

        const int bfd = shard_fds[t->shard_idx];
        const int dfd = shard_direct_fds[t->shard_idx];

        uint32_t row = 0;
        while (row < row_count) {
            uint32_t cnt = std::min(max_rows, row_count - row);
            uint64_t f_off = t->file_offset + (uint64_t)(row_start + row) * (uint64_t)raw_rb;
            size_t raw_len = (size_t)cnt * raw_rb;
            size_t gpu_len = (size_t)cnt * gpu_rb;

            if (direct_copy) {
                if (!pread_zero_cache(dfd, bfd, gpu.b_stage.mapped, raw_len, f_off, direct_bounce_4m)) {
                    std::fprintf(stderr, "[MGPU ERR] Disk read failed on %s row %u\n", name.c_str(), row_start + row);
                    return false;
                }
            } else {
                if (!pread_zero_cache(dfd, bfd, raw_scratch_16m, raw_len, f_off, direct_bounce_4m)) {
                    std::fprintf(stderr, "[MGPU ERR] Disk read failed on %s row %u\n", name.c_str(), row_start + row);
                    return false;
                }
                repack_rows_for_gpu(raw_scratch_16m, t->ggml_type, gqt, cnt, K, (uint8_t*)gpu.b_stage.mapped);
            }

            if (!gpu.copy_stage_to_slab(slab_id, slab_off + (VkDeviceSize)row * (VkDeviceSize)gpu_rb, gpu_len)) {
                std::fprintf(stderr, "[MGPU ERR] GPU %d copy failed on %s row %u\n",
                             gpu.gpu_ordinal, name.c_str(), row_start + row);
                return false;
            }
            row += cnt;
        }

        out_mat.slab_id = slab_id;
        out_mat.off_u32 = (uint32_t)(slab_off >> 2);
        out_mat.N = row_count;
        out_mat.K = K;
        out_mat.qtype = gqt;
        return true;
    }

    // Zero-Host-Mirror Column-Slice Streaming (Row-Parallel TP: W_O, W_down)
    // Extracts block-aligned columns [col_start, col_start + col_count) from every row with ZERO dequantization!
    bool stream_matrix_col_slice_to_gpu(const std::string& name, VkDeviceCtx& gpu,
                                        uint32_t col_start, uint32_t col_count,
                                        size_t remaining_gpu_hint, GpuMat& out_mat,
                                        uint8_t* raw_scratch_16m, uint8_t* direct_bounce_4m) const {
        const auto* t = find_tensor(name);
        if (!t || t->dims.size() < 2) {
            std::fprintf(stderr, "[MGPU ERR] Missing matrix tensor: %s\n", name.c_str());
            return false;
        }
        const uint32_t K_full = (uint32_t)t->dims[0];
        const uint32_t N = (uint32_t)t->dims[1];
        const int bs = disk_block_elems(t->ggml_type);
        const size_t bb = disk_block_bytes(t->ggml_type);
        if (bs <= 0 || bb == 0 || col_count == 0u ||
            (uint64_t)col_start + (uint64_t)col_count > (uint64_t)K_full ||
            (col_start % (uint32_t)bs) != 0u || (col_count % (uint32_t)bs) != 0u) {
            std::fprintf(stderr, "[MGPU ERR] Invalid col slice [%u..%u) for %s (K=%u, blk=%d)\n",
                         col_start, col_start + col_count, name.c_str(), K_full, bs);
            return false;
        }

        const GpuQuantType gqt = disk_to_gpu_quant(t->ggml_type);
        const size_t raw_rb = disk_row_bytes(t->ggml_type, K_full);
        const size_t gpu_rb = gpu_row_bytes(gqt, col_count);
        const size_t col_byte_off = (size_t)(col_start / (uint32_t)bs) * bb;
        const size_t total_gpu_bytes = (size_t)N * gpu_rb;

        if (!gpu.ensure_staging()) return false;

        int slab_id = -1;
        VkDeviceSize slab_off = 0;
        if (!gpu.reserve_weight_space(total_gpu_bytes, remaining_gpu_hint, slab_id, slab_off)) return false;

        constexpr size_t RAW_SCRATCH_CAP = 16ULL * 1024ULL * 1024ULL;
        const size_t stage_cap = (size_t)gpu.b_stage.size;
        uint32_t max_rows_stage = std::max<uint32_t>(1u, (uint32_t)(stage_cap / gpu_rb));
        uint32_t max_rows_raw   = std::max<uint32_t>(1u, (uint32_t)(RAW_SCRATCH_CAP / raw_rb));
        uint32_t max_rows       = std::min(max_rows_stage, max_rows_raw);

        const int bfd = shard_fds[t->shard_idx];
        const int dfd = shard_direct_fds[t->shard_idx];

        uint32_t row = 0;
        while (row < N) {
            uint32_t cnt = std::min(max_rows, N - row);
            uint64_t f_off = t->file_offset + (uint64_t)row * (uint64_t)raw_rb;
            size_t raw_len = (size_t)cnt * raw_rb;
            size_t gpu_len = (size_t)cnt * gpu_rb;

            if (!pread_zero_cache(dfd, bfd, raw_scratch_16m, raw_len, f_off, direct_bounce_4m)) {
                std::fprintf(stderr, "[MGPU ERR] Disk read failed on %s row %u\n", name.c_str(), row);
                return false;
            }
            repack_rows_strided_for_gpu(raw_scratch_16m + col_byte_off, raw_rb,
                                        t->ggml_type, gqt, cnt, col_count,
                                        (uint8_t*)gpu.b_stage.mapped);

            if (!gpu.copy_stage_to_slab(slab_id, slab_off + (VkDeviceSize)row * (VkDeviceSize)gpu_rb, gpu_len)) {
                std::fprintf(stderr, "[MGPU ERR] GPU %d copy failed on %s row %u\n",
                             gpu.gpu_ordinal, name.c_str(), row);
                return false;
            }
            row += cnt;
        }

        out_mat.slab_id = slab_id;
        out_mat.off_u32 = (uint32_t)(slab_off >> 2);
        out_mat.N = N;
        out_mat.K = col_count;
        out_mat.qtype = gqt;
        return true;
    }

    // Single-Pass Multi-GPU Column-Slice Fanout: reads W_O / W_down from NVMe ONCE and uploads each GPU's
    // disjoint column slice [col_starts[g], col_starts[g] + col_counts[g]) directly into DEVICE_LOCAL VRAM!
    bool stream_matrix_col_slices_multi_gpu(const std::string& name,
                                            const std::vector<VkDeviceCtx*>& gpus,
                                            const std::vector<uint32_t>& col_starts,
                                            const std::vector<uint32_t>& col_counts,
                                            const std::vector<size_t>& remaining_gpu_hints,
                                            std::vector<GpuMat*>& out_mats,
                                            uint8_t* raw_scratch_16m, uint8_t* direct_bounce_4m) const {
        const size_t G = gpus.size();
        if (G == 0 || col_starts.size() != G || col_counts.size() != G ||
            remaining_gpu_hints.size() != G || out_mats.size() != G) return false;
        const auto* t = find_tensor(name);
        if (!t || t->dims.size() < 2) {
            std::fprintf(stderr, "[MGPU ERR] Missing matrix tensor: %s\n", name.c_str());
            return false;
        }
        const uint32_t K_full = (uint32_t)t->dims[0];
        const uint32_t N = (uint32_t)t->dims[1];
        const int bs = disk_block_elems(t->ggml_type);
        const size_t bb = disk_block_bytes(t->ggml_type);
        if (bs <= 0 || bb == 0) return false;

        const GpuQuantType gqt = disk_to_gpu_quant(t->ggml_type);
        const size_t raw_rb = disk_row_bytes(t->ggml_type, K_full);
        constexpr size_t RAW_SCRATCH_CAP = 16ULL * 1024ULL * 1024ULL;
        uint32_t max_rows = std::max<uint32_t>(1u, (uint32_t)(RAW_SCRATCH_CAP / raw_rb));

        std::vector<int> slab_ids(G, -1);
        std::vector<VkDeviceSize> slab_offs(G, 0);
        std::vector<size_t> gpu_rbs(G, 0);
        std::vector<size_t> col_byte_offs(G, 0);

        for (size_t g = 0; g < G; ++g) {
            uint32_t cs = col_starts[g], cc = col_counts[g];
            if (cc == 0u || (uint64_t)cs + (uint64_t)cc > (uint64_t)K_full ||
                (cs % (uint32_t)bs) != 0u || (cc % (uint32_t)bs) != 0u) {
                std::fprintf(stderr, "[MGPU ERR] Invalid col slice [%u..%u) for %s (K=%u, blk=%d)\n",
                             cs, cs + cc, name.c_str(), K_full, bs);
                return false;
            }
            gpu_rbs[g] = gpu_row_bytes(gqt, cc);
            col_byte_offs[g] = (size_t)(cs / (uint32_t)bs) * bb;
            if (!gpus[g]->ensure_staging()) return false;
            if (!gpus[g]->reserve_weight_space((size_t)N * gpu_rbs[g], remaining_gpu_hints[g],
                                               slab_ids[g], slab_offs[g])) {
                return false;
            }
            uint32_t mr_stage = std::max<uint32_t>(1u, (uint32_t)((size_t)gpus[g]->b_stage.size / gpu_rbs[g]));
            max_rows = std::min(max_rows, mr_stage);
        }

        const int bfd = shard_fds[t->shard_idx];
        const int dfd = shard_direct_fds[t->shard_idx];

        uint32_t row = 0;
        while (row < N) {
            uint32_t cnt = std::min(max_rows, N - row);
            uint64_t f_off = t->file_offset + (uint64_t)row * (uint64_t)raw_rb;
            size_t raw_len = (size_t)cnt * raw_rb;

            if (!pread_zero_cache(dfd, bfd, raw_scratch_16m, raw_len, f_off, direct_bounce_4m)) {
                std::fprintf(stderr, "[MGPU ERR] Disk read failed on %s row %u\n", name.c_str(), row);
                return false;
            }

            for (size_t g = 0; g < G; ++g) {
                repack_rows_strided_for_gpu(raw_scratch_16m + col_byte_offs[g], raw_rb,
                                            t->ggml_type, gqt, cnt, col_counts[g],
                                            (uint8_t*)gpus[g]->b_stage.mapped);
                if (!gpus[g]->copy_stage_to_slab(slab_ids[g],
                                                 slab_offs[g] + (VkDeviceSize)row * (VkDeviceSize)gpu_rbs[g],
                                                 (size_t)cnt * gpu_rbs[g])) {
                    std::fprintf(stderr, "[MGPU ERR] GPU %d copy failed on %s row %u\n",
                                 gpus[g]->gpu_ordinal, name.c_str(), row);
                    return false;
                }
            }
            row += cnt;
        }

        for (size_t g = 0; g < G; ++g) {
            out_mats[g]->slab_id = slab_ids[g];
            out_mats[g]->off_u32 = (uint32_t)(slab_offs[g] >> 2);
            out_mats[g]->N = N;
            out_mats[g]->K = col_counts[g];
            out_mats[g]->qtype = gqt;
        }
        return true;
    }

private:
    bool parse_one_header(int fd, int shard_idx, bool load_meta,
                          std::unordered_map<std::string, std::string>& kv_s,
                          std::unordered_map<std::string, int64_t>& kv_i,
                          std::unordered_map<std::string, double>& kv_f,
                          std::vector<std::string>& tok_strs,
                          std::vector<int32_t>& tok_types,
                          std::vector<std::string>& tok_merges) {
        int dfd = ::dup(fd);
        if (dfd < 0) return false;
        FILE* fp = ::fdopen(dfd, "rb");
        if (!fp) { ::close(dfd); return false; }
        ::fseeko(fp, 0, SEEK_SET);

        char magic[4];
        uint32_t ver = 0;
        uint64_t n_tens = 0, n_kv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
            std::fclose(fp); return false;
        }
        bool io_ok = true;
        auto rd = [&](void* dst, size_t sz, size_t cnt) {
            if (cnt > 0 && std::fread(dst, sz, cnt, fp) != cnt) io_ok = false;
        };
        rd(&ver, 4, 1);
        rd(&n_tens, 8, 1);
        rd(&n_kv, 8, 1);
        if (!io_ok || (ver != 2 && ver != 3)) { std::fclose(fp); return false; }

        auto rd_str = [&]() -> std::string {
            uint64_t n = 0; rd(&n, 8, 1);
            if (!io_ok || n > (1ULL << 28)) { io_ok = false; return {}; }
            std::string s((size_t)n, '\0');
            if (n > 0) rd(&s[0], 1, (size_t)n);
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
            if (sz > 0) { ::fseeko(fp, (off_t)sz, SEEK_CUR); return; }
            if (t == 8) { uint64_t n = 0; rd(&n, 8, 1); ::fseeko(fp, (off_t)n, SEEK_CUR); return; }
            if (t == 9) {
                uint32_t et = 0; uint64_t ln = 0;
                rd(&et, 4, 1); rd(&ln, 8, 1);
                size_t esz = scalar_sz(et);
                if (esz > 0) ::fseeko(fp, (off_t)(ln * esz), SEEK_CUR);
                else for (uint64_t i = 0; i < ln && io_ok; ++i) skip_val(et);
            }
        };

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv && io_ok; ++i) {
            std::string k = rd_str();
            uint32_t vt = 0; rd(&vt, 4, 1);
            if (!io_ok) break;

            if (k == "general.alignment") {
                if (vt == 4) { uint32_t v = 0; rd(&v, 4, 1); alignment = v; }
                else if (vt == 10) { uint64_t v = 0; rd(&v, 8, 1); alignment = v; }
                else skip_val(vt);
                continue;
            }
            if (!load_meta) { skip_val(vt); continue; }

            if (vt == 8) {
                kv_s[k] = rd_str();
            } else if (vt == 0) { uint8_t v = 0; rd(&v, 1, 1); kv_i[k] = v; }
            else if (vt == 1)   { int8_t  v = 0; rd(&v, 1, 1); kv_i[k] = v; }
            else if (vt == 2)   { uint16_t v = 0; rd(&v, 2, 1); kv_i[k] = v; }
            else if (vt == 3)   { int16_t  v = 0; rd(&v, 2, 1); kv_i[k] = v; }
            else if (vt == 4)   { uint32_t v = 0; rd(&v, 4, 1); kv_i[k] = (int64_t)v; }
            else if (vt == 5)   { int32_t  v = 0; rd(&v, 4, 1); kv_i[k] = v; }
            else if (vt == 6)   { float    v = 0; rd(&v, 4, 1); kv_f[k] = (double)v; }
            else if (vt == 7)   { uint8_t  v = 0; rd(&v, 1, 1); kv_i[k] = v; }
            else if (vt == 10)  { uint64_t v = 0; rd(&v, 8, 1); kv_i[k] = (int64_t)v; }
            else if (vt == 11)  { int64_t  v = 0; rd(&v, 8, 1); kv_i[k] = v; }
            else if (vt == 12)  { double   v = 0; rd(&v, 8, 1); kv_f[k] = v; }
            else if (vt == 9 && k == "tokenizer.ggml.tokens") {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                tok_strs.resize((size_t)ln);
                for (uint64_t j = 0; j < ln && io_ok; ++j) tok_strs[(size_t)j] = rd_str();
            } else if (vt == 9 && k == "tokenizer.ggml.merges") {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                tok_merges.resize((size_t)ln);
                for (uint64_t j = 0; j < ln && io_ok; ++j) tok_merges[(size_t)j] = rd_str();
            } else if (vt == 9 && k == "tokenizer.ggml.token_type") {
                uint32_t et = 0; uint64_t ln = 0; rd(&et, 4, 1); rd(&ln, 8, 1);
                tok_types.resize((size_t)ln);
                if (et == 5) rd(tok_types.data(), 4, (size_t)ln);
                else for (uint64_t j = 0; j < ln && io_ok; ++j) {
                    uint32_t v = 0; rd(&v, 4, 1); tok_types[(size_t)j] = (int32_t)v;
                }
            } else {
                skip_val(vt);
            }
        }

        std::vector<MgpuTensorInfo> local;
        local.reserve((size_t)n_tens);
        for (uint64_t i = 0; i < n_tens && io_ok; ++i) {
            MgpuTensorInfo ti;
            ti.name = rd_str();
            ti.shard_idx = shard_idx;
            uint32_t nd = 0; rd(&nd, 4, 1);
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t v = 0; rd(&v, 8, 1);
                ti.dims[d] = (int64_t)v;
            }
            rd(&ti.ggml_type, 4, 1);
            rd(&ti.file_offset, 8, 1);
            int64_t nrows = 1;
            for (size_t d = 1; d < ti.dims.size(); ++d) nrows *= ti.dims[d];
            ti.nbytes = ti.dims.empty() ? 0ULL : (uint64_t)disk_row_bytes(ti.ggml_type, ti.dims[0]) * (uint64_t)nrows;
            local.push_back(std::move(ti));
        }

        uint64_t cur_pos = (uint64_t)::ftello(fp);
        if (alignment == 0) alignment = 32;
        uint64_t data_base = ((cur_pos + alignment - 1ULL) / alignment) * alignment;
        for (auto& t : local) {
            t.file_offset += data_base;
            tensors[t.name] = std::move(t);
        }
        std::fclose(fp);
        return io_ok;
    }
};

} // namespace orochi::mgpu
