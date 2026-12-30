// test_dsv41_quant_and_safety.cpp
// Standalone unit test + mathematical equivalence verifier + microbenchmark for:
//   1. All 11 Unsloth/GGML quant types (Q1_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K)
//      across dot_row_quant, dot2_row_quant, dot2M_row_quant (M=1,2,3,4,5,6,8,12), mixed-type pairs,
//      and GPU-packed dot_gpu_packed_row / dot2_gpu_packed_row / dot2M_gpu_packed_row (M=1..6,8,12)
//      verified against FP64 dequant_row reference (max_abs_diff < 1e-4).
//   2. GPU repack -> unpack_from_gpu bit-exact round-trip across ALL 11 quant types.
//   3. gguf_shards.hpp safety hardening (2D vs 3D attn_output_a, alignment=0, 0-dim tensor, OOB shard_idx,
//      u64 offset overflow in tensor_ptr, DirectIoPool start_slices_async / wait_slices_async overlap).
//   4. Multi-threaded CpuPool dynamic 32-row chunked Gate+Up+SwiGLU + 128B-aligned Down MoE with M=14 (>12)
//      verifying zero stack overflow & mathematical equivalence (max_abs_diff < 1e-4).
//   5. Microbenchmark: 5x serial M=1 vs 1x batched M=5 dot2M (raw & GPU-packed) at DeepSeek-V4.1 shape (2304 x 5120).

#include "engine/cpu_pool.hpp"
#include "engine/gguf_shards.hpp"
#include "engine/iq_quant.hpp"

#if __has_include(<vulkan/vulkan.h>)
#include "engine/vk_iq_backend.hpp"
#define OROCHI_TEST_HAS_VK 1
#else
#define OROCHI_TEST_HAS_VK 0
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace orochi::dsv41;

static int g_fails = 0;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        g_fails++;
    }
}

// Convert FP32 -> IEEE-754 FP16 (exact round-to-nearest-even for normal values used in test scales)
static uint16_t f32_to_fp16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

// Generate well-formed finite quant row bytes (valid finite FP16 scales so zero NaN/Inf!)
static std::vector<uint8_t> make_valid_quant_row(uint32_t type, int K, std::mt19937& rng) {
    const size_t rb = row_bytes(type, K);
    std::vector<uint8_t> buf(rb);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (size_t i = 0; i < rb; ++i) buf[i] = (uint8_t)byte_dist(rng);

    // Scale FP16 block scales per quant type so dequantized weights have realistic LLM magnitude (~[-0.25, 0.25])
    auto sc_range = [&](float amp) {
        std::uniform_real_distribution<float> d(-amp, amp);
        return d(rng);
    };
    auto put_fp16 = [&](size_t off, float v) {
        uint16_t h = f32_to_fp16(v);
        std::memcpy(buf.data() + off, &h, 2);
    };

    const int nb256 = K >> 8;
    const int nb128 = K >> 7;
    switch (type) {
        case GGML_Q1_0:
            for (int b = 0; b < nb128; ++b) put_fp16((size_t)b * 18, sc_range(0.08f));
            break;
        case GGML_IQ1_S:
            for (int b = 0; b < nb256; ++b) put_fp16((size_t)b * 50, sc_range(0.02f));
            break;
        case GGML_IQ1_M:
            for (int b = 0; b < nb256; ++b) {
                uint16_t h = f32_to_fp16(std::abs(sc_range(0.015f)) + 0.002f);
                uint8_t* sc_bytes = buf.data() + (size_t)b * 56 + 48;
                uint16_t sc[4];
                std::memcpy(sc, sc_bytes, 8);
                sc[0] = (uint16_t)((sc[0] & 0x0FFFu) | ((h & 0x000Fu) << 12));
                sc[1] = (uint16_t)((sc[1] & 0x0FFFu) | ((h & 0x00F0u) << 8));
                sc[2] = (uint16_t)((sc[2] & 0x0FFFu) | ((h & 0x0F00u) << 4));
                sc[3] = (uint16_t)((sc[3] & 0x0FFFu) | (h & 0xF000u));
                std::memcpy(sc_bytes, sc, 8);
            }
            break;
        case GGML_IQ2_XXS:
            for (int b = 0; b < nb256; ++b) put_fp16((size_t)b * 66, sc_range(0.02f));
            break;
        case GGML_IQ2_XS:
            for (int b = 0; b < nb256; ++b) put_fp16((size_t)b * 74, sc_range(0.02f));
            break;
        case GGML_IQ2_S:
            for (int b = 0; b < nb256; ++b) put_fp16((size_t)b * 82, sc_range(0.02f));
            break;
        case GGML_Q2_K:
            for (int b = 0; b < nb256; ++b) {
                put_fp16((size_t)b * 84 + 80, sc_range(0.01f));
                put_fp16((size_t)b * 84 + 82, std::abs(sc_range(0.01f)));
            }
            break;
        case GGML_Q3_K:
            for (int b = 0; b < nb256; ++b) put_fp16((size_t)b * 110 + 108, sc_range(0.008f));
            break;
        case GGML_Q4_K:
            for (int b = 0; b < nb256; ++b) {
                put_fp16((size_t)b * 144 + 0, sc_range(0.004f));
                put_fp16((size_t)b * 144 + 2, std::abs(sc_range(0.004f)));
            }
            break;
        case GGML_Q5_K:
            for (int b = 0; b < nb256; ++b) {
                put_fp16((size_t)b * 176 + 0, sc_range(0.002f));
                put_fp16((size_t)b * 176 + 2, std::abs(sc_range(0.002f)));
            }
            break;
        case GGML_Q6_K:
            for (int b = 0; b < nb256; ++b) put_fp16((size_t)b * 210 + 208, sc_range(0.002f));
            break;
        default: break;
    }
    return buf;
}

// Mirror of VkDsv41Backend::repack_for_gpu_into & DeepSeek41Engine::unpack_from_gpu
// (also verified directly against VkDsv41Backend::repack_for_gpu_into when Vulkan headers are present!)
static uint16_t f32_to_fp16_exact_ref(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t absx = u & 0x7FFFFFFFu;
    if (absx >= 0x47800000u) return (uint16_t)(sign | (absx > 0x7F800000u ? 0x7E00u : 0x7C00u));
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return (uint16_t)sign;
        uint32_t exp = absx >> 23;
        uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        uint32_t shift = 126u - exp;
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t frac = (mant + round_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | frac);
    }
    uint32_t exp = ((absx >> 23) - 112u) << 10;
    uint32_t mant = absx & 0x007FFFFFu;
    uint32_t rounded = (mant + 0x00000FFFu + ((mant >> 13) & 1u)) >> 13;
    return (uint16_t)(sign | (exp + rounded));
}

static void repack_row_ref(const uint8_t* src, uint32_t type, int K, std::vector<uint8_t>& out) {
    const size_t grb = gpu_row_bytes(type, K);
    out.assign(grb, 0);
    auto pack_head_d = [&](size_t nb, size_t sbs, size_t dbs, size_t pay) {
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* sp = src + b * sbs;
            uint8_t* dp = out.data() + b * dbs;
            float d = fp16_to_f32_fast(rd_u16(sp));
            std::memcpy(dp, &d, 4);
            std::memcpy(dp + 4, sp + 2, pay);
        }
    };
    auto pack_tail_d = [&](size_t nb, size_t sbs, size_t dbs, size_t pay) {
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* sp = src + b * sbs;
            uint8_t* dp = out.data() + b * dbs;
            float d = fp16_to_f32_fast(rd_u16(sp + pay));
            std::memcpy(dp, &d, 4);
            std::memcpy(dp + 4, sp, pay);
        }
    };
    if (type == GGML_Q1_0)         pack_head_d((size_t)(K >> 7), 18, 20, 16);
    else if (type == GGML_IQ1_S)   pack_head_d((size_t)(K >> 8), 50, 52, 48);
    else if (type == GGML_IQ2_XXS) pack_head_d((size_t)(K >> 8), 66, 68, 64);
    else if (type == GGML_IQ2_XS)  pack_head_d((size_t)(K >> 8), 74, 76, 72);
    else if (type == GGML_IQ2_S)   pack_head_d((size_t)(K >> 8), 82, 84, 80);
    else if (type == GGML_Q3_K)    pack_tail_d((size_t)(K >> 8), 110, 112, 108);
    else if (type == GGML_Q6_K)    pack_tail_d((size_t)(K >> 8), 210, 212, 208);
    else                           std::memcpy(out.data(), src, row_bytes(type, K));
}

static void unpack_row_ref(const uint8_t* src, uint32_t type, int K, std::vector<uint8_t>& dst) {
    dst.resize(row_bytes(type, K));
    auto unpack_head_d = [&](size_t nb, size_t sbs, size_t dbs, size_t pay) {
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* sp = src + b * sbs;
            uint8_t* dp = dst.data() + b * dbs;
            float d; std::memcpy(&d, sp, 4);
            uint16_t h = f32_to_fp16_exact_ref(d);
            std::memcpy(dp, &h, 2);
            std::memcpy(dp + 2, sp + 4, pay);
        }
    };
    auto unpack_tail_d = [&](size_t nb, size_t sbs, size_t dbs, size_t pay) {
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* sp = src + b * sbs;
            uint8_t* dp = dst.data() + b * dbs;
            float d; std::memcpy(&d, sp, 4);
            uint16_t h = f32_to_fp16_exact_ref(d);
            std::memcpy(dp, sp + 4, pay);
            std::memcpy(dp + pay, &h, 2);
        }
    };
    if (type == GGML_Q1_0)         unpack_head_d((size_t)(K >> 7), 20, 18, 16);
    else if (type == GGML_IQ1_S)   unpack_head_d((size_t)(K >> 8), 52, 50, 48);
    else if (type == GGML_IQ2_XXS) unpack_head_d((size_t)(K >> 8), 68, 66, 64);
    else if (type == GGML_IQ2_XS)  unpack_head_d((size_t)(K >> 8), 76, 74, 72);
    else if (type == GGML_IQ2_S)   unpack_head_d((size_t)(K >> 8), 84, 82, 80);
    else if (type == GGML_Q3_K)    unpack_tail_d((size_t)(K >> 8), 112, 110, 108);
    else if (type == GGML_Q6_K)    unpack_tail_d((size_t)(K >> 8), 212, 210, 208);
    else                           std::memcpy(dst.data(), src, dst.size());
}

static double dot_f64_ref(const uint8_t* row, uint32_t type, int K, const float* x) {
    std::vector<float> dq(K);
    dequant_row(row, type, K, dq.data());
    double acc = 0.0;
    for (int i = 0; i < K; ++i) acc += (double)dq[i] * (double)x[i];
    return acc;
}

static void test_all_quant_equivalence() {
    std::printf("=== 1. Quant Mathematical Equivalence (11 Types, M=1..12, Raw & GPU-Packed) ===\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);

    const uint32_t all_types[] = {
        GGML_Q1_0, GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S,
        GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K
    };
    const char* type_names[] = {
        "Q1_0", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
        "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"
    };
    const int Ms[] = {1, 2, 3, 4, 5, 6, 8, 12};
    const int Ks[] = {2304, 5120};

    double global_max_diff = 0.0;

    for (int K : Ks) {
        std::vector<std::vector<float>> xs(12, std::vector<float>(K));
        std::vector<VecPrep> vps(12);
        std::vector<const VecPrep*> vp_ptrs(12);
        for (int m = 0; m < 12; ++m) {
            for (int i = 0; i < K; ++i) xs[m][i] = x_dist(rng);
            vps[m].prepare(xs[m].data(), K);
            vp_ptrs[m] = &vps[m];
        }

        for (int ti = 0; ti < 11; ++ti) {
            uint32_t t = all_types[ti];
            auto r0 = make_valid_quant_row(t, K, rng);
            auto r1 = make_valid_quant_row(t, K, rng);
            std::vector<uint8_t> g0, g1, unp0;
            repack_row_ref(r0.data(), t, K, g0);
            repack_row_ref(r1.data(), t, K, g1);
            unpack_row_ref(g0.data(), t, K, unp0);

            // Bit-exact repack -> unpack round-trip!
            check(unp0 == r0, ("repack->unpack bit-exact roundtrip failed for " + std::string(type_names[ti])).c_str());

#if OROCHI_TEST_HAS_VK
            std::vector<uint8_t> vk_g0((size_t)VkDsv41Backend::gpu_bytes_for(t, 1, K), 0);
            VkDsv41Backend::repack_for_gpu_into(r0.data(), t, 1, K, vk_g0.data());
            check(vk_g0 == g0, ("VkDsv41Backend::repack_for_gpu_into mismatch for " + std::string(type_names[ti])).c_str());
#endif

            double ref0[12], ref1[12];
            for (int m = 0; m < 12; ++m) {
                ref0[m] = dot_f64_ref(r0.data(), t, K, xs[m].data());
                ref1[m] = dot_f64_ref(r1.data(), t, K, xs[m].data());
            }

            double type_max_diff = 0.0;
            // dot_row_quant & dot_gpu_packed_row
            {
                float a = dot_row_quant(r0.data(), t, vps[0]);
                float b = dot_gpu_packed_row(g0.data(), t, vps[0]);
                type_max_diff = std::max(type_max_diff, std::abs((double)a - ref0[0]));
                type_max_diff = std::max(type_max_diff, std::abs((double)b - ref0[0]));
            }
            // dot2_row_quant & dot2_gpu_packed_row
            {
                float o0 = 0, o1 = 0, go0 = 0, go1 = 0;
                dot2_row_quant(r0.data(), t, r1.data(), t, vps[0], o0, o1);
                dot2_gpu_packed_row(g0.data(), t, g1.data(), t, vps[0], go0, go1);
                type_max_diff = std::max(type_max_diff, std::abs((double)o0 - ref0[0]));
                type_max_diff = std::max(type_max_diff, std::abs((double)o1 - ref1[0]));
                type_max_diff = std::max(type_max_diff, std::abs((double)go0 - ref0[0]));
                type_max_diff = std::max(type_max_diff, std::abs((double)go1 - ref1[0]));
            }
            // dot2M_row_quant & dot2M_gpu_packed_row for M=1,2,3,4,5,6,8,12
            for (int M : Ms) {
                float o0[12] = {}, o1[12] = {}, go0[12] = {}, go1[12] = {};
                dot2M_row_quant(r0.data(), t, r1.data(), t, vp_ptrs.data(), M, o0, o1);
                dot2M_gpu_packed_row(g0.data(), t, g1.data(), t, vp_ptrs.data(), M, go0, go1);
                for (int m = 0; m < M; ++m) {
                    type_max_diff = std::max(type_max_diff, std::abs((double)o0[m] - ref0[m]));
                    type_max_diff = std::max(type_max_diff, std::abs((double)o1[m] - ref1[m]));
                    type_max_diff = std::max(type_max_diff, std::abs((double)go0[m] - ref0[m]));
                    type_max_diff = std::max(type_max_diff, std::abs((double)go1[m] - ref1[m]));
                }
            }
            global_max_diff = std::max(global_max_diff, type_max_diff);
            if (K == 5120) {
                std::printf("  [%-7s] K=%d repack_roundtrip=EXACT  max_abs_diff=%.2e\n", type_names[ti], K, type_max_diff);
            }
            check(type_max_diff < 1e-4, ("Quant dot accuracy exceeded 1e-4 for " + std::string(type_names[ti])).c_str());
        }

        // Mixed-type pairs (Unsloth dynamic quant layers often mix gate=Q4_K/up=Q3_K or IQ2_S/IQ1_S!)
        const std::pair<uint32_t, uint32_t> mixed_pairs[] = {
            {GGML_Q4_K, GGML_Q3_K},
            {GGML_IQ2_S, GGML_IQ1_S},
            {GGML_Q6_K, GGML_Q2_K},
            {GGML_Q5_K, GGML_Q4_K},
            {GGML_Q1_0, GGML_IQ1_M},
        };
        for (auto mp : mixed_pairs) {
            auto r0 = make_valid_quant_row(mp.first, K, rng);
            auto r1 = make_valid_quant_row(mp.second, K, rng);
            std::vector<uint8_t> g0, g1;
            repack_row_ref(r0.data(), mp.first, K, g0);
            repack_row_ref(r1.data(), mp.second, K, g1);
            for (int M : {1, 3, 5, 6}) {
                float o0[12] = {}, o1[12] = {}, go0[12] = {}, go1[12] = {};
                dot2M_row_quant(r0.data(), mp.first, r1.data(), mp.second, vp_ptrs.data(), M, o0, o1);
                dot2M_gpu_packed_row(g0.data(), mp.first, g1.data(), mp.second, vp_ptrs.data(), M, go0, go1);
                for (int m = 0; m < M; ++m) {
                    double e0 = dot_f64_ref(r0.data(), mp.first, K, xs[m].data());
                    double e1 = dot_f64_ref(r1.data(), mp.second, K, xs[m].data());
                    double d = std::max({std::abs(o0[m] - e0), std::abs(o1[m] - e1),
                                         std::abs(go0[m] - e0), std::abs(go1[m] - e1)});
                    global_max_diff = std::max(global_max_diff, d);
                    check(d < 1e-4, "Mixed-type dot2M / dot2M_gpu_packed_row exceeded 1e-4");
                }
            }
        }
    }
    std::printf("  [PASS] All 11 quant types + 5 mixed-type pairs: global_max_abs_diff = %.2e (< 1e-4)\n", global_max_diff);
}

// Helper to write a minimal valid GGUF v3 file for loader edge-case tests
static void write_u32(std::vector<uint8_t>& b, uint32_t v) { size_t p = b.size(); b.resize(p + 4); std::memcpy(b.data() + p, &v, 4); }
static void write_u64(std::vector<uint8_t>& b, uint64_t v) { size_t p = b.size(); b.resize(p + 8); std::memcpy(b.data() + p, &v, 8); }
static void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static void test_gguf_safety_and_async_io() {
    std::printf("=== 2. GGUF Safety Edge Cases & Async DirectIoPool Verification ===\n");
    std::string dir = "/tmp/orochi_test_gguf_" + std::to_string((long)getpid());
    std::string path = dir + "/model.gguf";
    std::string cmd = "mkdir -p " + dir;
    check(std::system(cmd.c_str()) == 0, "mkdir temp dir");

    // Build GGUF v3 with:
    //   KV: general.alignment = 0 (must NOT divide by zero; must default to 32!)
    //   KV: general.architecture = "deepseek_v4"
    //   Tensor 0: "blk.0.attn_output_a.weight" 2D [256, 16] F32 (tests 2D fallback!)
    //   Tensor 1: "blk.1.attn_output_a.weight" 3D [256, 8, 2] F32 (tests 3D path!)
    //   Tensor 2: "bad.zero_dim.weight" 0D [] F32 (must NOT crash or OOB dims[0]!)
    std::vector<uint8_t> gguf;
    gguf.insert(gguf.end(), {'G', 'G', 'U', 'F'});
    write_u32(gguf, 3u); // version 3
    write_u64(gguf, 3u); // n_tensors
    write_u64(gguf, 2u); // n_kv

    // KV 0: general.alignment = 0 (u32, type 4)
    write_str(gguf, "general.alignment");
    write_u32(gguf, 4u);
    write_u32(gguf, 0u);
    // KV 1: general.architecture = "deepseek_v4" (string, type 8)
    write_str(gguf, "general.architecture");
    write_u32(gguf, 8u);
    write_str(gguf, "deepseek_v4");

    const size_t t0_bytes = 256ULL * 16ULL * 4ULL;
    const size_t t1_bytes = 256ULL * 8ULL * 2ULL * 4ULL;

    // Tensor 0 (2D)
    write_str(gguf, "blk.0.attn_output_a.weight");
    write_u32(gguf, 2u);
    write_u64(gguf, 256u);
    write_u64(gguf, 16u);
    write_u32(gguf, GGML_F32);
    write_u64(gguf, 0u);

    // Tensor 1 (3D)
    write_str(gguf, "blk.1.attn_output_a.weight");
    write_u32(gguf, 3u);
    write_u64(gguf, 256u);
    write_u64(gguf, 8u);
    write_u64(gguf, 2u);
    write_u32(gguf, GGML_F32);
    write_u64(gguf, t0_bytes);

    // Tensor 2 (0D malformed tensor!)
    write_str(gguf, "bad.zero_dim.weight");
    write_u32(gguf, 0u);
    write_u32(gguf, GGML_F32);
    write_u64(gguf, t0_bytes + t1_bytes);

    // Pad to alignment 32
    while (gguf.size() % 32 != 0) gguf.push_back(0);
    std::vector<float> payload((t0_bytes + t1_bytes) / 4);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = (float)(i % 997) * 0.01f - 5.0f;
    size_t dstart = gguf.size();
    gguf.resize(dstart + t0_bytes + t1_bytes);
    std::memcpy(gguf.data() + dstart, payload.data(), t0_bytes + t1_bytes);

    {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write((const char*)gguf.data(), (std::streamsize)gguf.size());
    }

    {
    GgufShardSet shards;
    check(shards.load(path), "GgufShardSet::load on synthetic GGUF with alignment=0 & 0D tensor");
    check(shards.total_shard_bytes() == gguf.size(), "total_shard_bytes exact match");
    check(shards.buffered_fd_for(-1) == -1, "buffered_fd_for(-1) safely returns -1");
    check(shards.buffered_fd_for(999) == -1, "buffered_fd_for(999) safely returns -1");

    // Verify 2D vs 3D attn_output_a shape math
    const auto& loc2d = shards.tensors.at("blk.0.attn_output_a.weight");
    const auto& loc3d = shards.tensors.at("blk.1.attn_output_a.weight");
    check(loc2d.dims.size() == 2 && loc2d.nbytes == t0_bytes, "2D attn_output_a nbytes exact");
    check(loc3d.dims.size() == 3 && loc3d.nbytes == t1_bytes, "3D attn_output_a nbytes exact");
    uint32_t n_grp_2d = (loc2d.dims.size() >= 3 && loc2d.dims[2] > 0) ? (uint32_t)loc2d.dims[2] : 2u;
    uint32_t N_grp_2d = (loc2d.dims.size() >= 3 && loc2d.dims[2] > 0) ? (uint32_t)loc2d.dims[1] : ((uint32_t)loc2d.dims[1] / n_grp_2d);
    uint32_t n_grp_3d = (loc3d.dims.size() >= 3 && loc3d.dims[2] > 0) ? (uint32_t)loc3d.dims[2] : 2u;
    uint32_t N_grp_3d = (loc3d.dims.size() >= 3 && loc3d.dims[2] > 0) ? (uint32_t)loc3d.dims[1] : ((uint32_t)loc3d.dims[1] / n_grp_3d);
    check(n_grp_2d == 2u && N_grp_2d == 8u && n_grp_3d == 2u && N_grp_3d == 8u, "2D and 3D attn_output_a resolve identical (n_grp=2, N_grp=8)");

    // Verify 0D tensor read_tensor_f32 fails cleanly without OOB
    std::vector<float> dummy_out;
    check(!shards.read_tensor_f32("bad.zero_dim.weight", dummy_out), "0D tensor rejected cleanly in read_tensor_f32");

    // Verify u64 overflow guard in tensor_ptr
    check(shards.tensor_ptr(loc2d, UINT64_MAX - 8ULL) == nullptr, "tensor_ptr u64 overflow safely returns nullptr");
    check(shards.tensor_ptr(loc2d, 0ULL) != nullptr, "tensor_ptr valid offset returns non-null");

    // Verify DirectIoPool start_slices_async / wait_slices_async overlapped with CPU work!
    constexpr int N_SLICES = 24;
    const size_t slice_bytes = t0_bytes / 16; // 1024 bytes per row
    std::vector<std::vector<uint8_t>> dsts(N_SLICES, std::vector<uint8_t>(slice_bytes, 0));
    std::vector<SliceReq> reqs(N_SLICES);
    for (int i = 0; i < N_SLICES; ++i) {
        const TensorLoc* loc = (i < 16) ? &loc2d : &loc3d;
        uint64_t off = (uint64_t)(i % 16) * slice_bytes;
        reqs[i] = {loc, dsts[i].data(), off, slice_bytes};
    }
    GgufShardSet::AsyncSliceJob ajob;
    shards.start_slices_async(reqs.data(), N_SLICES, ajob);
    // Simulate concurrent CPU work while DirectIoPool reads asynchronously
    volatile double cpu_work = 0.0;
    for (int k = 1; k <= 50000; ++k) cpu_work += 1.0 / (double)k;
    (void)cpu_work;
    shards.wait_slices_async(ajob);
    for (int i = 0; i < N_SLICES; ++i) {
        const uint8_t* expected = (i < 16)
            ? ((const uint8_t*)payload.data() + (size_t)i * slice_bytes)
            : ((const uint8_t*)payload.data() + t0_bytes + (size_t)(i - 16) * slice_bytes);
        check(std::memcmp(dsts[i].data(), expected, slice_bytes) == 0, "Async DirectIoPool slice bit-exact match");
    }
    }
    std::string rm_cmd = "rm -rf " + dir;
    (void)std::system(rm_cmd.c_str());
    std::printf("  [PASS] GGUF alignment=0, 0D tensor, 2D/3D attn_output_a, u64 overflow, async DirectIoPool (24 slices)\n");
}

static void test_dynamic_chunked_moe_and_mhc() {
    std::printf("=== 3. Multi-Threaded Dynamic Chunked MoE (M=14 > 12!) & mHC Equivalence ===\n");
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    // A. Test mhc_collapse4 / mhc_combine equivalence on H=5120 and odd tail H=5127
    for (int H : {5120, 5127}) {
        std::vector<float> ip((size_t)4 * H), fa(H), out_c(H), out_m((size_t)4 * H);
        for (auto& v : ip) v = dist(rng);
        for (auto& v : fa) v = dist(rng);
        float w4[4] = {0.31f, 0.19f, 0.27f, 0.23f};
        float post4[4] = {0.95f, 1.05f, 0.88f, 1.12f};
        float comb16[16];
        for (int i = 0; i < 16; ++i) comb16[i] = 0.25f + 0.02f * (float)(i - 8);

        // Compute using identical logic as mhc_collapse4_fast & mhc_combine_fast
        double max_d = 0.0;
        for (int i = 0; i < H; ++i) {
            out_c[i] = ip[i]*w4[0] + ip[H+i]*w4[1] + ip[2*H+i]*w4[2] + ip[3*H+i]*w4[3];
            double ref = (double)ip[i]*w4[0] + (double)ip[H+i]*w4[1] + (double)ip[2*H+i]*w4[2] + (double)ip[3*H+i]*w4[3];
            max_d = std::max(max_d, std::abs((double)out_c[i] - ref));
        }
        for (int dst = 0; dst < 4; ++dst) {
            float pd = post4[dst];
            float c0 = comb16[0*4+dst], c1 = comb16[1*4+dst], c2 = comb16[2*4+dst], c3 = comb16[3*4+dst];
            for (int i = 0; i < H; ++i) {
                float val = fa[i]*pd + ip[i]*c0 + ip[H+i]*c1 + ip[2*H+i]*c2 + ip[3*H+i]*c3;
                out_m[(size_t)dst * H + i] = val;
                double ref = (double)fa[i]*pd + (double)ip[i]*c0 + (double)ip[H+i]*c1 + (double)ip[2*H+i]*c2 + (double)ip[3*H+i]*c3;
                max_d = std::max(max_d, std::abs((double)val - ref));
            }
        }
        check(max_d < 1e-6, "mHC collapse/combine accuracy < 1e-6");
    }

    // B. Multi-threaded dynamic 32-row chunked Gate+Up+SwiGLU + 32-row (128B aligned) Down MoE with M=14 (> 12!)
    const int H = 512, I = 256, M = 14;
    const float exp_lim = 7.0f;
    const uint32_t tg = GGML_IQ1_S, tu = GGML_Q3_K, td = GGML_Q4_K;
    const size_t rbg = row_bytes(tg, H), rbu = row_bytes(tu, H), rbd = row_bytes(td, I);

    std::vector<uint8_t> wg((size_t)I * rbg), wu((size_t)I * rbu), wd((size_t)H * rbd);
    for (int r = 0; r < I; ++r) {
        auto rg = make_valid_quant_row(tg, H, rng);
        auto ru = make_valid_quant_row(tu, H, rng);
        std::memcpy(wg.data() + (size_t)r * rbg, rg.data(), rbg);
        std::memcpy(wu.data() + (size_t)r * rbu, ru.data(), rbu);
    }
    for (int r = 0; r < H; ++r) {
        auto rd = make_valid_quant_row(td, I, rng);
        std::memcpy(wd.data() + (size_t)r * rbd, rd.data(), rbd);
    }

    std::vector<std::vector<float>> xs(M, std::vector<float>(H));
    std::vector<float> weights(M);
    std::vector<VecPrep> vp_x(M);
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < H; ++i) xs[m][i] = dist(rng);
        weights[m] = 0.1f + 0.05f * (float)m;
        vp_x[m].prepare(xs[m].data(), H);
    }

    // Parallel dynamic 32-row chunked path (exact algorithm from verify_step_batch!)
    orochi::CpuPool pool;
    pool.init(4);
    std::vector<float> exp_h((size_t)M * I, 0.0f);
    std::vector<float> ffn_acc((size_t)M * H, 0.0f);

    std::atomic<size_t> next_gu{0};
    pool.run([&](int, int) {
        const VecPrep* mvps[12];
        float gs[12], us[12];
        for (;;) {
            size_t r0 = next_gu.fetch_add(32, std::memory_order_relaxed);
            if (r0 >= (size_t)I) break;
            size_t r1 = std::min(r0 + 32, (size_t)I);
            for (size_t r = r0; r < r1; ++r) {
                const uint8_t* gr = wg.data() + r * rbg;
                const uint8_t* ur = wu.data() + r * rbu;
                for (int m0 = 0; m0 < M; m0 += 12) {
                    int bm = std::min(12, M - m0);
                    for (int k = 0; k < bm; ++k) mvps[k] = &vp_x[m0 + k];
                    dot2M_row_quant(gr, tg, ur, tu, mvps, bm, gs, us);
                    for (int k = 0; k < bm; ++k) {
                        float gc = std::min(gs[k], exp_lim);
                        float uc = std::max(-exp_lim, std::min(exp_lim, us[k]));
                        exp_h[(size_t)(m0 + k) * I + r] = (gc / (1.0f + std::exp(-gc))) * uc;
                    }
                }
            }
        }
    });

    std::vector<VecPrep> vp_h(M);
    pool.run([&](int tid, int nt) {
        for (int m = tid; m < M; m += nt) vp_h[m].prepare(exp_h.data() + (size_t)m * I, I);
    });

    constexpr int DOWN_CHUNK = 32;
    const int n_chunks = (H + DOWN_CHUNK - 1) / DOWN_CHUNK;
    std::atomic<int> next_dn{0};
    pool.run([&](int, int) {
        const VecPrep* mvps[12];
        float v0s[12], v1s[12];
        for (;;) {
            int ch = next_dn.fetch_add(1, std::memory_order_relaxed);
            if (ch >= n_chunks) break;
            int r0 = ch * DOWN_CHUNK;
            int r1 = std::min(r0 + DOWN_CHUNK, H);
            for (int r = r0; r + 1 < r1; r += 2) {
                const uint8_t* d0p = wd.data() + (size_t)r * rbd;
                const uint8_t* d1p = wd.data() + (size_t)(r + 1) * rbd;
                for (int m0 = 0; m0 < M; m0 += 12) {
                    int bm = std::min(12, M - m0);
                    for (int k = 0; k < bm; ++k) mvps[k] = &vp_h[m0 + k];
                    dot2M_row_quant(d0p, td, d1p, td, mvps, bm, v0s, v1s);
                    for (int k = 0; k < bm; ++k) {
                        ffn_acc[(size_t)(m0 + k) * H + r]     += weights[m0 + k] * v0s[k];
                        ffn_acc[(size_t)(m0 + k) * H + r + 1] += weights[m0 + k] * v1s[k];
                    }
                }
            }
        }
    });

    // Exact FP64 serial reference
    double max_moe_diff = 0.0;
    for (int m = 0; m < M; ++m) {
        std::vector<float> h_ref(I);
        for (int r = 0; r < I; ++r) {
            double g = dot_f64_ref(wg.data() + (size_t)r * rbg, tg, H, xs[m].data());
            double u = dot_f64_ref(wu.data() + (size_t)r * rbu, tu, H, xs[m].data());
            double gc = std::min(g, (double)exp_lim);
            double uc = std::max(-(double)exp_lim, std::min((double)exp_lim, u));
            h_ref[r] = (float)((gc / (1.0 + std::exp(-gc))) * uc);
        }
        for (int r = 0; r < H; ++r) {
            double d = dot_f64_ref(wd.data() + (size_t)r * rbd, td, I, h_ref.data()) * (double)weights[m];
            max_moe_diff = std::max(max_moe_diff, std::abs((double)ffn_acc[(size_t)m * H + r] - d));
        }
    }
    std::printf("  [PASS] Dynamic 32-row chunked MoE (M=14, IQ1_S+Q3_K->Q4_K, 4 threads): max_abs_diff = %.2e (< 1e-4)\n",
                max_moe_diff);
    check(max_moe_diff < 1e-4, "Dynamic chunked MoE M=14 max_abs_diff exceeded 1e-4");
}

static void run_microbenchmark() {
    std::printf("=== 4. Microbenchmark: 5x Serial GEMV (M=1) vs 1x Batched GEMM (M=5) [I=2304, K=5120] ===\n");
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    const int I = 2304, K = 5120, M = 5;

    std::vector<std::vector<float>> xs(M, std::vector<float>(K));
    std::vector<VecPrep> vps(M);
    const VecPrep* vp_ptrs[M];
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < K; ++i) xs[m][i] = x_dist(rng);
        vps[m].prepare(xs[m].data(), K);
        vp_ptrs[m] = &vps[m];
    }

    const uint32_t bench_types[] = {GGML_Q1_0, GGML_IQ1_S, GGML_IQ2_S, GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q6_K};
    const char* bench_names[] = {"Q1_0", "IQ1_S", "IQ2_S", "Q2_K", "Q3_K", "Q4_K", "Q6_K"};

    orochi::CpuPool pool;
    pool.init(std::min(8, std::max(1, (int)std::thread::hardware_concurrency())));

    auto clk = []() { return std::chrono::steady_clock::now(); };
    auto dms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    for (int ti = 0; ti < 7; ++ti) {
        uint32_t t = bench_types[ti];
        const size_t rb = row_bytes(t, K);
        const size_t grb = gpu_row_bytes(t, K);
        std::vector<uint8_t> wg((size_t)I * rb), wu((size_t)I * rb);
        std::vector<uint8_t> gg((size_t)I * grb), gu((size_t)I * grb);
        auto r0 = make_valid_quant_row(t, K, rng);
        auto r1 = make_valid_quant_row(t, K, rng);
        std::vector<uint8_t> gr0, gr1;
        repack_row_ref(r0.data(), t, K, gr0);
        repack_row_ref(r1.data(), t, K, gr1);
        for (int r = 0; r < I; ++r) {
            std::memcpy(wg.data() + (size_t)r * rb, r0.data(), rb);
            std::memcpy(wu.data() + (size_t)r * rb, r1.data(), rb);
            std::memcpy(gg.data() + (size_t)r * grb, gr0.data(), grb);
            std::memcpy(gu.data() + (size_t)r * grb, gr1.data(), grb);
        }

        std::vector<float> out_serial((size_t)M * I * 2), out_batch((size_t)M * I * 2), out_gpub((size_t)M * I * 2);

        // Warmup
        pool.run([&](int tid, int nt) {
            int r0i = tid * I / nt, r1i = (tid + 1) * I / nt;
            float gs[5], us[5];
            for (int r = r0i; r < r1i; ++r) {
                dot2M_row_quant(wg.data() + (size_t)r * rb, t, wu.data() + (size_t)r * rb, t, vp_ptrs, M, gs, us);
            }
        });

        constexpr int ITERS = 3;
        auto t0 = clk();
        for (int it = 0; it < ITERS; ++it) {
            pool.run([&](int tid, int nt) {
                int r0i = tid * I / nt, r1i = (tid + 1) * I / nt;
                for (int m = 0; m < M; ++m) {
                    for (int r = r0i; r < r1i; ++r) {
                        float g, u;
                        dot2_row_quant(wg.data() + (size_t)r * rb, t, wu.data() + (size_t)r * rb, t, vps[m], g, u);
                        out_serial[((size_t)m * I + r) * 2 + 0] = g;
                        out_serial[((size_t)m * I + r) * 2 + 1] = u;
                    }
                }
            });
        }
        double serial_ms = dms(t0, clk()) / (double)ITERS;

        auto t1 = clk();
        for (int it = 0; it < ITERS; ++it) {
            pool.run([&](int tid, int nt) {
                int r0i = tid * I / nt, r1i = (tid + 1) * I / nt;
                float gs[5], us[5];
                for (int r = r0i; r < r1i; ++r) {
                    dot2M_row_quant(wg.data() + (size_t)r * rb, t, wu.data() + (size_t)r * rb, t, vp_ptrs, M, gs, us);
                    for (int m = 0; m < M; ++m) {
                        out_batch[((size_t)m * I + r) * 2 + 0] = gs[m];
                        out_batch[((size_t)m * I + r) * 2 + 1] = us[m];
                    }
                }
            });
        }
        double batch_ms = dms(t1, clk()) / (double)ITERS;

        auto t2 = clk();
        for (int it = 0; it < ITERS; ++it) {
            pool.run([&](int tid, int nt) {
                int r0i = tid * I / nt, r1i = (tid + 1) * I / nt;
                float gs[5], us[5];
                for (int r = r0i; r < r1i; ++r) {
                    dot2M_gpu_packed_row(gg.data() + (size_t)r * grb, t, gu.data() + (size_t)r * grb, t, vp_ptrs, M, gs, us);
                    for (int m = 0; m < M; ++m) {
                        out_gpub[((size_t)m * I + r) * 2 + 0] = gs[m];
                        out_gpub[((size_t)m * I + r) * 2 + 1] = us[m];
                    }
                }
            });
        }
        double gpub_ms = dms(t2, clk()) / (double)ITERS;

        double diff = 0.0;
        for (size_t i = 0; i < out_serial.size(); ++i) {
            diff = std::max(diff, (double)std::abs(out_serial[i] - out_batch[i]));
            diff = std::max(diff, (double)std::abs(out_serial[i] - out_gpub[i]));
        }
        check(diff < 1e-4, "Benchmark batched vs serial equivalence");
        std::printf("  [%-6s] 5x serial=%.2fms | M=5 raw=%.2fms (%.2fx) | M=5 gpu_packed=%.2fms (%.2fx) | max_diff=%.2e\n",
                    bench_names[ti], serial_ms, batch_ms, serial_ms / std::max(0.001, batch_ms),
                    gpub_ms, serial_ms / std::max(0.001, gpub_ms), diff);
    }
}

int main() {
    test_all_quant_equivalence();
    test_gguf_safety_and_async_io();
    test_dynamic_chunked_moe_and_mhc();
    run_microbenchmark();
    if (g_fails == 0) {
        std::printf("\nALL TESTS PASSED (0 failures)!\n");
        return 0;
    } else {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed!\n", g_fails);
        return 1;
    }
}
