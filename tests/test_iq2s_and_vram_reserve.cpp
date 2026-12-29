// test_iq2s_and_vram_reserve.cpp — Standalone unit tests for:
//   1. Dense GGUF IQ2_S (GGML_TYPE_IQ2_S = 22) metadata & exact dequantization math (Issue #5)
//   2. --vram-reserve <GiB> / OROCHI_VRAM_RESERVE_GB clamping & Windows WDDM default pad (Issue #5)
//   3. 202k-vocab GPU LM head guard (>= 180K) & 4-bit S4 headroom planner (Issue #7)
//   4. OROCHI_VERSION == "0.3.7" (Issue #7)
//
// Compile & run with ASan + UBSan:
//   clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc \
//       tests/test_iq2s_and_vram_reserve.cpp -o /tmp/test_iq2s_and_vram_reserve && /tmp/test_iq2s_and_vram_reserve

#include "cli_dispatch.hpp"
#include "engine/vram_budget.hpp"
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "gguf_jit.hpp"
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                                    \
    do {                                                                                         \
        const float _va = (a);                                                                   \
        const float _vb = (b);                                                                   \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::fabs(_va - _vb) > (eps)) {        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%.7g) != %s (%.7g) within %.2g\n",           \
                         __FILE__, __LINE__, #a, (double)_va, #b, (double)_vb, (double)(eps));   \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

// Independent reference implementation of llama.cpp's dequantize_row_iq2_s (ggml-quants.c)
void ref_dequant_iq2_s(const uint8_t* src, int K, float* dst) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + static_cast<size_t>(b) * 82u;
        uint16_t d16 = 0;
        std::memcpy(&d16, bp, 2);
        const float d = orochi::fp16_to_f32(d16);
        const uint8_t* qs = bp + 2;
        const uint8_t* signs = bp + 34;
        const uint8_t* qh = bp + 66;
        const uint8_t* scales = bp + 74;
        float* y = dst + static_cast<size_t>(b) * 256u;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t ls1 = static_cast<uint8_t>(1u + 2u * (scales[ib32] & 0x0Fu));
            const uint8_t ls2 = static_cast<uint8_t>(1u + 2u * (scales[ib32] >> 4));
            const float db[2] = {d * 0.125f * static_cast<float>(ls1),
                                 d * 0.125f * static_cast<float>(ls2)};
            for (int l = 0; l < 4; ++l) {
                const uint32_t gidx =
                    static_cast<uint32_t>(qs[l]) |
                    ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                const uint64_t word = orochi::dsv41::iq2s_grid[gidx];
                const float dl = db[l / 2];
                for (int j = 0; j < 8; ++j) {
                    const uint8_t grid_byte = static_cast<uint8_t>((word >> (8 * j)) & 0xFFu);
                    const float sign = (signs[l] & (1u << j)) ? -1.0f : 1.0f;
                    y[j] = dl * static_cast<float>(grid_byte) * sign;
                }
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

void test_iq2_s_metadata() {
    using namespace orochi::gguf;
    CHECK(GGML_IQ2_S == 22u);
    CHECK(std::strcmp(ggml_type_name(22u), "IQ2_S") == 0);
    CHECK(ggml_block_size(22u) == 256);
    CHECK(ggml_type_bytes(22u) == 82u);
    CHECK(ggml_type_size(22u) == 82u);
    CHECK(ggml_row_bytes(22u, 256) == 82u);
    CHECK(ggml_row_bytes(22u, 512) == 164u);
    CHECK(ggml_row_bytes(22u, 4096) == 1312u);
}

void test_iq2_s_known_uniform_block() {
    using namespace orochi::gguf;
    // Construct 1 exact 82-byte IQ2_S block:
    // d = 1.0 (fp16 0x3C00), qs = 0, signs = 0, qh = 0, scales = 0
    // iq2s_grid[0] = 0x0808080808080808 -> every grid byte = 8
    // db = 1.0 * 0.125 * (1 + 2*0) = 0.125 -> every weight = 0.125 * 8 = 1.0f
    uint8_t blk[82]{};
    const uint16_t d_one = 0x3C00u; // 1.0 in IEEE 754 binary16
    std::memcpy(blk, &d_one, 2);

    std::vector<float> out(256, -999.0f);
    CHECK(dequant_ggml_row(blk, GGML_IQ2_S, 256, out.data()));
    for (int i = 0; i < 256; ++i) {
        CHECK_NEAR(out[static_cast<size_t>(i)], 1.0f, 1e-6f);
    }

    // Flip all sign bits -> every weight must become -1.0f
    std::memset(blk + 34, 0xFF, 32);
    CHECK(dequant_ggml_row(blk, GGML_IQ2_S, 256, out.data()));
    for (int i = 0; i < 256; ++i) {
        CHECK_NEAR(out[static_cast<size_t>(i)], -1.0f, 1e-6f);
    }
}

void test_iq2_s_grid_scales_qh_signs() {
    using namespace orochi::gguf;
    // Craft a rich block exercising:
    //  - non-trivial fp16 d = 0.5 (0x3800)
    //  - distinct low/high nibble scales (0x53 -> ls1 = 7, ls2 = 11)
    //  - qh exercising all 4 2-bit slots (0b11_10_01_00 = 0xE4 -> high bits 0, 1, 2, 3)
    //  - qs = 1 (iq2s_grid[1] = 0x080808080808082b -> byte 0 = 43, bytes 1..7 = 8)
    //  - alternating sign patterns
    uint8_t blk[82]{};
    const uint16_t d_half = 0x3800u; // 0.5 in fp16
    std::memcpy(blk, &d_half, 2);
    for (int i = 0; i < 32; ++i) {
        blk[2 + i] = static_cast<uint8_t>((i * 7 + 1) & 0xFF);
        blk[34 + i] = static_cast<uint8_t>((i & 1) ? 0xAAu : 0x55u);
    }
    for (int ib = 0; ib < 8; ++ib) {
        blk[66 + ib] = static_cast<uint8_t>(0xE4u ^ (ib * 0x11u));
        blk[74 + ib] = static_cast<uint8_t>(0x53u ^ (ib * 0x12u));
    }

    std::vector<float> got(256, 0.0f);
    std::vector<float> ref(256, 0.0f);
    CHECK(dequant_ggml_row(blk, GGML_IQ2_S, 256, got.data()));
    ref_dequant_iq2_s(blk, 256, ref.data());
    for (int i = 0; i < 256; ++i) {
        CHECK_NEAR(got[static_cast<size_t>(i)], ref[static_cast<size_t>(i)], 1e-6f);
    }

    // Spot-check exact element 0 of ib=0, l=0:
    // qs[0] = 1, qh[0] = 0xE4 -> (0xE4 << 8) & 0x300 = 0x000 -> gidx = 1 -> byte 0 = 43
    // scales[0] = 0x53 -> low nibble 3 -> ls1 = 7 -> db0 = 0.5 * 0.125 * 7 = 0.4375
    // signs[0] = 0x55 -> bit 0 set -> negative -> -0.4375 * 43 = -18.8125f
    CHECK_NEAR(got[0], -18.8125f, 1e-6f);
    // Element 1 of ib=0, l=0: grid byte 1 = 8, signs[0] bit 1 clear -> +0.4375 * 8 = +3.5f
    CHECK_NEAR(got[1], 3.5f, 1e-6f);
}

void test_iq2_s_all_1024_grid_entries_and_multiblock() {
    using namespace orochi::gguf;
    // 32 blocks * 32 grid lookups/block = 1024 lookups -> hits EVERY iq2s_grid[0..1023] entry!
    constexpr int NB = 32;
    constexpr int K = NB * 256;
    std::vector<uint8_t> raw(static_cast<size_t>(NB) * 82u, 0);

    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };

    // Valid finite fp16 scale candidates (positive and negative)
    const uint16_t fp16_scales[8] = {
        0x3C00u, //  1.0
        0xBC00u, // -1.0
        0x3800u, //  0.5
        0x3400u, //  0.25
        0x4000u, //  2.0
        0x2E66u, // ~0.1
        0x3555u, // ~0.333
        0xB666u  // ~-0.4
    };

    int gcursor = 0;
    for (int b = 0; b < NB; ++b) {
        uint8_t* bp = raw.data() + static_cast<size_t>(b) * 82u;
        const uint16_t d16 = fp16_scales[b & 7];
        std::memcpy(bp, &d16, 2);
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t qh_byte = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t gidx = static_cast<uint32_t>(gcursor++ & 1023);
                bp[2 + ib * 4 + l] = static_cast<uint8_t>(gidx & 0xFFu);
                const uint8_t hi2 = static_cast<uint8_t>((gidx >> 8) & 0x03u);
                qh_byte |= static_cast<uint8_t>(hi2 << (2 * l));
                bp[34 + ib * 4 + l] = static_cast<uint8_t>(next_u32() & 0xFFu);
            }
            bp[66 + ib] = qh_byte;
            bp[74 + ib] = static_cast<uint8_t>(next_u32() & 0xFFu);
        }
    }

    std::vector<float> got(static_cast<size_t>(K), 0.0f);
    std::vector<float> ref(static_cast<size_t>(K), 0.0f);
    CHECK(dequant_ggml_row(raw.data(), GGML_IQ2_S, K, got.data()));
    ref_dequant_iq2_s(raw.data(), K, ref.data());

    for (int i = 0; i < K; ++i) {
        CHECK(std::isfinite(got[static_cast<size_t>(i)]));
        CHECK_NEAR(got[static_cast<size_t>(i)], ref[static_cast<size_t>(i)], 1e-6f);
    }

    // Invalid K (not multiple of 256 or negative) must fail cleanly
    float tiny[8]{};
    CHECK(!dequant_ggml_row(raw.data(), GGML_IQ2_S, 128, tiny));
    CHECK(!dequant_ggml_row(raw.data(), GGML_IQ2_S, -256, tiny));
}

void test_vram_reserve_and_wddm_pad() {
    using namespace orochi;
    constexpr uint64_t kGiB = 1073741824ULL;
    constexpr uint64_t kMiB = 1048576ULL;

    // Decimal reserve subtraction on 8 GiB card
    const uint64_t v8 = 8ULL * kGiB;
    const uint64_t r12 = static_cast<uint64_t>(1.2 * static_cast<double>(kGiB));
    const uint64_t r15 = static_cast<uint64_t>(1.5 * static_cast<double>(kGiB));
    const uint64_t r08 = static_cast<uint64_t>(0.8 * static_cast<double>(kGiB));
    CHECK(apply_vram_reserve_bytes(v8, r12) == v8 - r12);
    CHECK(apply_vram_reserve_bytes(v8, r15) == v8 - r15);
    CHECK(apply_vram_reserve_bytes(v8, r08) == v8 - r08);
    CHECK(apply_vram_reserve_bytes(v8, 0ULL) == v8);

    // Underflow protection (huge reserve clamps safely to 512 MiB floor)
    CHECK(apply_vram_reserve_bytes(v8, 99ULL * kGiB) == 512ULL * kMiB);
    CHECK(apply_vram_reserve_bytes(v8, v8 - 128ULL * kMiB) == 512ULL * kMiB);
    CHECK(apply_vram_reserve_bytes(256ULL * kMiB, 1ULL * kGiB) == 256ULL * kMiB);

    // Env var resolution & CLI precedence
#ifndef _WIN32
    ::unsetenv("OROCHI_VRAM_RESERVE_GB");
    CHECK(resolve_vram_reserve_gb(0.0) == 0.0);
    CHECK(resolve_vram_reserve_gb(1.25) == 1.25);
    CHECK(resolve_vram_reserve_gb(-2.0) == 0.0);
    CHECK(resolve_vram_reserve_gb(std::numeric_limits<double>::quiet_NaN()) == 0.0);

    ::setenv("OROCHI_VRAM_RESERVE_GB", "1.4", 1);
    CHECK(std::fabs(resolve_vram_reserve_gb(0.0) - 1.4) < 1e-9);
    CHECK(std::fabs(resolve_vram_reserve_gb(0.8) - 0.8) < 1e-9); // CLI overrides env

    ::setenv("OROCHI_VRAM_RESERVE_GB", "not-a-number", 1);
    CHECK(resolve_vram_reserve_gb(0.0) == 0.0);
    ::unsetenv("OROCHI_VRAM_RESERVE_GB");
#endif

    // Windows WDDM default safety pad on <= 10 GiB GPUs
    CHECK(default_vram_pad_mb(8ULL * kGiB, false, true) == 640ULL);  // Windows 8 GB, no --vram-reserve
    CHECK(default_vram_pad_mb(8ULL * kGiB, true,  true) == 480ULL);  // Windows 8 GB, explicit --vram-reserve
    CHECK(default_vram_pad_mb(8ULL * kGiB, false, false) == 480ULL); // Linux 8 GB
    CHECK(default_vram_pad_mb(16ULL * kGiB, false, true) == 380ULL); // Windows 16 GB
    CHECK(default_vram_pad_mb(16ULL * kGiB, false, false) == 380ULL);

    CHECK(default_base_reserve_mb(8ULL * kGiB, false, true) == 500ULL);
    CHECK(default_base_reserve_mb(8ULL * kGiB, true,  true) == 340ULL);
    CHECK(default_base_reserve_mb(8ULL * kGiB, false, false) == 340ULL);
    CHECK(default_base_reserve_mb(16ULL * kGiB, false, true) == 340ULL);
}

void test_large_vocab_lm_guard_and_version() {
    using namespace orochi;
    // Version macro check
    CHECK(std::strcmp(OROCHI_VERSION, "0.3.7") == 0);

    // 202k Glimmer & 256k Gemma3 trigger guard unless OROCHI_FORCE_LM_S2=1
    CHECK(is_large_vocab_lm_guard(202048, false));
    CHECK(is_large_vocab_lm_guard(256000, false));
    CHECK(is_large_vocab_lm_guard(180000, false));
    CHECK(!is_large_vocab_lm_guard(202048, true));

    // Standard <= 152K vocabs (Qwen2.5-14B = 152064, DeepSeek-R1-8B = 151936, Llama3 = 128256) unaffected!
    CHECK(!is_large_vocab_lm_guard(152064, false));
    CHECK(!is_large_vocab_lm_guard(151936, false));
    CHECK(!is_large_vocab_lm_guard(128256, false));

    // 4-bit S4 LM reservation headroom consistency across 8 GB (Linux/Windows) and 16 GB pads
    constexpr uint64_t kMiB = 1048576ULL;
    const uint64_t lm_s4_202k = 426725376ULL; // V=202048, H=4096
    for (uint64_t pad_mb : {380ULL, 480ULL, 640ULL}) {
        const uint64_t res = calc_lm_s4_reserve_bytes(lm_s4_202k, pad_mb);
        const uint64_t extra_b = res - lm_s4_202k;
        // Simulated post-slab free headroom = pad_mb + extra - 60 MiB scratch >= 420 MiB upload threshold
        CHECK((pad_mb * kMiB + extra_b) >= (480ULL * kMiB));
    }
}

} // namespace

int main() {
    test_iq2_s_metadata();
    test_iq2_s_known_uniform_block();
    test_iq2_s_grid_scales_qh_signs();
    test_iq2_s_all_1024_grid_entries_and_multiblock();
    test_vram_reserve_and_wddm_pad();
    test_large_vocab_lm_guard_and_version();

    if (g_failures == 0) {
        std::printf("[PASS] test_iq2s_and_vram_reserve: all checks passed (IQ2_S, --vram-reserve, WDDM pad, >=180K LM guard, v%s)\n",
                    OROCHI_VERSION);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_iq2s_and_vram_reserve: %d check(s) failed\n", g_failures);
    return 1;
}
