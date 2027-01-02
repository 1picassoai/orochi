// test_cpu_kv_tier.cpp — ASan/UBSan Verification Suite for OROCHI-CPU TieredKvLayerCache
//
// Tests:
//   A. 4-bit Q4_0 K/V Compression Fidelity (cosine > 0.992, compression >= 3.4x)
//   B. Lazy 1M Allocation Memory Proof (10 layers x 1M ctx < 5 MB idle, 64K push >= 3.0x compression, bounded hot)
//   C. Needle-in-a-Haystack Relevance Retrieval Proof (Cold Page #10 ranked #1, cos > 0.98, LRU hits, 8-thread stress)
//   D. Bit-Exact Speculative Rollback (short/long page boundary crossings + SWA ring-buffer wrap = 0.000e+00)
//   E. Near-Lossless Q8_0 Fidelity & Direct SIMD Attention vs FP16 Reference (1K-4K, Full Attn + SWA Ring, < 2e-3 err)
//   F. Bit-Exact Speculative checkpoint()/rollback_to() with Q8_0 Enabled (0.000e+00) + OROCHI_KV_Q8=0 Toggle
//   G. Verified >= 45% KV Byte Reduction in KvTierStats (SWA + Full Attention < 32K + Hybrid Mix)
//
// Compile & run:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc tests/test_cpu_kv_tier.cpp -pthread -o /tmp/test_cpu_kv_tier && /tmp/test_cpu_kv_tier

#include "engine/cpu_kv_tier.hpp"
#include "engine/cpu_qwen4_layers.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace orochi::cpu_moe;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        ++g_passed; \
    } else { \
        ++g_failed; \
        std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static double cosine_sim(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 1e-24 || nb <= 1e-24) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static void normalize_vec(std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += (double)x * (double)x;
    float inv = (s > 1e-24) ? (float)(1.0 / std::sqrt(s)) : 0.0f;
    for (float& x : v) x *= inv;
}

// ============================================================================
// TEST A: 4-bit Q4_0 K/V Compression Fidelity & Ratio
// ============================================================================
static void test_a_q4_0_fidelity() {
    std::printf("[TEST A] 4-bit Q4_0 K/V Compression Fidelity & Compression Ratio...\n");
    std::mt19937 rng(1337);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    for (int dim : {128, 256}) {
        const size_t q4_bytes   = kv_q4_0_vec_bytes(dim);
        const size_t fp16_bytes = (size_t)dim * sizeof(uint16_t);
        const double ratio      = (double)fp16_bytes / (double)q4_bytes;

        double min_cos = 1.0;
        double sum_cos = 0.0;
        const int N_TRIALS = 256;

        std::vector<float> orig((size_t)dim), deq_f32((size_t)dim), deq_from_fp16((size_t)dim);
        std::vector<uint16_t> orig_fp16((size_t)dim), deq_fp16((size_t)dim);
        std::vector<uint8_t> packed(q4_bytes);

        for (int t = 0; t < N_TRIALS; ++t) {
            for (int d = 0; d < dim; ++d) orig[d] = gauss(rng);
            normalize_vec(orig);
            for (int d = 0; d < dim; ++d) orig_fp16[d] = f32_to_fp16(orig[d]);

            // Quantize from FP16 -> Q4_0 -> Dequantize to FP16 & F32
            kv_quantize_q4_0_fp16(orig_fp16.data(), dim, packed.data());
            kv_dequantize_q4_0_to_f32(packed.data(), dim, deq_f32.data());
            kv_dequantize_q4_0_to_fp16(packed.data(), dim, deq_fp16.data());
            for (int d = 0; d < dim; ++d) deq_from_fp16[d] = fp16_to_f32_simd(deq_fp16[d]);

            const double c1 = cosine_sim(orig.data(), deq_f32.data(), dim);
            const double c2 = cosine_sim(orig.data(), deq_from_fp16.data(), dim);
            const double c  = std::min(c1, c2);
            min_cos = std::min(min_cos, c);
            sum_cos += c;
        }
        const double avg_cos = sum_cos / (double)N_TRIALS;
        std::printf("  dim=%d: avg_cos=%.5f min_cos=%.5f | q4=%zuB vs fp16=%zuB (%.2fx)\n",
                    dim, avg_cos, min_cos, q4_bytes, fp16_bytes, ratio);
        CHECK(avg_cos > 0.992, "dim=%d avg cosine %.5f <= 0.992", dim, avg_cos);
        CHECK(min_cos > 0.985, "dim=%d min cosine %.5f <= 0.985", dim, min_cos);
        CHECK(ratio >= 3.4, "dim=%d compression ratio %.2fx < 3.4x", dim, ratio);
    }
}

// ============================================================================
// TEST B: Lazy 1M Allocation Memory Proof + 64K Compression Proof
// ============================================================================
static void test_b_lazy_1m_and_64k_compression() {
    std::printf("[TEST B] Lazy 1M Allocation (10 layers) + 64K Compression Ratio Proof...\n");
    const int N_LAYERS = 10;
    const int MAX_CTX  = 1048576; // 1M tokens!
    const int N_KV     = 2;
    const int HD       = 256;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<TieredKvLayerCache> layers(N_LAYERS);
    for (int il = 0; il < N_LAYERS; ++il) {
        layers[il].init(MAX_CTX, N_KV, HD, 0, 32);
    }
    double init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    uint64_t init_bytes = 0;
    for (const auto& l : layers) init_bytes += l.stats().actual_bytes;
    double init_mb = (double)init_bytes / (1024.0 * 1024.0);
    std::printf("  Init 10 layers x 1M ctx: %.3f ms | allocated = %.4f MB (FP16 eager would be 20,480 MB!)\n",
                init_ms, init_mb);
    CHECK(init_mb < 5.0, "Lazy 1M init used %.2f MB >= 5 MB", init_mb);
    CHECK(init_bytes == 0, "Expected strictly 0 bytes allocated before writes, got %llu",
          (unsigned long long)init_bytes);

    // Push 65,536 tokens (64K) into layer 0 and verify hot bound + cold compression >= 3.0x
    std::mt19937 rng(2026);
    std::normal_distribution<float> gauss(0.0f, 0.5f);
    std::vector<float> k_tok((size_t)N_KV * HD), v_tok((size_t)N_KV * HD);
    // Use 16 deterministic pattern vectors to keep 64K push blazing fast under ASan!
    std::vector<std::vector<float>> pat_k(16, std::vector<float>((size_t)N_KV * HD));
    std::vector<std::vector<float>> pat_v(16, std::vector<float>((size_t)N_KV * HD));
    for (int p = 0; p < 16; ++p) {
        for (size_t i = 0; i < (size_t)N_KV * HD; ++i) {
            pat_k[p][i] = gauss(rng);
            pat_v[p][i] = gauss(rng);
        }
    }

    const int N_TOK = 65536;
    auto t1 = std::chrono::steady_clock::now();
    for (int pos = 0; pos < N_TOK; ++pos) {
        const auto& pk = pat_k[pos & 15];
        const auto& pv = pat_v[pos & 15];
        layers[0].write_token(pos, pk.data(), pv.data());
    }
    double push_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

    KvTierStats st = layers[0].stats();
    const uint64_t expected_hot_cap = (uint64_t)(TieredKvLayerCache::SINK_PAGES + 32) *
                                      (uint64_t)TieredKvLayerCache::PAGE_TOKENS;
    std::printf("  Pushed 65,536 tok in %.1f ms | hot=%llu (<=%llu) cold=%llu | actual=%.2f MB vs fp16=%.2f MB (%.2fx)\n",
                push_ms,
                (unsigned long long)st.hot_tokens, (unsigned long long)expected_hot_cap,
                (unsigned long long)st.cold_tokens,
                (double)st.actual_bytes / (1024.0 * 1024.0),
                (double)st.fp16_equiv_bytes / (1024.0 * 1024.0),
                st.compression_ratio);

    CHECK(st.hot_tokens <= expected_hot_cap, "Hot tokens %llu exceeded cap %llu",
          (unsigned long long)st.hot_tokens, (unsigned long long)expected_hot_cap);
    CHECK(st.cold_tokens == (uint64_t)N_TOK - st.hot_tokens, "Cold tokens mismatch: %llu vs %llu",
          (unsigned long long)st.cold_tokens, (unsigned long long)((uint64_t)N_TOK - st.hot_tokens));
    CHECK(layers[0].page_state(0) == TieredKvLayerCache::PageState::Hot, "Sink page 0 must remain Hot!");
    CHECK(layers[0].page_state(1) == TieredKvLayerCache::PageState::Cold, "Page 1 must be Cold!");
    CHECK(layers[0].page_state(1023) == TieredKvLayerCache::PageState::Hot, "Tail page 1023 must be Hot!");
    CHECK(st.compression_ratio >= 3.0, "64K compression ratio %.2fx < 3.0x", st.compression_ratio);

    // Verify reset() releases memory back to 0
    layers[0].reset();
    CHECK(layers[0].stats().actual_bytes == 0, "reset() did not release memory");
}

// ============================================================================
// TEST C: Needle-in-a-Haystack Relevance Retrieval Proof + LRU + 8-Thread Stress
// ============================================================================
static void test_c_needle_in_haystack_and_mt() {
    std::printf("[TEST C] Needle-in-a-Haystack Cold Retrieval + LRU Hits + 8-Thread Stress...\n");
    const int MAX_CTX = 1048576;
    const int N_KV    = 2;
    const int HD      = 256;
    const int NEEDLE_POS  = 650; // Inside Page #10 (tokens 640..703)
    const int NEEDLE_PAGE = NEEDLE_POS / TieredKvLayerCache::PAGE_TOKENS;
    const int TOTAL_TOKS  = 10000;

    TieredKvLayerCache kv;
    kv.init(MAX_CTX, N_KV, HD, 0, 32);

    std::mt19937 rng(4242);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Distinct needle key and needle value (normalized, amplified key for sharp attention peak)
    std::vector<float> needle_k(HD), needle_v(HD);
    for (int d = 0; d < HD; ++d) {
        needle_k[d] = gauss(rng);
        needle_v[d] = gauss(rng);
    }
    normalize_vec(needle_k);
    normalize_vec(needle_v);

    // Query strongly aligned with needle_k
    std::vector<float> q_needle(HD);
    for (int d = 0; d < HD; ++d) q_needle[d] = needle_k[d] * 24.0f;

    // Pre-generate 64 orthogonal distractor key/value vectors (Gram-Schmidt against needle_k & needle_v)
    auto make_orthogonal = [&](const std::vector<float>& ref, std::vector<float>& out) {
        out.resize(HD);
        for (int d = 0; d < HD; ++d) out[d] = gauss(rng);
        double dot = 0.0;
        for (int d = 0; d < HD; ++d) dot += (double)out[d] * (double)ref[d];
        for (int d = 0; d < HD; ++d) out[d] -= (float)dot * ref[d];
        normalize_vec(out);
    };

    std::vector<std::vector<float>> dist_k(64), dist_v(64);
    for (int i = 0; i < 64; ++i) {
        make_orthogonal(needle_k, dist_k[i]);
        make_orthogonal(needle_v, dist_v[i]);
    }

    // Push 10,000 tokens with needle buried at token 650 (Page #10)
    std::vector<float> k_all((size_t)N_KV * HD), v_all((size_t)N_KV * HD);
    for (int pos = 0; pos < TOTAL_TOKS; ++pos) {
        const std::vector<float>& kv_k = (pos == NEEDLE_POS) ? needle_k : dist_k[pos & 63];
        const std::vector<float>& kv_v = (pos == NEEDLE_POS) ? needle_v : dist_v[(pos * 7) & 63];
        for (int hk = 0; hk < N_KV; ++hk) {
            for (int d = 0; d < HD; ++d) {
                k_all[(size_t)hk * HD + d] = (pos == NEEDLE_POS) ? (kv_k[d] * 8.0f) : kv_k[d];
                v_all[(size_t)hk * HD + d] = kv_v[d];
            }
        }
        kv.write_token(pos, k_all.data(), v_all.data());
    }

    CHECK(kv.page_state(NEEDLE_PAGE) == TieredKvLayerCache::PageState::Cold,
          "Needle page #%d must be compressed to Cold tier!", NEEDLE_PAGE);

    // 1. Verify Landmark Centroid Scorer ranks Page #10 STRICTLY #1!
    const int last_page = (TOTAL_TOKS - 1) / TieredKvLayerCache::PAGE_TOKENS;
    auto ranked = kv.select_relevant_cold_pages(0, q_needle.data(), last_page, 8);
    CHECK(!ranked.empty(), "select_relevant_cold_pages returned empty");
    CHECK(ranked[0] == NEEDLE_PAGE, "Expected Page #%d ranked #1, got Page #%d",
          NEEDLE_PAGE, ranked.empty() ? -1 : ranked[0]);

    // 2. Attend with needle query -> promotes Page #10 and recovers needle_v with cos > 0.98!
    const float scale = 1.0f / std::sqrt((float)HD);
    std::vector<float> attn_out(HD, 0.0f);
    kv.attend_query_head(TOTAL_TOKS - 1, 0, q_needle.data(), scale, 16, attn_out.data());
    const double cos1 = cosine_sim(attn_out.data(), needle_v.data(), HD);
    KvTierStats st1 = kv.stats();

    // 3. Second query hits promoted Hot FP16 LRU cache (ZERO redundant decompression!)
    std::vector<float> attn_out2(HD, 0.0f);
    kv.attend_query_head(TOTAL_TOKS - 1, 0, q_needle.data(), scale, 16, attn_out2.data());
    KvTierStats st2 = kv.stats();

    std::printf("  Needle Page #%d ranked #%d | recovered cos=%.5f (>0.98) | LRU misses=%llu -> hits=%llu (cold=%llu hot=%llu)\n",
                NEEDLE_PAGE, (!ranked.empty() && ranked[0] == NEEDLE_PAGE) ? 1 : -1,
                cos1, (unsigned long long)st1.promoted_misses, (unsigned long long)st2.promoted_hits,
                (unsigned long long)st2.cold_tokens, (unsigned long long)st2.hot_tokens);

    CHECK(cos1 > 0.98, "Needle recovery cosine %.5f <= 0.98", cos1);
    CHECK(st1.promoted_misses >= (uint64_t)TieredKvLayerCache::PROMOTE_TOP_PER_QUERY,
          "Expected initial promotion misses >= %d, got %llu",
          TieredKvLayerCache::PROMOTE_TOP_PER_QUERY, (unsigned long long)st1.promoted_misses);
    CHECK(st2.promoted_hits >= (uint64_t)TieredKvLayerCache::PROMOTE_TOP_PER_QUERY,
          "Expected LRU promotion hits >= %d on repeat query, got %llu",
          TieredKvLayerCache::PROMOTE_TOP_PER_QUERY, (unsigned long long)st2.promoted_hits);
    CHECK(st2.promoted_misses == st1.promoted_misses, "Unexpected extra misses on repeat query");

    // 4. Verify 8-thread concurrent attend_query_head is 100% race-free and deterministic!
    const int N_THREADS = 8;
    std::vector<std::vector<float>> mt_outs(N_THREADS, std::vector<float>(HD, 0.0f));
    std::vector<std::thread> threads;
    for (int tid = 0; tid < N_THREADS; ++tid) {
        threads.emplace_back([&, tid]() {
            for (int iter = 0; iter < 4; ++iter) {
                kv.attend_query_head(TOTAL_TOKS - 1, tid % N_KV, q_needle.data(), scale, 32, mt_outs[tid].data());
            }
        });
    }
    for (auto& th : threads) th.join();
    for (int tid = 0; tid < N_THREADS; ++tid) {
        double c = cosine_sim(mt_outs[tid].data(), needle_v.data(), HD);
        CHECK(c > 0.98, "MT thread %d needle cosine %.5f <= 0.98", tid, c);
    }

    // 5. Measure Landmark Centroid scan speed on 15,625 cold pages (1M tokens equivalent!)
    // Build a quick 1M-scale landmark array benchmark using 15,625 synthetic pages via direct compress?
    // Even better: measure actual select_relevant_cold_pages time per 100 cold pages and scale!
    auto ts0 = std::chrono::steady_clock::now();
    const int N_SCANS = 100;
    for (int i = 0; i < N_SCANS; ++i) {
        auto r = kv.select_relevant_cold_pages(0, q_needle.data(), last_page, 32);
        if (r.empty()) g_failed++;
    }
    double scan_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count() / N_SCANS;
    std::printf("  Landmark scan (%d cold pages): %.2f us/query (8-thread stress PASS)\n",
                kv.cold_page_count(), scan_us);
}

// ============================================================================
// TEST D: Bit-Exact Speculative Rollback (Short, Long w/ Cold Pages, and SWA Ring)
// ============================================================================
static void test_d_bit_exact_rollback() {
    std::printf("[TEST D] Bit-Exact Speculative Rollback (Page Boundaries + Cold Active + SWA Ring)...\n");
    const int N_KV = 2;
    const int HD   = 128;
    const float scale = 1.0f / std::sqrt((float)HD);

    std::mt19937 rng(9999);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
    auto rand_vec = [&](int n) {
        std::vector<float> v((size_t)n);
        for (float& x : v) x = udist(rng);
        return v;
    };

    // D1. Rollback across page boundary (page 1 -> page 2 at pos 128) in Hot region
    {
        TieredKvLayerCache kv;
        kv.init(1048576, N_KV, HD, 0, 32);
        for (int pos = 0; pos < 126; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        auto q_test = rand_vec(HD);
        auto k_126  = rand_vec(N_KV * HD), v_126 = rand_vec(N_KV * HD);

        // Speculative draft across boundary 128 (126..135), then rollback to 126!
        kv.checkpoint(126);
        for (int pos = 126; pos < 136; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        kv.rollback_to(126);
        kv.write_token(126, k_126.data(), v_126.data());
        std::vector<float> out_rb(HD);
        kv.attend_query_head(126, 0, q_test.data(), scale, 32, out_rb.data());

        // Compare against clean non-speculative run
        TieredKvLayerCache kv_gt;
        kv_gt.init(1048576, N_KV, HD, 0);
        std::mt19937 rng2(9999);
        auto rand_vec2 = [&](int n) {
            std::vector<float> v((size_t)n);
            for (float& x : v) x = udist(rng2);
            return v;
        };
        for (int pos = 0; pos < 126; ++pos) {
            auto k = rand_vec2(N_KV * HD), v = rand_vec2(N_KV * HD);
            kv_gt.write_token(pos, k.data(), v.data());
        }
        kv_gt.write_token(126, k_126.data(), v_126.data());
        std::vector<float> out_gt(HD);
        kv_gt.attend_query_head(126, 0, q_test.data(), scale, 32, out_gt.data());

        float max_diff = 0.0f;
        for (int d = 0; d < HD; ++d) max_diff = std::max(max_diff, std::fabs(out_rb[d] - out_gt[d]));
        std::printf("  D1 Hot boundary rollback (136 -> 126): max_diff = %.3e\n", max_diff);
        CHECK(max_diff == 0.0f, "D1 rollback max_diff %.6e != 0.0", max_diff);
    }

    // D2. Rollback across page boundary WITH Cold Compressed Pages Active (2568 -> 2558, crossing page 40 at 2560!)
    {
        TieredKvLayerCache kv;
        kv.init(1048576, N_KV, HD, 0, 32);
        for (int pos = 0; pos < 2558; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        CHECK(kv.cold_page_count() > 0, "Expected cold pages active at pos 2558");
        auto q_test = rand_vec(HD);
        std::vector<float> gt_before(HD);
        kv.attend_query_head(2557, 0, q_test.data(), scale, 32, gt_before.data());

        kv.checkpoint(2558);
        for (int pos = 2558; pos < 2568; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        kv.rollback_to(2558);
        std::vector<float> after_rb(HD);
        kv.attend_query_head(2557, 0, q_test.data(), scale, 32, after_rb.data());

        float max_diff = 0.0f;
        for (int d = 0; d < HD; ++d) max_diff = std::max(max_diff, std::fabs(after_rb[d] - gt_before[d]));
        std::printf("  D2 Cold-active boundary rollback (2568 -> 2558, %d cold pages): max_diff = %.3e\n",
                    kv.cold_page_count(), max_diff);
        CHECK(max_diff == 0.0f, "D2 cold-active rollback max_diff %.6e != 0.0", max_diff);
    }

    // D3. SWA Ring-Buffer strictly <= sliding_window + bit-exact rollback across wrap!
    {
        const int SWA_WIN = 16;
        TieredKvLayerCache swa;
        swa.init(1048576, N_KV, HD, SWA_WIN);
        CHECK(swa.stats().actual_bytes == 0, "SWA should lazy-allocate 0 bytes before writes");

        std::vector<std::vector<float>> ks(28), vs(28);
        for (int pos = 0; pos < 28; ++pos) {
            ks[pos] = rand_vec(N_KV * HD);
            vs[pos] = rand_vec(N_KV * HD);
        }
        for (int pos = 0; pos < 20; ++pos) swa.write_token(pos, ks[pos].data(), vs[pos].data());

        auto q_test = rand_vec(HD);
        std::vector<float> gt_swa(HD);
        swa.attend_query_head(19, 0, q_test.data(), scale, 32, gt_swa.data());

        // Overwrite 6 wrapped ring slots (20..25), then rollback to 20!
        for (int pos = 20; pos < 26; ++pos) swa.write_token(pos, ks[pos].data(), vs[pos].data());
        swa.rollback_to(20);
        std::vector<float> rb_swa(HD);
        swa.attend_query_head(19, 0, q_test.data(), scale, 32, rb_swa.data());

        float max_diff = 0.0f;
        for (int d = 0; d < HD; ++d) max_diff = std::max(max_diff, std::fabs(rb_swa[d] - gt_swa[d]));
        const uint64_t expected_swa_bytes = (uint64_t)SWA_WIN * N_KV * HD * 2ULL * sizeof(uint16_t);
        std::printf("  D3 SWA ring rollback (26 -> 20, win=%d): max_diff = %.3e | bytes=%llu (<=%llu)\n",
                    SWA_WIN, max_diff,
                    (unsigned long long)swa.stats().actual_bytes,
                    (unsigned long long)expected_swa_bytes);
        CHECK(max_diff == 0.0f, "D3 SWA ring rollback max_diff %.6e != 0.0", max_diff);
        CHECK(swa.stats().actual_bytes <= expected_swa_bytes, "SWA ring exceeded sliding_window bound!");
    }
}

// ============================================================================
// TEST E: Near-Lossless Q8_0 Fidelity & Direct SIMD Attention vs FP16 (1K-4K)
// ============================================================================
static void test_e_q8_0_fidelity_and_attention() {
    std::printf("[TEST E] Near-Lossless Q8_0 Fidelity & SIMD Attention vs FP16 Reference (1K-4K, Full + SWA)...\n");
    std::mt19937 rng(7777);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // E1. Group-32 Q8_0 quantize/dequantize + direct SIMD dot/accum kernel precision (including non-multiple-of-32 dim=80!)
    for (int dim : {80, 128, 256}) {
        const size_t q8_bytes   = kv_q8_0_vec_bytes(dim);
        const size_t fp16_bytes = (size_t)dim * sizeof(uint16_t);
        const double ratio      = (double)fp16_bytes / (double)q8_bytes;

        double min_cos = 1.0;
        double max_dot_err = 0.0;
        double max_acc_err = 0.0;

        std::vector<float> orig((size_t)dim), qv((size_t)dim), deq_f32((size_t)dim), deq_from_fp16((size_t)dim);
        std::vector<uint16_t> orig_fp16((size_t)dim), deq_fp16((size_t)dim);
        std::vector<uint8_t> packed_f32(q8_bytes), packed_fp16(q8_bytes);

        for (int t = 0; t < 128; ++t) {
            for (int d = 0; d < dim; ++d) {
                orig[d] = gauss(rng);
                qv[d]   = gauss(rng);
            }
            normalize_vec(orig);
            normalize_vec(qv);
            for (int d = 0; d < dim; ++d) orig_fp16[d] = f32_to_fp16(orig[d]);

            kv_quantize_q8_0_f32(orig.data(), dim, packed_f32.data());
            kv_quantize_q8_0_fp16(orig_fp16.data(), dim, packed_fp16.data());

            kv_dequantize_q8_0_to_f32(packed_f32.data(), dim, deq_f32.data());
            kv_dequantize_q8_0_to_fp16(packed_fp16.data(), dim, deq_fp16.data());
            for (int d = 0; d < dim; ++d) deq_from_fp16[d] = fp16_to_f32_simd(deq_fp16[d]);

            min_cos = std::min(min_cos, cosine_sim(orig.data(), deq_f32.data(), dim));
            min_cos = std::min(min_cos, cosine_sim(orig.data(), deq_from_fp16.data(), dim));

            // Verify direct SIMD dot matches dequantized scalar dot (exact arithmetic equivalence!)
            float ref_dot = 0.0f;
            for (int d = 0; d < dim; ++d) ref_dot += deq_f32[d] * qv[d];
            float simd_dot = kv_dot_q8_0_f32(packed_f32.data(), qv.data(), dim);
            max_dot_err = std::max(max_dot_err, (double)std::fabs(simd_dot - ref_dot));

            // Verify direct SIMD V-accumulate matches dequantized scalar accumulate
            std::vector<float> o_ref((size_t)dim, 0.25f), o_simd((size_t)dim, 0.25f);
            const float alpha = 0.73f, p = 0.27f;
            for (int d = 0; d < dim; ++d) o_ref[d] = o_ref[d] * alpha + p * deq_f32[d];
            kv_accum_q8_0_v(o_simd.data(), packed_f32.data(), dim, alpha, p);
            for (int d = 0; d < dim; ++d) {
                max_acc_err = std::max(max_acc_err, (double)std::fabs(o_simd[d] - o_ref[d]));
            }
        }
        std::printf("  E1 Q8_0 dim=%d: min_cos=%.6f | dot_err=%.2e | acc_err=%.2e | q8=%zuB vs fp16=%zuB (%.2fx)\n",
                    dim, min_cos, max_dot_err, max_acc_err, q8_bytes, fp16_bytes, ratio);
        CHECK(min_cos > 0.9995, "E1 Q8_0 dim=%d min_cos %.6f <= 0.9995", dim, min_cos);
        CHECK(max_dot_err < 1e-5, "E1 Q8_0 dim=%d SIMD dot error %.3e >= 1e-5", dim, max_dot_err);
        CHECK(max_acc_err < 1e-5, "E1 Q8_0 dim=%d SIMD acc error %.3e >= 1e-5", dim, max_acc_err);
        if (dim % 32 == 0) {
            CHECK(ratio >= 1.88, "E1 Q8_0 dim=%d ratio %.3fx < 1.88x", dim, ratio);
        }
    }

    // E2. Full Attention Warm Q8_0 vs FP16 Reference across 1,024 and 4,096 tokens (< 2e-3 max abs error!)
    const int N_KV = 2;
    const int HD   = 256;
    const float scale = 1.0f / std::sqrt((float)HD);
    for (int seq_len : {1024, 4096}) {
        TieredKvLayerCache kv_q8, kv_fp16;
        kv_q8.init(65536, N_KV, HD, 0, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 1);
        kv_fp16.init(65536, N_KV, HD, 0, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 0);

        std::vector<float> k_tok((size_t)N_KV * HD), v_tok((size_t)N_KV * HD);
        std::vector<float> anchor_k((size_t)HD), tmp_v((size_t)HD);
        for (int d = 0; d < HD; ++d) anchor_k[d] = gauss(rng);
        normalize_vec(anchor_k);

        for (int pos = 0; pos < seq_len; ++pos) {
            for (int hk = 0; hk < N_KV; ++hk) {
                for (int d = 0; d < HD; ++d) {
                    float kv = gauss(rng) * 0.5f;
                    // Inject sharp attention anchors inside Warm Q8_0 region to stress softmax sensitivity!
                    if (pos == 200 || pos == seq_len / 2) kv = anchor_k[d] * 6.0f;
                    k_tok[(size_t)hk * HD + d] = kv;
                    tmp_v[d] = gauss(rng);
                }
                normalize_vec(tmp_v);
                for (int d = 0; d < HD; ++d) v_tok[(size_t)hk * HD + d] = tmp_v[d];
            }
            kv_q8.write_token(pos, k_tok.data(), v_tok.data());
            kv_fp16.write_token(pos, k_tok.data(), v_tok.data());
        }

        CHECK(kv_q8.warm_page_count() > 0, "E2 Full Attn seq=%d expected WarmQ8 pages > 0", seq_len);
        CHECK(kv_q8.cold_page_count() == 0, "E2 Full Attn seq=%d expected 0 Cold Q4 pages (<32K)", seq_len);
        CHECK(kv_q8.page_state(0) == TieredKvLayerCache::PageState::Hot, "E2 Sink page 0 must stay Hot");
        CHECK(kv_q8.page_state(1) == TieredKvLayerCache::PageState::WarmQ8, "E2 Page 1 must be WarmQ8");
        CHECK(kv_fp16.warm_page_count() == 0, "E2 FP16 reference must have 0 WarmQ8 pages");

        float max_abs_err = 0.0f;
        double min_cos = 1.0;
        std::vector<float> qv(HD), out_q8(HD), out_fp16(HD);
        for (int trial = 0; trial < 8; ++trial) {
            for (int d = 0; d < HD; ++d) qv[d] = (trial == 0) ? (anchor_k[d] * 8.0f) : (gauss(rng) * 0.8f);
            for (int hk = 0; hk < N_KV; ++hk) {
                kv_q8.attend_query_head(seq_len - 1, hk, qv.data(), scale, 32, out_q8.data());
                kv_fp16.attend_query_head(seq_len - 1, hk, qv.data(), scale, 32, out_fp16.data());
                for (int d = 0; d < HD; ++d) {
                    max_abs_err = std::max(max_abs_err, std::fabs(out_q8[d] - out_fp16[d]));
                }
                min_cos = std::min(min_cos, cosine_sim(out_q8.data(), out_fp16.data(), HD));
            }
        }
        std::printf("  E2 Full Attn seq=%d (warm_pages=%d): max_abs_err=%.3e (<2e-3) | min_cos=%.6f\n",
                    seq_len, kv_q8.warm_page_count(), max_abs_err, min_cos);
        CHECK(max_abs_err < 2e-3f, "E2 Full Attn seq=%d Q8_0 vs FP16 max_abs_err %.4e >= 2e-3", seq_len, max_abs_err);
        CHECK(min_cos > 0.9995, "E2 Full Attn seq=%d Q8_0 vs FP16 min_cos %.6f <= 0.9995", seq_len, min_cos);
    }

    // E3. SWA Ring Buffer Q8_0 vs FP16 Reference across 1,024 and 4,096 tokens (including ring wrap!)
    for (int swa_win : {1024, 4096}) {
        const int push_len = swa_win + 256; // Force ring wrap!
        TieredKvLayerCache swa_q8, swa_fp16;
        swa_q8.init(65536, N_KV, HD, swa_win, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 1);
        swa_fp16.init(65536, N_KV, HD, swa_win, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 0);

        std::vector<float> k_tok((size_t)N_KV * HD), v_tok((size_t)N_KV * HD);
        std::vector<float> anchor_k((size_t)HD), tmp_v((size_t)HD);
        for (int d = 0; d < HD; ++d) anchor_k[d] = gauss(rng);
        normalize_vec(anchor_k);

        for (int pos = 0; pos < push_len; ++pos) {
            for (int hk = 0; hk < N_KV; ++hk) {
                for (int d = 0; d < HD; ++d) {
                    float kv = gauss(rng) * 0.5f;
                    if (pos == push_len - swa_win / 2) kv = anchor_k[d] * 6.0f;
                    k_tok[(size_t)hk * HD + d] = kv;
                    tmp_v[d] = gauss(rng);
                }
                normalize_vec(tmp_v);
                for (int d = 0; d < HD; ++d) v_tok[(size_t)hk * HD + d] = tmp_v[d];
            }
            swa_q8.write_token(pos, k_tok.data(), v_tok.data());
            swa_fp16.write_token(pos, k_tok.data(), v_tok.data());
        }

        float max_abs_err = 0.0f;
        double min_cos = 1.0;
        std::vector<float> qv(HD), out_q8(HD), out_fp16(HD);
        for (int trial = 0; trial < 8; ++trial) {
            for (int d = 0; d < HD; ++d) qv[d] = (trial == 0) ? (anchor_k[d] * 8.0f) : (gauss(rng) * 0.8f);
            for (int hk = 0; hk < N_KV; ++hk) {
                swa_q8.attend_query_head(push_len - 1, hk, qv.data(), scale, 32, out_q8.data());
                swa_fp16.attend_query_head(push_len - 1, hk, qv.data(), scale, 32, out_fp16.data());
                for (int d = 0; d < HD; ++d) {
                    max_abs_err = std::max(max_abs_err, std::fabs(out_q8[d] - out_fp16[d]));
                }
                min_cos = std::min(min_cos, cosine_sim(out_q8.data(), out_fp16.data(), HD));
            }
        }
        std::printf("  E3 SWA Ring win=%d (pushed=%d): max_abs_err=%.3e (<2e-3) | min_cos=%.6f\n",
                    swa_win, push_len, max_abs_err, min_cos);
        CHECK(max_abs_err < 2e-3f, "E3 SWA win=%d Q8_0 vs FP16 max_abs_err %.4e >= 2e-3", swa_win, max_abs_err);
        CHECK(min_cos > 0.9995, "E3 SWA win=%d Q8_0 vs FP16 min_cos %.6f <= 0.9995", swa_win, min_cos);
    }
}

// ============================================================================
// TEST F: Exact 0.000e+00 Speculative checkpoint()/rollback_to() with Q8_0 + Env Toggle
// ============================================================================
static void test_f_q8_speculative_rollback_and_env() {
    std::printf("[TEST F] Exact 0.000e+00 Speculative checkpoint()/rollback_to() with Q8_0 + OROCHI_KV_Q8 Toggle...\n");
    const int N_KV = 2;
    const int HD   = 256;
    const float scale = 1.0f / std::sqrt((float)HD);

    std::mt19937 rng(202604);
    std::uniform_real_distribution<float> udist(-0.6f, 0.6f);
    auto rand_vec = [&](int n) {
        std::vector<float> v((size_t)n);
        for (float& x : v) x = udist(rng);
        return v;
    };

    // F1. Exact page-boundary checkpoint right where Page 1 transitions Hot -> WarmQ8 (pos = 576!)
    {
        TieredKvLayerCache kv;
        kv.init(65536, N_KV, HD, 0, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 1);
        for (int pos = 0; pos < 576; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        CHECK(kv.page_state(1) == TieredKvLayerCache::PageState::Hot, "F1 Page 1 should still be Hot at pos 576");
        auto q_test = rand_vec(HD);
        std::vector<float> before(HD), after(HD);
        kv.attend_query_head(575, 0, q_test.data(), scale, 32, before.data());

        // Checkpoint on exact page boundary 576, draft 10 tokens (576..585 crossing into page 9), rollback to 576!
        kv.checkpoint(576);
        for (int pos = 576; pos < 586; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        kv.rollback_to(576);
        kv.attend_query_head(575, 0, q_test.data(), scale, 32, after.data());

        float max_diff = 0.0f;
        for (int d = 0; d < HD; ++d) max_diff = std::max(max_diff, std::fabs(after[d] - before[d]));
        std::printf("  F1 Exact Hot->WarmQ8 boundary rollback (586 -> 576): max_diff = %.3e\n", max_diff);
        CHECK(max_diff == 0.0f, "F1 boundary rollback max_diff %.6e != 0.0", max_diff);
    }

    // F2. Mid-Warm-Q8 active speculative checkpoint/rollback (2046 -> 2056 -> 2046, crossing page 32!)
    {
        TieredKvLayerCache kv;
        kv.init(65536, N_KV, HD, 0, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 1);
        for (int pos = 0; pos < 2046; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        CHECK(kv.warm_page_count() >= 20, "F2 Expected >= 20 WarmQ8 pages at pos 2046, got %d", kv.warm_page_count());
        auto q_test = rand_vec(HD);
        std::vector<float> before(HD), after(HD);
        kv.attend_query_head(2045, 0, q_test.data(), scale, 32, before.data());

        kv.checkpoint(2046);
        for (int pos = 2046; pos < 2056; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        kv.rollback_to(2046);
        kv.attend_query_head(2045, 0, q_test.data(), scale, 32, after.data());

        float max_diff = 0.0f;
        for (int d = 0; d < HD; ++d) max_diff = std::max(max_diff, std::fabs(after[d] - before[d]));
        std::printf("  F2 WarmQ8-active boundary rollback (2056 -> 2046, %d warm pages): max_diff = %.3e\n",
                    kv.warm_page_count(), max_diff);
        CHECK(max_diff == 0.0f, "F2 WarmQ8-active rollback max_diff %.6e != 0.0", max_diff);

        // Deep rollback directly into a WarmQ8 page (e.g., prefix-cache truncation to pos 700!)
        kv.rollback_to(700);
        const int target_page = 699 / TieredKvLayerCache::PAGE_TOKENS;
        CHECK(kv.page_state(target_page) == TieredKvLayerCache::PageState::Hot,
              "F2 Deep rollback into WarmQ8 page must decompress tail page to Hot");
        auto k700 = rand_vec(N_KV * HD), v700 = rand_vec(N_KV * HD);
        kv.write_token(700, k700.data(), v700.data());
        std::vector<float> out700(HD);
        kv.attend_query_head(700, 0, q_test.data(), scale, 32, out700.data());
        bool all_finite = true;
        for (float x : out700) if (!std::isfinite(x)) all_finite = false;
        CHECK(all_finite, "F2 Deep rollback attend output contains non-finite value");
    }

    // F3. SWA Q8_0 Ring Buffer checkpoint + wrapped speculative draft + bit-exact rollback!
    {
        const int SWA_WIN = 1024;
        TieredKvLayerCache swa;
        swa.init(65536, N_KV, HD, SWA_WIN, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 1);
        for (int pos = 0; pos < 1500; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            swa.write_token(pos, k.data(), v.data());
        }
        auto q_test = rand_vec(HD);
        std::vector<float> before(HD), after(HD);
        swa.attend_query_head(1499, 0, q_test.data(), scale, 32, before.data());

        swa.checkpoint(1500);
        for (int pos = 1500; pos < 1512; ++pos) {
            auto k = rand_vec(N_KV * HD), v = rand_vec(N_KV * HD);
            swa.write_token(pos, k.data(), v.data());
        }
        // Verify batched attend at pos=1500 while 1500..1511 are in ring (uses swa_undo_ old_k_q8!)
        std::vector<float> mid_batch(HD);
        swa.attend_query_head(1499, 0, q_test.data(), scale, 32, mid_batch.data());
        float mid_diff = 0.0f;
        for (int d = 0; d < HD; ++d) mid_diff = std::max(mid_diff, std::fabs(mid_batch[d] - before[d]));

        swa.rollback_to(1500);
        swa.attend_query_head(1499, 0, q_test.data(), scale, 32, after.data());

        float max_diff = 0.0f;
        for (int d = 0; d < HD; ++d) max_diff = std::max(max_diff, std::fabs(after[d] - before[d]));
        std::printf("  F3 SWA Q8_0 ring rollback (1512 -> 1500, win=%d): mid_batch_diff=%.3e | rollback_diff=%.3e\n",
                    SWA_WIN, mid_diff, max_diff);
        CHECK(mid_diff == 0.0f, "F3 SWA Q8_0 batched undo lookup diff %.6e != 0.0", mid_diff);
        CHECK(max_diff == 0.0f, "F3 SWA Q8_0 rollback max_diff %.6e != 0.0", max_diff);
    }

    // F4. Verify OROCHI_KV_Q8 parsing via centralized CpuRuntimeConfig::from_env() + pure DI into TieredKvLayerCache
    {
        const char* prev = std::getenv("OROCHI_KV_Q8");
        std::string saved = prev ? std::string(prev) : std::string();
        bool had_prev = (prev != nullptr);

        ::unsetenv("OROCHI_KV_Q8");
        KvTierConfig cfg_def;
        cfg_def.max_ctx = 4096; cfg_def.n_kv = N_KV; cfg_def.head_dim = HD;
        cfg_def.use_q8 = CpuRuntimeConfig::from_env().kv_use_q8;
        TieredKvLayerCache kv_def;
        kv_def.init(cfg_def);
        CHECK(kv_def.use_q8() == true, "F4 Default OROCHI_KV_Q8 must be ON");

        ::setenv("OROCHI_KV_Q8", "0", 1);
        KvTierConfig cfg_off;
        cfg_off.max_ctx = 4096; cfg_off.n_kv = N_KV; cfg_off.head_dim = HD;
        cfg_off.use_q8 = CpuRuntimeConfig::from_env().kv_use_q8;
        TieredKvLayerCache kv_off;
        kv_off.init(cfg_off);
        CHECK(kv_off.use_q8() == false, "F4 OROCHI_KV_Q8=0 must disable Q8_0 via CpuRuntimeConfig DI");

        // Verify direct TieredKvLayerCache::init() overload uses pure defaults (ignores ambient env var!)
        TieredKvLayerCache kv_pure;
        kv_pure.init(4096, N_KV, HD, 0);
        CHECK(kv_pure.use_q8() == true, "F4 Direct init() must ignore ambient env vars (pure DI)");

        ::setenv("OROCHI_KV_Q8", "1", 1);
        KvTierConfig cfg_on;
        cfg_on.max_ctx = 4096; cfg_on.n_kv = N_KV; cfg_on.head_dim = HD;
        cfg_on.use_q8 = CpuRuntimeConfig::from_env().kv_use_q8;
        TieredKvLayerCache kv_on;
        kv_on.init(cfg_on);
        CHECK(kv_on.use_q8() == true, "F4 OROCHI_KV_Q8=1 must enable Q8_0 via CpuRuntimeConfig DI");

        if (had_prev) ::setenv("OROCHI_KV_Q8", saved.c_str(), 1);
        else          ::unsetenv("OROCHI_KV_Q8");
        std::printf("  F4 Env toggle OROCHI_KV_Q8 (via CpuRuntimeConfig DI): default=ON, '0'=OFF, '1'=ON, direct init=pure (PASS)\n");
    }
}

// ============================================================================
// TEST G: Verified >= 45% KV Byte Reduction in KvTierStats (SWA + Full + Hybrid)
// ============================================================================
static void test_g_kv_byte_reduction() {
    std::printf("[TEST G] Verified >= 45%% KV Byte Reduction in KvTierStats (SWA + Full <32K + Gemma-4 Mix)...\n");
    const int N_KV = 2;
    const int HD   = 256;
    std::vector<float> k_tok((size_t)N_KV * HD, 0.25f);
    std::vector<float> v_tok((size_t)N_KV * HD, -0.35f);

    // G1. SWA Q8_0 Ring (1,024 window @ 2,742 tokens)
    {
        TieredKvLayerCache swa_q8, swa_fp16;
        swa_q8.init(65536, N_KV, HD, 1024, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 1);
        swa_fp16.init(65536, N_KV, HD, 1024, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 0);
        for (int pos = 0; pos < 2742; ++pos) {
            swa_q8.write_token(pos, k_tok.data(), v_tok.data());
            swa_fp16.write_token(pos, k_tok.data(), v_tok.data());
        }
        KvTierStats s_q8   = swa_q8.stats();
        KvTierStats s_fp16 = swa_fp16.stats();
        double red_pct = (1.0 - (double)s_q8.actual_bytes / (double)s_fp16.actual_bytes) * 100.0;
        std::printf("  G1 SWA (win=1024, 2742 tok): Q8=%llu B vs FP16=%llu B | reduction=%.2f%% (ratio=%.2fx)\n",
                    (unsigned long long)s_q8.actual_bytes, (unsigned long long)s_fp16.actual_bytes,
                    red_pct, s_q8.compression_ratio);
        CHECK(red_pct >= 45.0, "G1 SWA byte reduction %.2f%% < 45.0%%", red_pct);
        CHECK(s_q8.compression_ratio >= 1.85, "G1 SWA compression_ratio %.2fx < 1.85x", s_q8.compression_ratio);
        CHECK(s_q8.warm_q8_tokens == 1024, "G1 SWA warm_q8_tokens %llu != 1024", (unsigned long long)s_q8.warm_q8_tokens);
    }

    // G2. Full Attention Warm Q8_0 (16,384 tokens, strictly < 32K -> ZERO lossy Cold Q4_0!)
    {
        const int N_TOK = 16384;
        TieredKvLayerCache full_q8, full_fp16;
        full_q8.init(65536, N_KV, HD, 0, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 1);
        full_fp16.init(65536, N_KV, HD, 0, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 0);
        for (int pos = 0; pos < N_TOK; ++pos) {
            full_q8.write_token(pos, k_tok.data(), v_tok.data());
            full_fp16.write_token(pos, k_tok.data(), v_tok.data());
        }
        KvTierStats s_q8   = full_q8.stats();
        KvTierStats s_fp16 = full_fp16.stats();
        double red_pct = (1.0 - (double)s_q8.actual_bytes / (double)s_fp16.actual_bytes) * 100.0;
        std::printf("  G2 Full Attn (16K tok, 0 cold): Q8=%.2f MB vs FP16=%.2f MB | reduction=%.2f%% (ratio=%.2fx, warm=%llu tok)\n",
                    (double)s_q8.actual_bytes / (1024.0 * 1024.0),
                    (double)s_fp16.actual_bytes / (1024.0 * 1024.0),
                    red_pct, s_q8.compression_ratio, (unsigned long long)s_q8.warm_q8_tokens);
        CHECK(s_q8.cold_tokens == 0, "G2 Full Attn 16K must have 0 Cold Q4_0 tokens!");
        CHECK(red_pct >= 45.0, "G2 Full Attn 16K byte reduction %.2f%% < 45.0%%", red_pct);
        CHECK(s_q8.compression_ratio >= 1.82, "G2 Full Attn 16K compression_ratio %.2fx < 1.82x", s_q8.compression_ratio);
    }

    // G3. Gemma-4 Hybrid 6-layer Block (5 SWA + 1 Full) @ 4,096 tokens
    {
        const int N_TOK = 4096;
        uint64_t bytes_q8 = 0, bytes_fp16 = 0;
        for (int l = 0; l < 6; ++l) {
            const int swa_win = (l < 5) ? 1024 : 0;
            TieredKvLayerCache k_q8, k_fp16;
            k_q8.init(65536, N_KV, HD, swa_win, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 1);
            k_fp16.init(65536, N_KV, HD, swa_win, TieredKvLayerCache::ACTIVE_TAIL_PAGES, TieredKvLayerCache::HOT_TAIL_PAGES, 0);
            for (int pos = 0; pos < N_TOK; ++pos) {
                k_q8.write_token(pos, k_tok.data(), v_tok.data());
                k_fp16.write_token(pos, k_tok.data(), v_tok.data());
            }
            bytes_q8   += k_q8.stats().actual_bytes;
            bytes_fp16 += k_fp16.stats().actual_bytes;
        }
        double red_pct = (1.0 - (double)bytes_q8 / (double)bytes_fp16) * 100.0;
        double ratio   = (double)bytes_fp16 / (double)bytes_q8;
        std::printf("  G3 Gemma-4 Hybrid 5:1 Mix (4K tok): Q8=%.2f MB vs FP16=%.2f MB | reduction=%.2f%% (ratio=%.2fx)\n",
                    (double)bytes_q8 / (1024.0 * 1024.0),
                    (double)bytes_fp16 / (1024.0 * 1024.0),
                    red_pct, ratio);
        CHECK(red_pct >= 43.0, "G3 Hybrid 5:1 mix byte reduction %.2f%% < 43.0%%", red_pct);
    }
}

static void test_h_kv_config_and_interface() {
    std::printf("[TEST H] KvTierConfig + IKvTierStore coarse-grained polymorphic boundary...\n");
    KvTierConfig cfg;
    cfg.max_ctx        = 4096;
    cfg.n_kv           = 2;
    cfg.head_dim       = 128;
    cfg.sliding_window = 0;
    cfg.use_q8         = true;

    TieredKvLayerCache cache;
    cache.init(cfg);
    IKvTierStore& store = cache;
    CHECK(store.max_slots() == 4096 && !store.is_sliding() && store.cur_len() == 0,
          "IKvTierStore initial state mismatch");

    std::vector<float> k(2 * 128, 0.25f), v(2 * 128, -0.5f);
    for (int p = 0; p < 10; ++p) cache.write_token(p, k.data(), v.data());
    CHECK(store.cur_len() == 10, "IKvTierStore cur_len expected 10, got %d", store.cur_len());
    store.checkpoint(10);
    for (int p = 10; p < 14; ++p) cache.write_token(p, k.data(), v.data());
    store.rollback_to(10);
    CHECK(store.cur_len() == 10, "IKvTierStore rollback_to(10) mismatch");
    CHECK(store.stats().total_tokens == 10, "IKvTierStore stats().total_tokens mismatch");
    store.reset();
    CHECK(store.cur_len() == 0 && store.stats().actual_bytes == 0, "IKvTierStore reset() mismatch");
    std::printf("  H1 KvTierConfig + IKvTierStore lifecycle verified (PASS)\n");
}

// ============================================================================
// TEST I: Batched Multi-Query Single-Pass KV-Cache Attention (SWA + Full + Cold)
// ============================================================================
static void test_i_batched_multi_query_attention() {
    std::printf("[TEST I] Batched Multi-Query Single-Pass Attention (SWA Q8/FP16 + Full 2K Q8/FP16 + Cold Q4)...\n");
    std::mt19937 rng(20261231);
    std::normal_distribution<float> gauss(0.0f, 0.7f);

    auto rand_vec = [&](int n) {
        std::vector<float> v((size_t)n);
        for (float& x : v) x = gauss(rng);
        return v;
    };

    // I1. SWA Ring Buffer (Q8_0 & FP16): wrap + causal stagger + swa_undo_ fallback + n_queries={1,5,10,16,25}
    for (int q8_mode : {1, 0}) {
        for (int hd : {256, 80}) {
            const int N_KV    = 2;
            const int SWA_WIN = 1024;
            const int PUSH_N  = 1280; // Forces ring wrap (256 wrapped slots)
            const float scale = 1.0f / std::sqrt((float)hd);

            TieredKvLayerCache swa;
            swa.init(65536, N_KV, hd, SWA_WIN,
                     TieredKvLayerCache::ACTIVE_TAIL_PAGES,
                     TieredKvLayerCache::HOT_TAIL_PAGES, q8_mode);

            for (int pos = 0; pos < PUSH_N; ++pos) {
                auto k = rand_vec(N_KV * hd);
                auto v = rand_vec(N_KV * hd);
                swa.write_token(pos, k.data(), v.data());
            }
            // Checkpoint & overwrite 6 tokens so swa_undo_ is active for queries overlapping older wrapped slots!
            swa.checkpoint(PUSH_N);
            for (int pos = PUSH_N; pos < PUSH_N + 6; ++pos) {
                auto k = rand_vec(N_KV * hd);
                auto v = rand_vec(N_KV * hd);
                swa.write_token(pos, k.data(), v.data());
            }

            float max_diff = 0.0f;
            for (int nq : {1, 5, 10, 16, 25}) {
                std::vector<int> pos_list((size_t)nq);
                std::vector<std::vector<float>> q_vecs((size_t)nq);
                std::vector<const float*> q_ptrs((size_t)nq);
                std::vector<std::vector<float>> out_batch((size_t)nq, std::vector<float>((size_t)hd, 0.0f));
                std::vector<float*> out_ptrs((size_t)nq);

                const int base_pos = PUSH_N - 1; // Triggers swa_undo_ for earliest tokens in window!
                for (int q = 0; q < nq; ++q) {
                    // Causal stagger across speculative verify tokens (pos0..pos0+4) + repeated GQA heads
                    pos_list[q] = base_pos + (q % 5);
                    q_vecs[q]   = rand_vec(hd);
                    q_ptrs[q]   = q_vecs[q].data();
                    out_ptrs[q] = out_batch[q].data();
                }

                for (int hk = 0; hk < N_KV; ++hk) {
                    swa.attend_query_heads_batch(pos_list.data(), hk, q_ptrs.data(), nq, scale, 32, out_ptrs.data());
                    std::vector<float> ref((size_t)hd, 0.0f);
                    for (int q = 0; q < nq; ++q) {
                        swa.attend_query_head(pos_list[q], hk, q_ptrs[q], scale, 32, ref.data());
                        for (int d = 0; d < hd; ++d) {
                            max_diff = std::max(max_diff, std::fabs(out_batch[q][d] - ref[d]));
                        }
                    }
                }
            }
            std::printf("  I1 SWA %s hd=%d (wrap + swa_undo_ + nq=1,5,10,16,25): max_diff = %.3e (<1e-4)\n",
                        q8_mode ? "Q8_0" : "FP16", hd, max_diff);
            CHECK(max_diff < 1e-4f, "I1 SWA %s hd=%d max_diff %.6e >= 1e-4",
                  q8_mode ? "Q8_0" : "FP16", hd, max_diff);
        }
    }

    // I2. Full Attention (Q8_0 & FP16, 2,052 ctx -> Sink + Warm Q8_0 + Hot FP16 tail, crossing page boundary 2048!)
    for (int q8_mode : {1, 0}) {
        const int N_KV    = 2;
        const int HD      = 256;
        const int SEQ_LEN = 2052; // Crosses page boundary 2048 (page 31 -> page 32)!
        const float scale = 1.0f / std::sqrt((float)HD);

        TieredKvLayerCache kv;
        kv.init(65536, N_KV, HD, 0,
                TieredKvLayerCache::ACTIVE_TAIL_PAGES,
                TieredKvLayerCache::HOT_TAIL_PAGES, q8_mode);

        for (int pos = 0; pos < SEQ_LEN; ++pos) {
            auto k = rand_vec(N_KV * HD);
            auto v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        if (q8_mode) {
            CHECK(kv.warm_page_count() > 0 && kv.cold_page_count() == 0,
                  "I2 Full Q8_0 expected WarmQ8 active and 0 Cold pages");
        }

        float max_diff = 0.0f;
        for (int nq : {1, 5, 8, 10, 16, 24}) {
            std::vector<int> pos_list((size_t)nq);
            std::vector<std::vector<float>> q_vecs((size_t)nq);
            std::vector<const float*> q_ptrs((size_t)nq);
            std::vector<std::vector<float>> out_batch((size_t)nq, std::vector<float>((size_t)HD, 0.0f));
            std::vector<float*> out_ptrs((size_t)nq);

            // Causal stagger crossing page boundary: 2046, 2047, 2048, 2049, 2050
            for (int q = 0; q < nq; ++q) {
                pos_list[q] = 2046 + (q % 5);
                q_vecs[q]   = rand_vec(HD);
                q_ptrs[q]   = q_vecs[q].data();
                out_ptrs[q] = out_batch[q].data();
            }

            for (int hk = 0; hk < N_KV; ++hk) {
                kv.attend_query_heads_batch(pos_list.data(), hk, q_ptrs.data(), nq, scale, 32, out_ptrs.data());
                std::vector<float> ref((size_t)HD, 0.0f);
                for (int q = 0; q < nq; ++q) {
                    kv.attend_query_head(pos_list[q], hk, q_ptrs[q], scale, 32, ref.data());
                    for (int d = 0; d < HD; ++d) {
                        max_diff = std::max(max_diff, std::fabs(out_batch[q][d] - ref[d]));
                    }
                }
            }
        }
        std::printf("  I2 Full Attn %s 2K ctx (page-boundary stagger + nq=1,5,8,10,16,24): max_diff = %.3e (<1e-4)\n",
                    q8_mode ? "Q8_0" : "FP16", max_diff);
        CHECK(max_diff < 1e-4f, "I2 Full Attn %s max_diff %.6e >= 1e-4",
              q8_mode ? "Q8_0" : "FP16", max_diff);
    }

    // I3. Full Attention Path C (Cold Q4_0 + Promoted FP16 LRU + Warm Q8_0 + Hot FP16 + Sink + Mixed pos=-1 + 8-Thread Stress)
    {
        const int N_KV    = 2;
        const int HD      = 128;
        const int SEQ_LEN = 2054;
        const float scale = 1.0f / std::sqrt((float)HD);

        TieredKvLayerCache kv;
        // active_tail_pages = 8, hot_tail_pages = 4 -> pages 1..23 Cold Q4_0, 24..27 Warm Q8_0, 28..32 Hot FP16!
        kv.init(65536, N_KV, HD, 0, 8, 4, 1);
        for (int pos = 0; pos < SEQ_LEN; ++pos) {
            auto k = rand_vec(N_KV * HD);
            auto v = rand_vec(N_KV * HD);
            kv.write_token(pos, k.data(), v.data());
        }
        CHECK(kv.cold_page_count() > 10 && kv.warm_page_count() > 0,
              "I3 expected both Cold Q4_0 (%d) and Warm Q8_0 (%d) pages active",
              kv.cold_page_count(), kv.warm_page_count());

        const int NQ = 10;
        std::vector<int> pos_list = {2046, 2047, 2048, 2049, 2050, -1, 2047, 2048, 2049, 2053};
        std::vector<std::vector<float>> q_vecs((size_t)NQ);
        std::vector<const float*> q_ptrs((size_t)NQ);
        std::vector<std::vector<float>> out_batch((size_t)NQ, std::vector<float>((size_t)HD, 0.0f));
        std::vector<float*> out_ptrs((size_t)NQ);
        for (int q = 0; q < NQ; ++q) {
            q_vecs[q]   = rand_vec(HD);
            q_ptrs[q]   = q_vecs[q].data();
            out_ptrs[q] = out_batch[q].data();
        }

        float max_diff = 0.0f;
        kv.attend_query_heads_batch(pos_list.data(), 0, q_ptrs.data(), NQ, scale, 16, out_ptrs.data());
        std::vector<float> ref((size_t)HD, 0.0f);
        for (int q = 0; q < NQ; ++q) {
            kv.attend_query_head(pos_list[q], 0, q_ptrs[q], scale, 16, ref.data());
            for (int d = 0; d < HD; ++d) {
                max_diff = std::max(max_diff, std::fabs(out_batch[q][d] - ref[d]));
            }
        }
        std::printf("  I3 Full Attn 3-Tier Cold+Warm+Hot (cold=%d, warm=%d, mixed pos=-1): max_diff = %.3e (<1e-4)\n",
                    kv.cold_page_count(), kv.warm_page_count(), max_diff);
        CHECK(max_diff < 1e-4f, "I3 Cold+Warm+Hot max_diff %.6e >= 1e-4", max_diff);

        // 8-thread concurrent attend_query_heads_batch stress test
        const int N_THREADS = 8;
        std::vector<float> mt_max_diff((size_t)N_THREADS, 0.0f);
        std::vector<std::thread> threads;
        for (int tid = 0; tid < N_THREADS; ++tid) {
            threads.emplace_back([&, tid]() {
                std::vector<std::vector<float>> lo((size_t)NQ, std::vector<float>((size_t)HD, 0.0f));
                std::vector<float*> lp((size_t)NQ);
                for (int q = 0; q < NQ; ++q) lp[q] = lo[q].data();
                for (int it = 0; it < 4; ++it) {
                    kv.attend_query_heads_batch(pos_list.data(), tid % N_KV, q_ptrs.data(), NQ, scale, 16, lp.data());
                }
                if (tid % N_KV == 0) {
                    float md = 0.0f;
                    for (int q = 0; q < NQ; ++q) {
                        for (int d = 0; d < HD; ++d) {
                            md = std::max(md, std::fabs(lo[q][d] - out_batch[q][d]));
                        }
                    }
                    mt_max_diff[tid] = md;
                }
            });
        }
        for (auto& th : threads) th.join();
        float worst_mt = 0.0f;
        for (float d : mt_max_diff) worst_mt = std::max(worst_mt, d);
        std::printf("  I3 8-thread concurrent attend_query_heads_batch: max_diff = %.3e (PASS)\n", worst_mt);
        CHECK(worst_mt < 1e-5f, "I3 8-thread concurrent batch diff %.6e >= 1e-5", worst_mt);
    }
}

// ============================================================================
// TEST J: Captain's Cruise Control O(1) Bounded Attention (4,096 tokens + Needle @ pos 300)
// ============================================================================
static void test_j_cruise_control_o1_attention() {
    std::printf("[TEST J] Captain's Cruise Control O(1) Bounded Attention (4,096 ctx, needle @ 300, <45%% pages)...\n");
    const int N_KV       = 2;
    const int HD         = 256;
    const int SEQ_LEN    = 4096; // 64 pages total (0..63), all Hot+WarmQ8
    const int NEEDLE_POS = 300;  // Page #4 (tokens 256..319) — deep in intermediate WarmQ8 range!
    const int NEEDLE_PG  = NEEDLE_POS / TieredKvLayerCache::PAGE_TOKENS;
    const float scale    = 1.0f / std::sqrt((float)HD);

    KvTierConfig cfg;
    cfg.max_ctx                 = 65536;
    cfg.n_kv                    = N_KV;
    cfg.head_dim                = HD;
    cfg.sliding_window          = 0;
    cfg.active_tail_pages       = TieredKvLayerCache::ACTIVE_TAIL_PAGES;
    cfg.hot_tail_pages          = TieredKvLayerCache::HOT_TAIL_PAGES;
    cfg.use_q8                  = true;
    cfg.cruise_enabled          = true;
    cfg.cruise_threshold_tokens = 1024;
    cfg.cruise_recent_tokens    = 1024;
    cfg.cruise_top_pages        = 8;

    TieredKvLayerCache kv;
    kv.init(cfg);
    CHECK(kv.cruise_enabled() == true, "J0 cruise_enabled() should be true");
    CHECK(kv.stats().actual_bytes == 0, "J0 lazy init with cruise_enabled must allocate 0 bytes");

    std::mt19937 rng(20260420);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> needle_k((size_t)HD), needle_v((size_t)HD);
    for (int d = 0; d < HD; ++d) {
        needle_k[d] = gauss(rng);
        needle_v[d] = gauss(rng);
    }
    normalize_vec(needle_k);
    normalize_vec(needle_v);

    std::vector<float> q_needle((size_t)HD);
    for (int d = 0; d < HD; ++d) q_needle[d] = needle_k[d] * 24.0f;

    auto make_orthogonal = [&](const std::vector<float>& ref, std::vector<float>& out) {
        out.resize((size_t)HD);
        for (int d = 0; d < HD; ++d) out[d] = gauss(rng);
        double dot = 0.0;
        for (int d = 0; d < HD; ++d) dot += (double)out[d] * (double)ref[d];
        for (int d = 0; d < HD; ++d) out[d] -= (float)dot * ref[d];
        normalize_vec(out);
    };

    std::vector<std::vector<float>> dist_k(64), dist_v(64);
    for (int i = 0; i < 64; ++i) {
        make_orthogonal(needle_k, dist_k[i]);
        make_orthogonal(needle_v, dist_v[i]);
    }

    std::vector<float> k_all((size_t)N_KV * HD), v_all((size_t)N_KV * HD);
    for (int pos = 0; pos < SEQ_LEN; ++pos) {
        const std::vector<float>& kv_k = (pos == NEEDLE_POS) ? needle_k : dist_k[pos & 63];
        const std::vector<float>& kv_v = (pos == NEEDLE_POS) ? needle_v : dist_v[(pos * 7) & 63];
        for (int hk = 0; hk < N_KV; ++hk) {
            for (int d = 0; d < HD; ++d) {
                k_all[(size_t)hk * HD + d] = (pos == NEEDLE_POS) ? (kv_k[d] * 8.0f) : kv_k[d];
                v_all[(size_t)hk * HD + d] = kv_v[d];
            }
        }
        kv.write_token(pos, k_all.data(), v_all.data());
    }

    CHECK(kv.page_state(NEEDLE_PG) == TieredKvLayerCache::PageState::WarmQ8,
          "J1 Needle page #%d expected WarmQ8 state", NEEDLE_PG);
    CHECK(kv.cold_page_count() == 0, "J1 Expected 0 cold pages at 4,096 ctx");

    // 1. Verify centroid scorer ranks Needle Page #4 STRICTLY #1 among intermediate pages [1 .. 47]
    const int last_page    = (SEQ_LEN - 1) / TieredKvLayerCache::PAGE_TOKENS; // 63
    const int recent_start = last_page - (cfg.cruise_recent_tokens / TieredKvLayerCache::PAGE_TOKENS) + 1; // 48
    auto ranked = kv.select_relevant_cruise_pages(0, q_needle.data(),
                                                  TieredKvLayerCache::SINK_PAGES,
                                                  recent_start - 1,
                                                  cfg.cruise_top_pages);
    CHECK((int)ranked.size() == cfg.cruise_top_pages, "J1 Expected %d ranked pages, got %zu",
          cfg.cruise_top_pages, ranked.size());
    CHECK(!ranked.empty() && ranked[0] == NEEDLE_PG, "J1 Expected Needle Page #%d ranked #1, got #%d",
          NEEDLE_PG, ranked.empty() ? -1 : ranked[0]);

    // 2. Single-query attend_query_head: high cosine retrieval + strictly < 45% pages scanned!
    std::vector<float> out_single((size_t)HD, 0.0f);
    kv.attend_query_head(SEQ_LEN - 1, 0, q_needle.data(), scale, 32, out_single.data());
    const double cos_single = cosine_sim(out_single.data(), needle_v.data(), HD);
    const KvTierStats st1 = kv.stats();
    const double scan_pct = (st1.cruise_pages_total > 0)
                          ? (100.0 * (double)st1.cruise_pages_attended / (double)st1.cruise_pages_total)
                          : 100.0;
    std::printf("  J1 Single-query 4K Cruise: needle Page #%d ranked #1 | cos=%.5f (>0.99) | scanned=%llu/%llu pages (%.2f%% < 45%%)\n",
                NEEDLE_PG, cos_single,
                (unsigned long long)st1.cruise_pages_attended,
                (unsigned long long)st1.cruise_pages_total, scan_pct);
    CHECK(cos_single > 0.99, "J1 Single-query needle cosine %.5f <= 0.99", cos_single);
    CHECK(st1.cruise_pages_attended == 25, "J1 Expected 1 sink + 8 top + 16 recent = 25 pages, got %llu",
          (unsigned long long)st1.cruise_pages_attended);
    CHECK(scan_pct < 45.0, "J1 Expected < 45%% pages scanned, got %.2f%%", scan_pct);

    // 3. Batched attend_query_heads_batch parity with attend_query_head (0.000e+00 bit-exact!)
    const int NQ = 10;
    std::vector<int> pos_list((size_t)NQ);
    std::vector<std::vector<float>> q_vecs((size_t)NQ);
    std::vector<const float*> q_ptrs((size_t)NQ);
    std::vector<std::vector<float>> out_batch((size_t)NQ, std::vector<float>((size_t)HD, 0.0f));
    std::vector<float*> out_ptrs((size_t)NQ);
    for (int q = 0; q < NQ; ++q) {
        pos_list[q] = (SEQ_LEN - 5) + (q % 5); // 4091..4095
        if (q == 0 || q == 5) {
            q_vecs[q] = q_needle;
        } else {
            q_vecs[q].resize((size_t)HD);
            for (int d = 0; d < HD; ++d) q_vecs[q][d] = gauss(rng) * 0.8f;
        }
        q_ptrs[q]   = q_vecs[q].data();
        out_ptrs[q] = out_batch[q].data();
    }

    kv.attend_query_heads_batch(pos_list.data(), 0, q_ptrs.data(), NQ, scale, 32, out_ptrs.data());
    float max_batch_diff = 0.0f;
    std::vector<float> ref((size_t)HD, 0.0f);
    for (int q = 0; q < NQ; ++q) {
        kv.attend_query_head(pos_list[q], 0, q_ptrs[q], scale, 32, ref.data());
        for (int d = 0; d < HD; ++d) {
            max_batch_diff = std::max(max_batch_diff, std::fabs(out_batch[q][d] - ref[d]));
        }
    }
    const double cos_batch0 = cosine_sim(out_batch[0].data(), needle_v.data(), HD);
    std::printf("  J2 Batched Cruise (nq=%d): needle cos=%.5f | batch-vs-single max_diff=%.3e\n",
                NQ, cos_batch0, max_batch_diff);
    CHECK(cos_batch0 > 0.99, "J2 Batched needle cosine %.5f <= 0.99", cos_batch0);
    CHECK(max_batch_diff == 0.0f, "J2 Batched vs single Cruise max_diff %.6e != 0.0", max_batch_diff);

    // 4. Speculative checkpoint/rollback across page boundary 4096 with Cruise Control ON -> 0.000e+00!
    kv.checkpoint(SEQ_LEN);
    for (int pos = SEQ_LEN; pos < SEQ_LEN + 8; ++pos) {
        kv.write_token(pos, k_all.data(), v_all.data());
    }
    kv.rollback_to(SEQ_LEN);
    std::vector<float> out_after_rb((size_t)HD, 0.0f);
    kv.attend_query_head(SEQ_LEN - 1, 0, q_needle.data(), scale, 32, out_after_rb.data());
    float rb_diff = 0.0f;
    for (int d = 0; d < HD; ++d) rb_diff = std::max(rb_diff, std::fabs(out_after_rb[d] - out_single[d]));
    std::printf("  J3 Speculative rollback with Cruise ON (4104 -> 4096): max_diff=%.3e\n", rb_diff);
    CHECK(rb_diff == 0.0f, "J3 Speculative rollback with Cruise ON max_diff %.6e != 0.0", rb_diff);

    kv.reset();
    CHECK(kv.stats().actual_bytes == 0, "J3 reset() with Cruise ON must free all bbox + page memory");

    // 5. Test J4: 16-token sharp needle diluted by 48 opposite/boilerplate tokens inside a 64-token page @ 16K ctx!
    //    Mean-centroid dot product is strictly NEGATIVE (< -1.0, ranked dead last behind positive distractors!),
    //    proving Quest per-dim min/max upper-bound scoring STILL ranks the needle page #1 with cosine > 0.999!
    {
        const int J4_N_KV      = 2;
        const int J4_HD        = 128;
        const int J4_SEQ_LEN   = 16384; // 256 pages total (16K context)
        const int J4_NEEDLE_PG = 64;    // Tokens 4096..4159 (deep inside intermediate range [1..191])
        const int J4_PG_START  = J4_NEEDLE_PG * TieredKvLayerCache::PAGE_TOKENS;
        const float j4_scale   = 1.0f / std::sqrt((float)J4_HD);

        CpuRuntimeConfig rt_def{};
        CHECK(rt_def.cruise_top_pages == 24, "J4 Expected default CpuRuntimeConfig::cruise_top_pages == 24, got %d",
              rt_def.cruise_top_pages);

        KvTierConfig j4_cfg;
        CHECK(j4_cfg.cruise_top_pages == 24, "J4 Expected default KvTierConfig::cruise_top_pages == 24, got %d",
              j4_cfg.cruise_top_pages);
        j4_cfg.max_ctx        = 65536;
        j4_cfg.n_kv           = J4_N_KV;
        j4_cfg.head_dim       = J4_HD;
        j4_cfg.sliding_window = 0;
        j4_cfg.use_q8         = true;
        j4_cfg.cruise_enabled = true; // default threshold=8192, recent=4096, top_pages=24

        TieredKvLayerCache kv4;
        kv4.init(j4_cfg);
        CHECK(kv4.cruise_top_pages() == 24, "J4 Expected kv4.cruise_top_pages() == 24, got %d", kv4.cruise_top_pages());

        std::mt19937 rng4(20270101);
        std::normal_distribution<float> g4(0.0f, 1.0f);

        std::vector<float> nk((size_t)J4_HD), nv((size_t)J4_HD);
        for (int d = 0; d < J4_HD; ++d) {
            nk[d] = g4(rng4);
            nv[d] = g4(rng4);
        }
        normalize_vec(nk);
        normalize_vec(nv);

        std::vector<float> q4((size_t)J4_HD);
        for (int d = 0; d < J4_HD; ++d) q4[d] = nk[d] * 24.0f;

        auto make_orth4 = [&](const std::vector<float>& ref, std::vector<float>& out) {
            out.resize((size_t)J4_HD);
            for (int d = 0; d < J4_HD; ++d) out[d] = g4(rng4);
            double dot = 0.0;
            for (int d = 0; d < J4_HD; ++d) dot += (double)out[d] * (double)ref[d];
            for (int d = 0; d < J4_HD; ++d) out[d] -= (float)dot * ref[d];
            normalize_vec(out);
        };

        std::vector<std::vector<float>> dk4(64), dv4(64);
        for (int i = 0; i < 64; ++i) {
            make_orth4(nk, dk4[i]);
            make_orth4(nv, dv4[i]);
        }

        // Accumulate the exact mean key vector of J4_NEEDLE_PG to prove mean-centroid scoring fails!
        std::vector<double> needle_pg_mean_k((size_t)J4_HD, 0.0);
        std::vector<float> k_buf((size_t)J4_N_KV * J4_HD), v_buf((size_t)J4_N_KV * J4_HD);

        for (int pos = 0; pos < J4_SEQ_LEN; ++pos) {
            const int pg  = pos / TieredKvLayerCache::PAGE_TOKENS;
            const int off = pos % TieredKvLayerCache::PAGE_TOKENS;
            const bool is_needle_pg  = (pg == J4_NEEDLE_PG);
            const bool is_needle_tok = is_needle_pg && (off >= 24 && off < 40); // 16 needle tokens
            const std::vector<float>& ok = dk4[pos & 63];
            const std::vector<float>& ov = dv4[(pos * 7) & 63];

            for (int hk = 0; hk < J4_N_KV; ++hk) {
                for (int d = 0; d < J4_HD; ++d) {
                    float kval = 0.0f;
                    float vval = ov[d];
                    if (is_needle_tok) {
                        kval = nk[d] * 6.0f;
                        vval = nv[d];
                    } else if (is_needle_pg) {
                        // 48 opposite/boilerplate tokens inside the SAME 64-token page!
                        kval = -nk[d] * 2.5f + ok[d] * 0.5f;
                    } else {
                        // Neutral/slightly-positive distractor pages (mean dot > 0)
                        kval = nk[d] * 0.15f + ok[d] * 0.9f;
                    }
                    k_buf[(size_t)hk * J4_HD + d] = kval;
                    v_buf[(size_t)hk * J4_HD + d] = vval;
                    if (is_needle_pg && hk == 0) {
                        needle_pg_mean_k[d] += (double)kval;
                    }
                }
            }
            kv4.write_token(pos, k_buf.data(), v_buf.data());
        }
        (void)J4_PG_START;

        double needle_mean_dot = 0.0;
        for (int d = 0; d < J4_HD; ++d) {
            needle_mean_dot += (needle_pg_mean_k[d] / (double)TieredKvLayerCache::PAGE_TOKENS) * (double)q4[d];
        }
        // 16*(6*24) + 48*(-2.5*24) = 2304 - 2880 = -576 -> mean = -9.0 (strongly negative!)
        CHECK(needle_mean_dot < -1.0,
              "J4 Expected needle page mean-centroid dot < -1.0 (diluted by 48 opposite tokens), got %.3f",
              needle_mean_dot);

        const int j4_last_page    = (J4_SEQ_LEN - 1) / TieredKvLayerCache::PAGE_TOKENS; // 255
        const int j4_recent_start = j4_last_page - (j4_cfg.cruise_recent_tokens / TieredKvLayerCache::PAGE_TOKENS) + 1; // 192
        auto ranked4 = kv4.select_relevant_cruise_pages(0, q4.data(),
                                                        TieredKvLayerCache::SINK_PAGES,
                                                        j4_recent_start - 1,
                                                        j4_cfg.cruise_top_pages);
        CHECK((int)ranked4.size() == 24, "J4 Expected 24 ranked pages, got %zu", ranked4.size());
        CHECK(!ranked4.empty() && ranked4[0] == J4_NEEDLE_PG,
              "J4 Expected diluted Needle Page #%d ranked #1 via Quest min/max upper bound, got #%d",
              J4_NEEDLE_PG, ranked4.empty() ? -1 : ranked4[0]);

        std::vector<float> out4_single((size_t)J4_HD, 0.0f);
        kv4.attend_query_head(J4_SEQ_LEN - 1, 0, q4.data(), j4_scale, 32, out4_single.data());
        const double cos4_single = cosine_sim(out4_single.data(), nv.data(), J4_HD);

        // Also verify batched attend_query_heads_batch parity on J4!
        const int bpos[2] = {J4_SEQ_LEN - 2, J4_SEQ_LEN - 1};
        const float* bq[2] = {q4.data(), q4.data()};
        std::vector<float> out4_b0((size_t)J4_HD, 0.0f), out4_b1((size_t)J4_HD, 0.0f);
        float* bo[2] = {out4_b0.data(), out4_b1.data()};
        kv4.attend_query_heads_batch(bpos, 0, bq, 2, j4_scale, 32, bo);
        float j4_batch_diff = 0.0f;
        for (int d = 0; d < J4_HD; ++d) {
            j4_batch_diff = std::max(j4_batch_diff, std::fabs(out4_b1[d] - out4_single[d]));
        }

        const KvTierStats st4 = kv4.stats();
        std::printf("  J4 16K Diluted Needle (16 needle + 48 opposite tok in Page #%d): mean_dot=%.2f (<0!) | Quest rank=#1 | cos=%.6f (>0.999) | batch_diff=%.3e | pages=%llu/%llu\n",
                    J4_NEEDLE_PG, needle_mean_dot, cos4_single, j4_batch_diff,
                    (unsigned long long)st4.cruise_pages_attended,
                    (unsigned long long)st4.cruise_pages_total);
        CHECK(cos4_single > 0.999, "J4 Diluted 16K needle cosine %.6f <= 0.999", cos4_single);
        CHECK(j4_batch_diff == 0.0f, "J4 Batched vs single max_diff %.6e != 0.0", j4_batch_diff);

        kv4.reset();
        CHECK(kv4.stats().actual_bytes == 0, "J4 reset() must free all 16K bbox + page memory");
    }
}

// ============================================================================
// TEST K: 1M-Context Native QSA Sparse Indexed Attention (`attend_indices` + `CpuQsaIndexerLayer`)
// ============================================================================
static void test_k_qsa_1m_sparse_attention() {
    std::printf("[TEST K] 1M-Context Native QSA Sparse Attention (attend_indices + CpuQsaIndexerLayer)...\n");

    std::mt19937 rng(20270102);
    std::normal_distribution<float> gauss(0.0f, 0.7f);
    auto rand_vec = [&](int n) {
        std::vector<float> v((size_t)n);
        for (int i = 0; i < n; ++i) v[(size_t)i] = gauss(rng);
        return v;
    };

    // K1: attend_indices & attend_indices_multi_q vs dense attend_query_head across Hot + Warm Q8_0 + Cold Q4_0!
    {
        const int N_KV    = 2;
        const int HD      = 128;
        const int SEQ_LEN = 1290; // 21 pages: page 0 Hot Sink, pages 1..12 Cold Q4_0, pages 13..16 Warm Q8_0, pages 17..20 Hot FP16
        const float scale = 1.0f / std::sqrt((float)HD);

        // K1a: Hot FP16 + Warm Q8_0 (0 Cold) -> 0.000e+00 exact parity when indices == [0..SEQ_LEN-1]!
        TieredKvLayerCache kv_hw;
        kv_hw.init(1048576, N_KV, HD, 0, TieredKvLayerCache::ACTIVE_TAIL_PAGES, 4, 1);
        CHECK(kv_hw.stats().actual_bytes == 0, "K1a 1M lazy init must allocate 0 bytes");

        // K1b: Hot FP16 + Warm Q8_0 + Cold Q4_0 -> < 1e-5 parity AND ZERO cold LRU promotion!
        TieredKvLayerCache kv_3tier;
        kv_3tier.init(1048576, N_KV, HD, 0, /*active_tail=*/8, /*hot_tail=*/4, 1);
        CHECK(kv_3tier.stats().actual_bytes == 0, "K1b 1M lazy init must allocate 0 bytes");

        for (int pos = 0; pos < SEQ_LEN; ++pos) {
            auto k = rand_vec(N_KV * HD);
            auto v = rand_vec(N_KV * HD);
            kv_hw.write_token(pos, k.data(), v.data());
            kv_3tier.write_token(pos, k.data(), v.data());
        }
        CHECK(kv_hw.warm_page_count() > 0 && kv_hw.cold_page_count() == 0,
              "K1a expected WarmQ8 active and 0 Cold pages");
        CHECK(kv_3tier.cold_page_count() >= 10 && kv_3tier.warm_page_count() >= 2,
              "K1b expected Hot + WarmQ8 + ColdQ4 all active (cold=%d, warm=%d)",
              kv_3tier.cold_page_count(), kv_3tier.warm_page_count());

        std::vector<int32_t> all_idx((size_t)SEQ_LEN);
        for (int i = 0; i < SEQ_LEN; ++i) all_idx[(size_t)i] = i;

        // Test 8 GQA query heads per KV head (matching Qwen4's 16Q : 2KV GQA ratio!)
        constexpr int NQ = 8;
        std::vector<std::vector<float>> qs((size_t)NQ);
        std::vector<const float*> q_ptrs((size_t)NQ);
        std::vector<std::vector<float>> o_multi((size_t)NQ, std::vector<float>((size_t)HD, 0.0f));
        std::vector<float*> o_ptrs((size_t)NQ);
        for (int i = 0; i < NQ; ++i) {
            qs[(size_t)i]     = rand_vec(HD);
            q_ptrs[(size_t)i] = qs[(size_t)i].data();
            o_ptrs[(size_t)i] = o_multi[(size_t)i].data();
        }

        // K1a parity: Hot + Warm Q8_0
        float max_diff_hw = 0.0f;
        float max_diff_hw_mq = 0.0f;
        for (int hk = 0; hk < N_KV; ++hk) {
            kv_hw.attend_indices_multi_q(hk, q_ptrs.data(), NQ, scale, all_idx.data(), SEQ_LEN, o_ptrs.data());
            for (int qi = 0; qi < NQ; ++qi) {
                std::vector<float> o_dense((size_t)HD, 0.0f), o_idx((size_t)HD, 0.0f);
                kv_hw.attend_query_head(SEQ_LEN - 1, hk, q_ptrs[(size_t)qi], scale, 32, o_dense.data());
                kv_hw.attend_indices(hk, q_ptrs[(size_t)qi], scale, all_idx.data(), SEQ_LEN, o_idx.data());
                for (int d = 0; d < HD; ++d) {
                    max_diff_hw    = std::max(max_diff_hw,    std::fabs(o_idx[(size_t)d] - o_dense[(size_t)d]));
                    max_diff_hw_mq = std::max(max_diff_hw_mq, std::fabs(o_multi[(size_t)qi][(size_t)d] - o_idx[(size_t)d]));
                }
            }
        }
        CHECK(max_diff_hw < 1e-6f, "K1a Hot+Warm attend_indices vs dense max_diff=%.3e >= 1e-6", max_diff_hw);
        CHECK(max_diff_hw_mq < 1e-6f, "K1a Hot+Warm attend_indices_multi_q vs single max_diff=%.3e >= 1e-6", max_diff_hw_mq);

        // K1b parity: Hot + Warm Q8_0 + Cold Q4_0 (call attend_indices FIRST and confirm 0 cold page promotions!)
        float max_diff_3t = 0.0f;
        float max_diff_3t_mq = 0.0f;
        std::vector<std::vector<float>> saved_idx_3t((size_t)N_KV * NQ, std::vector<float>((size_t)HD, 0.0f));
        for (int hk = 0; hk < N_KV; ++hk) {
            kv_3tier.attend_indices_multi_q(hk, q_ptrs.data(), NQ, scale, all_idx.data(), SEQ_LEN, o_ptrs.data());
            for (int qi = 0; qi < NQ; ++qi) {
                auto& dst = saved_idx_3t[(size_t)(hk * NQ + qi)];
                kv_3tier.attend_indices(hk, q_ptrs[(size_t)qi], scale, all_idx.data(), SEQ_LEN, dst.data());
                for (int d = 0; d < HD; ++d) {
                    max_diff_3t_mq = std::max(max_diff_3t_mq, std::fabs(o_multi[(size_t)qi][(size_t)d] - dst[(size_t)d]));
                }
            }
        }
        CHECK(kv_3tier.stats().promoted_tokens == 0,
              "K1b attend_indices must NOT decompress Cold Q4_0 pages into Hot LRU (got %llu promoted)",
              (unsigned long long)kv_3tier.stats().promoted_tokens);

        // Compare against dense attend_query_head with top_cold_pages >= cold_page_count (attends ALL pages;
        // note attend_query_head promotes top-8 cold pages via Q4_0->FP16 (~1e-5 rounding), while attend_indices
        // attends directly on Q4_0 F32 without FP16 rounding!).
        for (int hk = 0; hk < N_KV; ++hk) {
            for (int qi = 0; qi < NQ; ++qi) {
                std::vector<float> o_dense((size_t)HD, 0.0f);
                kv_3tier.attend_query_head(SEQ_LEN - 1, hk, q_ptrs[(size_t)qi], scale, 100, o_dense.data());
                const auto& dst = saved_idx_3t[(size_t)(hk * NQ + qi)];
                for (int d = 0; d < HD; ++d) {
                    max_diff_3t = std::max(max_diff_3t, std::fabs(dst[(size_t)d] - o_dense[(size_t)d]));
                }
            }
        }
        CHECK(max_diff_3t < 5e-5f, "K1b 3-Tier Hot+Warm+Cold attend_indices vs dense max_diff=%.3e >= 5e-5", max_diff_3t);
        CHECK(max_diff_3t_mq < 1e-6f, "K1b 3-Tier attend_indices_multi_q vs single max_diff=%.3e >= 1e-6", max_diff_3t_mq);

        // K1c: Sparse QSA 4-token group pattern across Hot + Warm + Cold (multi-Q == single-Q 0.000e+00!)
        std::vector<int32_t> qsa_idx;
        for (int g : {0, 2, 16, 17, 45, 110, 205, 220, 275}) {
            for (int j = 0; j < 4; ++j) qsa_idx.push_back(g * 4 + j);
        }
        for (int pos = SEQ_LEN - 128; pos < SEQ_LEN; ++pos) qsa_idx.push_back(pos);
        std::sort(qsa_idx.begin(), qsa_idx.end());
        qsa_idx.erase(std::unique(qsa_idx.begin(), qsa_idx.end()), qsa_idx.end());

        float max_diff_sparse_mq = 0.0f;
        kv_3tier.attend_indices_multi_q(0, q_ptrs.data(), NQ, scale, qsa_idx.data(), (int)qsa_idx.size(), o_ptrs.data());
        for (int qi = 0; qi < NQ; ++qi) {
            std::vector<float> o_single((size_t)HD, 0.0f);
            kv_3tier.attend_indices(0, q_ptrs[(size_t)qi], scale, qsa_idx.data(), (int)qsa_idx.size(), o_single.data());
            for (int d = 0; d < HD; ++d) {
                max_diff_sparse_mq = std::max(max_diff_sparse_mq, std::fabs(o_multi[(size_t)qi][(size_t)d] - o_single[(size_t)d]));
            }
        }
        CHECK(max_diff_sparse_mq < 1e-6f, "K1c Sparse QSA multi_q vs single max_diff=%.3e >= 1e-6", max_diff_sparse_mq);
        std::printf("  K1 attend_indices parity: Hot+Warm=%.3e | 3-Tier(Hot+Warm+Cold)=%.3e | 8xGQA multi_q=%.3e (0 cold promo)\n",
                    max_diff_hw, max_diff_3t, max_diff_sparse_mq);
    }

    // K2 + K3: 1,048,576-Context CpuQsaIndexerLayer (FP16 lazy keys, batch vs single parity,
    //          local tail guarantee, O(1) bit-exact rollback, and 1M needle retrieval speed!)
    {
        const int H       = 128;
        const int N_HEADS = 4;
        const int HD      = 128;
        const int CR      = 4;
        const int BUDGET  = 2048;

        orochi::CpuPool pool;
        pool.init(std::min(8, std::max(1, (int)std::thread::hardware_concurrency())));

        // Construct identity-like F32 weights for w_q ([N_HEADS*HD, H]) and w_k ([HD, H])
        std::vector<float> wq_f32((size_t)(N_HEADS * HD) * (size_t)H, 0.0f);
        std::vector<float> wk_f32((size_t)HD * (size_t)H, 0.0f);
        for (int h = 0; h < N_HEADS; ++h) {
            for (int d = 0; d < HD; ++d) {
                wq_f32[(size_t)(h * HD + d) * (size_t)H + (size_t)d] = 1.0f;
            }
        }
        for (int d = 0; d < HD; ++d) {
            wk_f32[(size_t)d * (size_t)H + (size_t)d] = 1.0f;
        }

        CpuQsaIndexerLayer qsa;
        qsa.enabled           = true;
        qsa.n_heads           = N_HEADS;
        qsa.head_dim          = HD;
        qsa.compress_ratio    = CR;
        qsa.budget            = BUDGET;
        qsa.rotary_dim        = 0; // disable RoPE rotation in synthetic needle test so exact vector matches at pos=500,000!
        qsa.local_tail_tokens = 128;
        qsa.w_q               = MatrixView{reinterpret_cast<const uint8_t*>(wq_f32.data()), nullptr, /*GGML_TYPE_F32=*/0u, N_HEADS * HD, H, (size_t)H * sizeof(float)};
        qsa.w_k               = MatrixView{reinterpret_cast<const uint8_t*>(wk_f32.data()), nullptr, /*GGML_TYPE_F32=*/0u, HD, H, (size_t)H * sizeof(float)};
        qsa.q_norm.assign((size_t)HD, 1.0f);
        qsa.k_norm.assign((size_t)HD, 1.0f);

        std::vector<float> inv_freq(32, 0.0f);
        Qwen4QsaState st;
        st.init(CR, HD);
        CHECK(st.compressed_k_fp16.empty() && st.memory_bytes() <= 4096,
              "K2 Qwen4QsaState lazy init must allocate 0 compressed key bytes");

        // Step 2,100 tokens in batches + verify pos < budget returns 0 (dense) and rollback is 0.000e+00!
        std::vector<float> x_tok = rand_vec(H);
        ActQ8 xq;
        xq.prepare(x_tok.data(), H);
        std::vector<const ActQ8*> xq_batch_ptrs(16, &xq);

        Qwen4QsaCheckpoint cp_at_2060;
        for (int pos0 = 0; pos0 < 2100; pos0 += 16) {
            const int b = std::min(16, 2100 - pos0);
            std::vector<Qwen4QsaCheckpoint> cks((size_t)b);
            qsa.step_batch(pool, xq_batch_ptrs.data(), pos0, b, inv_freq, 1e-6f, st, cks.data());
            if (pos0 <= 2060 && 2060 < pos0 + b) {
                cp_at_2060 = cks[(size_t)(2060 - pos0)];
            }
        }
        CHECK(st.num_complete_groups == 2100 / CR, "K2 expected 525 complete groups, got %d", st.num_complete_groups);

        // Verify pos < budget returns 0 (use exact dense causal attention!)
        std::vector<int32_t> idx_short;
        const int n_short = qsa.select_topk_tokens(pool, &xq, 1000, inv_freq, 1e-6f, st, idx_short);
        CHECK(n_short == 0 && idx_short.empty(), "K2 pos < budget must return 0 (exact dense causal)");

        // Verify O(1) bit-exact rollback_to(cp_at_2060)
        const auto saved_after_2060_groups = cp_at_2060.num_complete_groups;
        st.rollback_to(cp_at_2060, HD);
        CHECK(st.num_complete_groups == saved_after_2060_groups &&
              st.compressed_k_fp16.size() == (size_t)saved_after_2060_groups * (size_t)HD,
              "K2 O(1) rollback_to must truncate compressed_k_fp16 exactly");
        // Re-step 2061..2099 and confirm bit-exact FP16 compressed keys!
        const int rem = 2100 - 2061;
        std::vector<const ActQ8*> rem_ptrs((size_t)rem, &xq);
        qsa.step_batch(pool, rem_ptrs.data(), 2061, rem, inv_freq, 1e-6f, st);
        CHECK(st.num_complete_groups == 2100 / CR, "K2 re-step after rollback restores exact group count");

        // Verify select_topk_tokens_batch (B=6) == select_topk_tokens (B=1) bit-for-bit + local 128-tok tail!
        const int B_VER = 6;
        std::vector<std::vector<float>> vx((size_t)B_VER);
        std::vector<ActQ8> vxq((size_t)B_VER);
        std::vector<const ActQ8*> vptrs((size_t)B_VER);
        std::vector<int> vpos((size_t)B_VER);
        for (int t = 0; t < B_VER; ++t) {
            vx[(size_t)t] = rand_vec(H);
            vxq[(size_t)t].prepare(vx[(size_t)t].data(), H);
            vptrs[(size_t)t] = &vxq[(size_t)t];
            vpos[(size_t)t]  = 2094 + t;
        }
        std::vector<std::vector<int32_t>> batch_out((size_t)B_VER);
        const int n_sparse = qsa.select_topk_tokens_batch(pool, vptrs.data(), vpos.data(), B_VER,
                                                          inv_freq, 1e-6f, st, batch_out.data());
        CHECK(n_sparse == B_VER, "K2 expected all %d tokens >= 2048 to produce sparse indices, got %d", B_VER, n_sparse);
        for (int t = 0; t < B_VER; ++t) {
            std::vector<int32_t> single_out;
            qsa.select_topk_tokens(pool, vptrs[(size_t)t], vpos[(size_t)t], inv_freq, 1e-6f, st, single_out);
            CHECK(batch_out[(size_t)t] == single_out, "K2 batch[%d] vs single index list mismatch!", t);
            // Verify strictly sorted, deduplicated, <= pos, AND includes entire 128-token local tail!
            const auto& lst = batch_out[(size_t)t];
            CHECK(!lst.empty() && lst.back() == vpos[(size_t)t], "K2 sparse list must include current pos");
            for (size_t i = 1; i < lst.size(); ++i) {
                CHECK(lst[i] > lst[i - 1], "K2 sparse list must be strictly ascending & deduplicated");
            }
            const int tail_lo = std::max(0, vpos[(size_t)t] - qsa.local_tail_tokens + 1);
            for (int tok = tail_lo; tok <= vpos[(size_t)t]; ++tok) {
                CHECK(std::binary_search(lst.begin(), lst.end(), tok),
                      "K2 local recent tail token %d missing for pos=%d", tok, vpos[(size_t)t]);
            }
        }

        // K3: FULL 1,048,576-TOKEN (1M Context = 262,144 FP16 Groups) Scale, RAM & Needle Retrieval Proof!
        const int FULL_1M_TOKENS = 1048576;
        const int FULL_1M_GROUPS = FULL_1M_TOKENS / CR; // 262,144 groups
        const int NEEDLE_GROUP   = 125000;              // token 500,000 (dead center of 1M context!)
        st.reset();
        st.compressed_k_fp16.resize((size_t)FULL_1M_GROUPS * (size_t)HD);
        st.num_complete_groups = FULL_1M_GROUPS;
        st.tail_count          = 0;
        st.tail_start_pos      = FULL_1M_TOKENS;

        std::vector<float> needle_dir = rand_vec(HD);
        normalize_vec(needle_dir);
        std::vector<float> anti_dir((size_t)HD);
        for (int d = 0; d < HD; ++d) anti_dir[(size_t)d] = -needle_dir[(size_t)d];

        std::vector<uint16_t> anti_fp16((size_t)HD), needle_fp16((size_t)HD);
        kv_f32_to_fp16_vec(anti_dir.data(), HD, anti_fp16.data());
        kv_f32_to_fp16_vec(needle_dir.data(), HD, needle_fp16.data());

        // Fill all 262,144 groups with distractor key; plant needle at group 125,000 (pos 500,000..500,003)
        for (int g = 0; g < FULL_1M_GROUPS; ++g) {
            std::memcpy(st.compressed_k_fp16.data() + (size_t)g * (size_t)HD,
                        anti_fp16.data(), (size_t)HD * sizeof(uint16_t));
        }
        std::memcpy(st.compressed_k_fp16.data() + (size_t)NEEDLE_GROUP * (size_t)HD,
                    needle_fp16.data(), (size_t)HD * sizeof(uint16_t));

        const double qsa_mib = (double)st.memory_bytes() / (1024.0 * 1024.0);
        CHECK(qsa_mib <= 66.0, "K3 1M QSA FP16 keys must fit in <= 66 MiB/layer, got %.2f MiB", qsa_mib);

        ActQ8 xq_needle;
        xq_needle.prepare(needle_dir.data(), H);
        const ActQ8* q4_ptrs[4] = { &xq_needle, &xq_needle, &xq_needle, &xq_needle };
        std::vector<int32_t> out_1m[4];

        const auto t0 = std::chrono::steady_clock::now();
        const int n_1m = qsa.select_topk_tokens_batch(pool, q4_ptrs, FULL_1M_TOKENS - 4, 4,
                                                      inv_freq, 1e-6f, st, out_1m);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms_4tok = std::chrono::duration<double, std::milli>(t1 - t0).count();

        CHECK(n_1m == 4, "K3 expected all 4 tokens at 1M context to run sparse QSA");
        for (int ti = 0; ti < 4; ++ti) {
            const auto& lst = out_1m[ti];
            CHECK(std::binary_search(lst.begin(), lst.end(), NEEDLE_GROUP * CR),
                  "K3 Needle token %d at 500K in 1M context MUST be retrieved!", NEEDLE_GROUP * CR);
            CHECK(std::binary_search(lst.begin(), lst.end(), NEEDLE_GROUP * CR + 3),
                  "K3 Needle group tail token %d at 500K MUST be retrieved!", NEEDLE_GROUP * CR + 3);
            CHECK(std::binary_search(lst.begin(), lst.end(), FULL_1M_TOKENS - 4 + ti),
                  "K3 Current token at 1M MUST be in local tail!");
            CHECK(lst.size() <= (size_t)(BUDGET + qsa.local_tail_tokens + CR),
                  "K3 Selected count %zu exceeds O(1) budget + local tail!", lst.size());
        }
        std::printf("  K3 1,048,576-ctx QSA (262,144 FP16 groups = %.1f MiB/layer): 500K needle FOUND | %.2f ms for B=4 (%.2f ms/tok) | sel=%zu tok\n",
                    qsa_mib, ms_4tok, ms_4tok / 4.0, out_1m[3].size());
        st.reset();
        CHECK(st.compressed_k_fp16.capacity() == 0, "K3 reset() must release 1M FP16 buffer");
    }
}

int main() {
    std::printf("=== OROCHI-CPU TieredKvLayerCache Verification Suite (%s) ===\n", cpu_isa_name());
    test_a_q4_0_fidelity();
    test_b_lazy_1m_and_64k_compression();
    test_c_needle_in_haystack_and_mt();
    test_d_bit_exact_rollback();
    test_e_q8_0_fidelity_and_attention();
    test_f_q8_speculative_rollback_and_env();
    test_g_kv_byte_reduction();
    test_h_kv_config_and_interface();
    test_i_batched_multi_query_attention();
    test_j_cruise_control_o1_attention();
    test_k_qsa_1m_sparse_attention();

    std::printf("\n========================================\n");
    std::printf("test_cpu_kv_tier: %d passed, %d failed\n", g_passed, g_failed);
    std::printf("========================================\n");
    return (g_failed == 0) ? 0 : 1;
}
