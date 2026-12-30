// lm_sampler.inc — Two-stage LM head projection and top-k/top-p/min-p token sampling
    int cpu_lm_sample_slot(const float* x, const float* precomputed_scores,
                           float use_temp, int use_top_k, float use_top_p,
                           float use_rep_pen, float use_pres_pen, float use_min_p,
                           std::vector<int>& slot_recent, std::mt19937_64& slot_rng) {
        const auto& C = model.cfg;
        int H = C.hidden_size, V = C.vocab_size;
        const float* sc_buf = precomputed_scores;
        if (!sc_buf && model.lm_col_i8.empty()) {
            // Defensive exact BF16 fallback if Stage-1 INT8 table was freed (never dereference null lm_col_i8!)
            const uint16_t* lmp = model.lm_bf16_ptr();
            pool.run([&](int tid, int nt) {
                int v0 = (tid * V) / nt, v1 = ((tid + 1) * V) / nt;
                for (int v = v0; v < v1; ++v) {
                    const uint16_t* row = lmp + (size_t)v * H;
                    float acc = 0.0f;
                    for (int i = 0; i < H; ++i) acc += bf16_to_f32(row[i]) * x[i];
                    lm_scores[v] = acc;
                }
            });
            sc_buf = lm_scores.data();
        }
        if (!sc_buf) {
            int max_c = std::min(H, in_spec_draft ? 384 : ((V > 200000) ? ((H > 5120) ? 1536 : 1024) : 640));
            int min_c = std::min(max_c, in_spec_draft ? std::min(lm_c_act, 256) : ((V > 200000) ? ((H > 5120) ? 768 : 512) : lm_c_act));
            struct Chan { float ax; int idx; };
            std::vector<Chan> ch(H);
            double tot_e = 1e-12;
            for (int i = 0; i < H; ++i) { float v = x[i]; tot_e += (double)v * (double)v; ch[i] = {std::fabs(v), i}; }
            std::partial_sort(ch.begin(), ch.begin() + max_c, ch.end(), [](const Chan& a, const Chan& b){ return a.ax > b.ax; });
            int C_ACT = min_c;
            if (!in_spec_draft) {
                double cum_e = 0.0;
                double e_tgt = (V > 200000) ? 0.90 : 0.72;
                for (int i = 0; i < max_c; ++i) {
                    cum_e += (double)ch[i].ax * (double)ch[i].ax;
                    if (i + 1 >= min_c && cum_e >= e_tgt * tot_e) { C_ACT = i + 1; break; }
                    C_ACT = i + 1;
                }
            }
            if (const char* ec = std::getenv("OROCHI_LM_C_ACT")) C_ACT = std::max(64, std::min(H, std::atoi(ec)));
            std::vector<int> act_idx(C_ACT);
            std::vector<float> act_w(C_ACT);
            for (int i = 0; i < C_ACT; ++i) { int c = ch[i].idx; act_idx[i] = c; act_w[i] = x[c] * model.lm_col_sc[c]; }
            const int TILE = 4096;
            int n_tiles = (V + TILE - 1) / TILE;
            pool.run([&](int tid, int nt) {
                for (int tile = tid; tile < n_tiles; tile += nt) {
                    int v0 = tile * TILE, vn = std::min(TILE, V - v0);
                    float* out = lm_scores.data() + v0;
                    std::memset(out, 0, (size_t)vn * 4);
                    if (runtime_has_avx512f()) {
                        lm_stage1_tile_avx512(model.lm_col_i8.data(), (size_t)V, v0, vn, act_idx.data(), act_w.data(), C_ACT, out);
                    } else {
                        for (int k = 0; k < C_ACT; ++k) {
                            const int8_t* col = model.lm_col_i8.data() + (size_t)act_idx[k] * V + v0;
                            int j = 0;
                            __m256 vw = _mm256_set1_ps(act_w[k]);
                            for (; j + 8 <= vn; j += 8) {
                                __m128i b8 = _mm_loadl_epi64((const __m128i*)(col + j));
                                __m256 f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
                                _mm256_storeu_ps(out + j, _mm256_fmadd_ps(f32, vw, _mm256_loadu_ps(out + j)));
                            }
                            for (; j < vn; ++j) out[j] += (float)col[j] * act_w[k];
                        }
                    }
                }
            });
            sc_buf = lm_scores.data();
        }
        const bool from_gpu_lm = (precomputed_scores != nullptr);
        const int K_RERANK = in_spec_draft ? 128 : (from_gpu_lm ? (gpu_lm_is_s2 ? 128 : 48) : ((V > 200000) ? 2048 : 512));
        const int K_LOC = in_spec_draft ? 32 : (from_gpu_lm ? (gpu_lm_is_s2 ? 48 : 16) : ((V > 200000) ? 256 : 96));
        std::vector<std::vector<std::pair<float, int>>> tl_top(pool.n_threads);
        pool.run([&](int tid, int nt) {
            auto& lt = tl_top[tid]; lt.reserve(K_LOC + 1);
            float mv = -1e30f;
            __m256 vmv = _mm256_set1_ps(mv);
            const int BLK = 256;
            for (int vb = tid * BLK; vb < V; vb += nt * BLK) {
                int ve = std::min(V, vb + BLK);
                int v = vb;
                if ((int)lt.size() == K_LOC) {
                    for (; v + 8 <= ve; v += 8) {
                        __m256 sv = _mm256_loadu_ps(sc_buf + v);
                        int mask = _mm256_movemask_ps(_mm256_cmp_ps(sv, vmv, _CMP_GT_OQ));
                        if (!mask) continue;
                        while (mask) {
                            int bit = __builtin_ctz(mask);
                            mask &= mask - 1;
                            int idx = v + bit;
                            float sc = sc_buf[idx];
                            if (sc > mv) {
                                std::pop_heap(lt.begin(), lt.end(), std::greater<>());
                                lt.back() = {sc, idx};
                                std::push_heap(lt.begin(), lt.end(), std::greater<>());
                                mv = lt.front().first;
                                vmv = _mm256_set1_ps(mv);
                            }
                        }
                    }
                }
                for (; v < ve; ++v) {
                    float sc = sc_buf[v];
                    if ((int)lt.size() < K_LOC) {
                        lt.push_back({sc, v});
                        if ((int)lt.size() == K_LOC) {
                            std::make_heap(lt.begin(), lt.end(), std::greater<>());
                            mv = lt.front().first;
                            vmv = _mm256_set1_ps(mv);
                        }
                    } else if (sc > mv) {
                        std::pop_heap(lt.begin(), lt.end(), std::greater<>());
                        lt.back() = {sc, v};
                        std::push_heap(lt.begin(), lt.end(), std::greater<>());
                        mv = lt.front().first;
                        vmv = _mm256_set1_ps(mv);
                    }
                }
            }
        });
        std::vector<std::pair<float, int>> top; top.reserve((size_t)pool.n_threads * K_LOC);
        for (int t = 0; t < pool.n_threads; ++t) top.insert(top.end(), tl_top[t].begin(), tl_top[t].end());
        if ((int)top.size() > K_RERANK) {
            std::nth_element(top.begin(), top.begin() + K_RERANK, top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            top.resize(K_RERANK);
        }
        // Unconditionally include EOS tokens (and core syntax/ASCII when on CPU Stage-1) in exact BF16 rerank
        {
            auto ensure_pin = [&](int vid) {
                if (vid < 0 || vid >= V) return;
                for (const auto& pr : top) if (pr.second == vid) return;
                top.push_back({sc_buf[vid], vid});
            };
            // Pin core syntax + special channel/stop tokens on BOTH CPU Stage-1 and 2-bit GPU LM Head
            // so coarse 2-bit Stage-1 scores can never drop <|eom|>/<|start|>/<|message|> or key syntax before exact BF16 rerank!
            if (!from_gpu_lm || gpu_lm_is_s2) {
                if (!lm_pinned_ids.empty()) {
                    for (int vid : lm_pinned_ids) ensure_pin(vid);
                } else {
                    for (int v = 0; v < std::min(256, V); ++v) ensure_pin(v);
                }
            }
            for (int eid : C.eos_token_ids) ensure_pin(eid);
        }
        const uint16_t* lmp = model.lm_bf16_ptr();
        std::vector<float> exact_sc(top.size());
        pool.run([&](int tid, int nt) {
            for (size_t i = tid; i < top.size(); i += nt) {
                if (i + nt < top.size()) _mm_prefetch((const char*)(lmp + (size_t)top[i + nt].second * H), _MM_HINT_T0);
                const uint16_t* row = lmp + (size_t)top[i].second * H;
                if (runtime_has_avx512f()) {
                    exact_sc[i] = bf16_dot_avx512(row, x, H);
                } else {
                    __m256 acc = _mm256_setzero_ps();
                    for (int c = 0; c < H; c += 8) {
                        __m128i u16 = _mm_loadu_si128((const __m128i*)(row + c));
                        __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
                        acc = _mm256_fmadd_ps(_mm256_castsi256_ps(u32), _mm256_loadu_ps(x + c), acc);
                    }
                    exact_sc[i] = hsum256(acc);
                }
                if (C.logit_scale != 1.0f) {
                    exact_sc[i] *= C.logit_scale;
                }
                if (C.final_logit_softcapping > 0.0f) {
                    exact_sc[i] = C.final_logit_softcapping * std::tanh(exact_sc[i] / C.final_logit_softcapping);
                }
            }
        });
        if (!slot_recent.empty()) {
            size_t n_rec = slot_recent.size();
            if (use_rep_pen > 1.0f || use_pres_pen > 0.0f) {
                size_t ws = (n_rec > 192) ? (n_rec - 192) : 0;
                for (size_t i = 0; i < top.size(); ++i) {
                    int tid = top[i].second;
                    int cnt = 0;
                    for (size_t j = ws; j < n_rec; ++j) { if (slot_recent[j] == tid) cnt++; }
                    if (cnt > 0) {
                        if (use_rep_pen > 1.0f) {
                            if (exact_sc[i] > 0.0f) exact_sc[i] /= use_rep_pen; else exact_sc[i] *= use_rep_pen;
                        }
                        exact_sc[i] -= use_pres_pen;
                    }
                }
            }
            // Always-on micro-stutter guard (AAA and ABABAB)
            if (n_rec >= 3) {
                for (size_t i = 0; i < top.size(); ++i) {
                    int tid = top[i].second;
                    if (slot_recent[n_rec - 1] == tid && slot_recent[n_rec - 2] == tid && slot_recent[n_rec - 3] == tid) {
                        exact_sc[i] -= 100.0f;
                    }
                    if (n_rec >= 6 && slot_recent[n_rec - 2] == tid && slot_recent[n_rec - 4] == tid && slot_recent[n_rec - 6] == tid &&
                        slot_recent[n_rec - 1] == slot_recent[n_rec - 3] && slot_recent[n_rec - 3] == slot_recent[n_rec - 5]) {
                        exact_sc[i] -= 50.0f;
                    }
                }
            }
            // Strict Periodic Runaway Loop Guard ONLY:
            // Fires on 4x back-to-back exact 3..7-token stutters OR 3x back-to-back 8..128-token loops!
            if (n_rec >= 12) {
                for (int P = 3; P <= 128; ++P) {
                    int reps = (P < 8) ? 4 : 3;
                    if ((size_t)(reps * P) > n_rec) continue;
                    int eq = 0;
                    for (int k = 0; k < P; ++k) {
                        int t0 = slot_recent[n_rec - 1 - k];
                        bool all_eq = true;
                        for (int r = 1; r < reps; ++r) {
                            if (slot_recent[n_rec - 1 - k - r * P] != t0) { all_eq = false; break; }
                        }
                        if (all_eq) eq++;
                    }
                    // Strict exact match for P<12; at most 1 differing token for P>=12 (never fires on normal unit test boilerplate!)
                    int tol = (P < 12) ? 0 : 1;
                    if (eq >= P - tol) {
                        int ban_t = slot_recent[n_rec - P];
                        int ban_t2 = slot_recent[n_rec - 2 * P];
                        for (size_t i = 0; i < top.size(); ++i) {
                            if (top[i].second == ban_t || top[i].second == ban_t2) { exact_sc[i] -= 45.0f; }
                        }
                        break;
                    }
                }
            }
            // Code-Safe Global Verbatim Loop Guard (window 768, span >=48 tokens — closes 49..95 token blind spot!)
            if (n_rec >= 64) {
                size_t lws = (n_rec > 768) ? (n_rec - 768) : 0;
                int last_t = slot_recent[n_rec - 1];
                int mpos96[32]; int n_mp96 = 0;
                for (size_t q = lws + 47; q + 1 < n_rec; ++q) {
                    if (slot_recent[q] != last_t) continue;
                    int ml = 1;
                    while (ml < 48 && q >= (size_t)ml && n_rec > (size_t)ml &&
                           slot_recent[q - ml] == slot_recent[n_rec - 1 - ml]) ++ml;
                    if (ml >= 48 && n_mp96 < 32) mpos96[n_mp96++] = (int)q;
                }
                if (n_mp96 > 0) {
                    for (size_t i = 0; i < top.size(); ++i) {
                        int tid = top[i].second;
                        for (int m = 0; m < n_mp96; ++m) {
                            if (slot_recent[mpos96[m] + 1] == tid) { exact_sc[i] -= 60.0f; break; }
                        }
                    }
                }
            }
        }
        int chosen = top[0].second;
        if (use_temp <= 1e-4f) {
            float bs = -1e30f;
            for (size_t i = 0; i < top.size(); ++i) if (exact_sc[i] > bs) { bs = exact_sc[i]; chosen = top[i].second; }
        } else {
            std::vector<std::pair<float, int>> cand(top.size());
            for (size_t i = 0; i < top.size(); ++i) cand[i] = {exact_sc[i], top[i].second};
            int klim = std::min<int>((int)cand.size(), std::max(1, use_top_k));
            std::partial_sort(cand.begin(), cand.begin() + klim, cand.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            float ml = cand[0].first, invt = 1.0f / use_temp, sp = 0.0f;
            std::vector<float> pr(klim);
            for (int i = 0; i < klim; ++i) { pr[i] = std::exp((cand[i].first - ml) * invt); sp += pr[i]; }
            for (int i = 0; i < klim; ++i) pr[i] /= sp;
            float min_p_thresh = (use_min_p > 0.0f) ? (pr[0] * use_min_p) : 0.0f;
            float cum = 0.0f; int cut = klim;
            for (int i = 0; i < klim; ++i) {
                if (i > 0 && pr[i] < min_p_thresh) { cut = i; break; }
                cum += pr[i];
                if (cum >= use_top_p) { cut = i + 1; break; }
            }
            float np = 0.0f; for (int i = 0; i < cut; ++i) np += pr[i];
            float r = std::uniform_real_distribution<float>(0.0f, np)(slot_rng), acc = 0.0f;
            chosen = cand[cut - 1].second;
            for (int i = 0; i < cut; ++i) { acc += pr[i]; if (r <= acc) { chosen = cand[i].second; break; } }
        }
        slot_recent.push_back(chosen);
        return chosen;
    }

    int cpu_lm_sample(const float* x, const float* precomputed_scores = nullptr) {
        return cpu_lm_sample_slot(x, precomputed_scores,
                                  samp_temp, samp_top_k, samp_top_p,
                                  samp_rep_pen, samp_pres_pen, samp_min_p,
                                  recent_toks, rng);
    }

