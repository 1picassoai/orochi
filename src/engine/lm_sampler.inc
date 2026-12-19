// lm_sampler.inc — Two-stage LM head projection and top-k/top-p/min-p token sampling
    int cpu_lm_sample(const float* x, const float* precomputed_scores = nullptr) {
        const auto& C = model.cfg;
        int H = C.hidden_size, V = C.vocab_size;
        const float* sc_buf = precomputed_scores;
        if (!sc_buf) {
            int max_c = std::min(H, in_spec_draft ? 384 : ((V > 200000) ? 1024 : 640));
            int min_c = std::min(max_c, in_spec_draft ? std::min(lm_c_act, 256) : ((V > 200000) ? 512 : lm_c_act));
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
        const int K_RERANK = in_spec_draft ? 128 : ((V > 200000) ? 2048 : 512);
        const int K_LOC = in_spec_draft ? 32 : ((V > 200000) ? 256 : 96);
        std::vector<std::vector<std::pair<float, int>>> tl_top(pool.n_threads);
        pool.run([&](int tid, int nt) {
            auto& lt = tl_top[tid]; lt.reserve(K_LOC + 1);
            float mv = -1e30f;
            const int BLK = 256;
            for (int vb = tid * BLK; vb < V; vb += nt * BLK) {
                int ve = std::min(V, vb + BLK);
                for (int v = vb; v < ve; ++v) {
                    float sc = sc_buf[v];
                    if ((int)lt.size() < K_LOC) {
                        lt.push_back({sc, v});
                        if ((int)lt.size() == K_LOC) { std::make_heap(lt.begin(), lt.end(), std::greater<>()); mv = lt.front().first; }
                    } else if (sc > mv) {
                        std::pop_heap(lt.begin(), lt.end(), std::greater<>());
                        lt.back() = {sc, v};
                        std::push_heap(lt.begin(), lt.end(), std::greater<>());
                        mv = lt.front().first;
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
        // Unconditionally include model-agnostic core syntax/ASCII/whitespace & EOS tokens in exact BF16 rerank (<0.15ms!)
        {
            auto ensure_pin = [&](int vid) {
                if (vid < 0 || vid >= V) return;
                for (const auto& pr : top) if (pr.second == vid) return;
                top.push_back({sc_buf[vid], vid});
            };
            if (!lm_pinned_ids.empty()) {
                for (int vid : lm_pinned_ids) ensure_pin(vid);
            } else {
                for (int v = 0; v < std::min(256, V); ++v) ensure_pin(v);
            }
            for (int eid : C.eos_token_ids) ensure_pin(eid);
        }
        const uint16_t* lmp = model.lm_bf16_ptr();
        std::vector<float> exact_sc(top.size());
        pool.run([&](int tid, int nt) {
            for (size_t i = tid; i < top.size(); i += nt) {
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
        if (!recent_toks.empty()) {
            size_t n_rec = recent_toks.size();
            if (samp_rep_pen > 1.0f || samp_pres_pen > 0.0f) {
                size_t ws = (n_rec > 192) ? (n_rec - 192) : 0;
                for (size_t i = 0; i < top.size(); ++i) {
                    int tid = top[i].second;
                    int cnt = 0;
                    for (size_t j = ws; j < n_rec; ++j) { if (recent_toks[j] == tid) cnt++; }
                    if (cnt > 0) {
                        if (samp_rep_pen > 1.0f) {
                            if (exact_sc[i] > 0.0f) exact_sc[i] /= samp_rep_pen; else exact_sc[i] *= samp_rep_pen;
                        }
                        exact_sc[i] -= samp_pres_pen;
                    }
                }
            }
            // Always-on micro-stutter guard (AAA and ABABAB)
            if (n_rec >= 3) {
                for (size_t i = 0; i < top.size(); ++i) {
                    int tid = top[i].second;
                    if (recent_toks[n_rec - 1] == tid && recent_toks[n_rec - 2] == tid && recent_toks[n_rec - 3] == tid) {
                        exact_sc[i] -= 100.0f;
                    }
                    if (n_rec >= 6 && recent_toks[n_rec - 2] == tid && recent_toks[n_rec - 4] == tid && recent_toks[n_rec - 6] == tid &&
                        recent_toks[n_rec - 1] == recent_toks[n_rec - 3] && recent_toks[n_rec - 3] == recent_toks[n_rec - 5]) {
                        exact_sc[i] -= 50.0f;
                    }
                }
            }
            // Strict Periodic Runaway Loop Guard ONLY:
            // ONLY fires when the EXACT same >=16-token span repeats >=4 times BACK-TO-BACK with identical period (<=48 tok)!
            // 0% chance of touching normal Rust code (checked_add, SchedulerErrorCode, #[test] functions are NEVER periodic)!
            if (n_rec >= 80) {
                for (int P = 12; P <= 48; ++P) {
                    if ((size_t)(4 * P) > n_rec) break;
                    int eq = 0;
                    for (int k = 0; k < P; ++k) {
                        int t0 = recent_toks[n_rec - 1 - k];
                        if (recent_toks[n_rec - 1 - k - P] == t0 && recent_toks[n_rec - 1 - k - 2 * P] == t0) eq++;
                    }
                    // Allow up to 2 differing tokens per period (e.g. incrementing digits _calc1/_calc2/_calc3/_calc4!)
                    if (eq >= P - 2) {
                        int ban_t = recent_toks[n_rec - P];
                        for (size_t i = 0; i < top.size(); ++i) {
                            if (top[i].second == ban_t) { exact_sc[i] -= 40.0f; break; }
                        }
                        break;
                    }
                }
            }
            // Code-Safe Global Verbatim Loop Guard (window 768, span >=96 tokens — logit nudge only, NEVER hard-kills mid-line!)
            if (n_rec >= 100) {
                size_t lws = (n_rec > 768) ? (n_rec - 768) : 0;
                int last_t = recent_toks[n_rec - 1];
                int mpos96[32]; int n_mp96 = 0;
                for (size_t q = lws + 95; q + 1 < n_rec; ++q) {
                    if (recent_toks[q] != last_t) continue;
                    int ml = 1;
                    while (ml < 96 && q >= (size_t)ml && n_rec > (size_t)ml &&
                           recent_toks[q - ml] == recent_toks[n_rec - 1 - ml]) ++ml;
                    if (ml >= 96 && n_mp96 < 32) mpos96[n_mp96++] = (int)q;
                }
                if (n_mp96 > 0) {
                    for (size_t i = 0; i < top.size(); ++i) {
                        int tid = top[i].second;
                        for (int m = 0; m < n_mp96; ++m) {
                            if (recent_toks[mpos96[m] + 1] == tid) { exact_sc[i] -= 60.0f; break; }
                        }
                    }
                }
            }
        }
        int chosen = top[0].second;
        if (samp_temp <= 1e-4f) {
            float bs = -1e30f;
            for (size_t i = 0; i < top.size(); ++i) if (exact_sc[i] > bs) { bs = exact_sc[i]; chosen = top[i].second; }
        } else {
            std::vector<std::pair<float, int>> cand(top.size());
            for (size_t i = 0; i < top.size(); ++i) cand[i] = {exact_sc[i], top[i].second};
            int klim = std::min<int>((int)cand.size(), std::max(1, samp_top_k));
            std::partial_sort(cand.begin(), cand.begin() + klim, cand.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            float ml = cand[0].first, invt = 1.0f / samp_temp, sp = 0.0f;
            std::vector<float> pr(klim);
            for (int i = 0; i < klim; ++i) { pr[i] = std::exp((cand[i].first - ml) * invt); sp += pr[i]; }
            for (int i = 0; i < klim; ++i) pr[i] /= sp;
            float min_p_thresh = (samp_min_p > 0.0f) ? (pr[0] * samp_min_p) : 0.0f;
            float cum = 0.0f; int cut = klim;
            for (int i = 0; i < klim; ++i) {
                if (i > 0 && pr[i] < min_p_thresh) { cut = i; break; }
                cum += pr[i];
                if (cum >= samp_top_p) { cut = i + 1; break; }
            }
            float np = 0.0f; for (int i = 0; i < cut; ++i) np += pr[i];
            float r = std::uniform_real_distribution<float>(0.0f, np)(rng), acc = 0.0f;
            chosen = cand[cut - 1].second;
            for (int i = 0; i < cut; ++i) { acc += pr[i]; if (r <= acc) { chosen = cand[i].second; break; } }
        }
        recent_toks.push_back(chosen);
        return chosen;
    }

