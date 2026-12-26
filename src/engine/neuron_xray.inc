// neuron_xray.inc — Orochi X-Ray: Pure-Vulkan 1.2 Neuron Hot-Path Profiler & Live Conditional Activation Steerer (CAST)
// Zero Python, Zero CUDA, Zero Overhead When Disabled.

static inline std::string xray_escape_json(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"')       out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
            out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

void xray_free_resources() {
    if (xray_init) {
        free_pipe(p_xray_h_acc);
        free_pipe(p_xray_steer_1);
        free_pipe(p_xray_steer_b);
        free_pipe(p_repo_energy_acc_1);
        free_buf(b_xray_h_acc);
        free_buf(b_xray_steer);
        free_buf(b_xray_cond);
        if (xray_owns_repo) {
            free_pipe(p_repo_mask_1);
            free_buf(b_repo_mask);
            free_buf(b_repo_energy);
            xray_owns_repo = false;
        }
    }
    xray_init = false;
    xray_profile_h = false;
    xray_steer_active = false;
    xray_steer_lo = 12;
    xray_steer_hi = 24;
    xray_steer_alpha = 0.0f;
    xray_steer_thresh = -2.0f;
    xray_active_contrast.clear();
    xray_active_pin_profile.clear();
    xray_pin_keep_pct = 100.0f;
    xray_pin_invert = false;
    xray_profiles.clear();
}

bool ensure_xray() {
    if (xray_init) return true;
    const auto& C = model.cfg;
    const int L = C.num_hidden_layers;
    const int H = C.hidden_size;
    const int I = C.intermediate_size;
    if (dev == VK_NULL_HANDLE || L <= 0 || H <= 0 || I <= 0 || C.is_moe || C.has_deltanet) return false;
    if (!all_gpu_batch_active && !all_s2_zero_tail) return false;

    const VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (all_gpu_batch_active) {
        if (!ensure_lisa_lora(16)) return false;
        p_repo_energy_acc_1 = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_h, b_repo_mask, b_tr_gx, b_h, b_repo_energy, b_tr_acts}, 36);
    } else {
        // 3-bit S2/S3 all-GPU dense mode (e.g. Muse-Glimmer-1.5-30B on 16 GB): allocate lightweight ~8 MB X-Ray buffers directly!
        const size_t repo_ch_bytes = (size_t)L * (size_t)I * sizeof(float);
        b_repo_mask   = make_buf(repo_ch_bytes, S, DL);
        b_repo_energy = make_buf(repo_ch_bytes, S, DL);
        std::vector<float> ones((size_t)L * (size_t)I, 1.0f);
        upload_chunked(b_repo_mask, ones.data(), repo_ch_bytes);
        zero_gpu_buf(b_repo_energy);
        p_repo_energy_acc_1 = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_h, b_repo_mask, b_x, b_h, b_repo_energy, b_x}, 36);
        p_repo_mask_1       = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_h, b_repo_mask, b_x, b_h, b_repo_energy, b_x}, 36);
        xray_owns_repo = true;
    }

    const size_t h_bytes = (size_t)L * (size_t)H * sizeof(float);

    b_xray_h_acc = make_buf(h_bytes, S, DL);
    b_xray_steer = make_buf(h_bytes, S, DL);
    b_xray_cond  = make_buf(h_bytes, S, DL);
    zero_gpu_buf(b_xray_h_acc);
    zero_gpu_buf(b_xray_steer);
    zero_gpu_buf(b_xray_cond);

    VkBuf d_gx   = (b_tr_gx.buf    != VK_NULL_HANDLE) ? b_tr_gx    : b_x;
    VkBuf d_acth = (b_tr_act_h.buf != VK_NULL_HANDLE) ? b_tr_act_h : b_x;
    VkBuf d_acts = (b_tr_acts.buf  != VK_NULL_HANDLE) ? b_tr_acts  : b_x;
    VkBuf d_xb   = (b_x_b.buf      != VK_NULL_HANDLE) ? b_x_b      : b_x;

    p_xray_h_acc   = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {d_xb,         b_xray_cond, d_gx, d_acth, b_xray_h_acc, d_acts}, 36);
    p_xray_steer_1 = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_xray_steer, b_xray_cond, d_gx, b_x,    b_xray_h_acc, d_acts}, 36);
    p_xray_steer_b = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_xray_steer, b_xray_cond, d_gx, d_xb,   b_xray_h_acc, d_acts}, 36);

    xray_steer_lo = std::clamp(L / 3, 0, L - 1);
    xray_steer_hi = std::clamp((2 * L) / 3, xray_steer_lo, L - 1);
    xray_init = true;
    std::printf("[OROCHI X-RAY] Pure-Vulkan Neuron Profiler & CAST Steerer online | L=%d H=%d I=%d | s2_mode=%d | %.2f MB VRAM\n",
                L, H, I, (int)xray_owns_repo, (double)(3ULL * h_bytes + (xray_owns_repo ? 2ULL * (size_t)L * (size_t)I * sizeof(float) : 0ULL)) / (1024.0 * 1024.0));
    std::fflush(stdout);
    return true;
}

std::string xray_status_json() const {
    const auto& C = model.cfg;
    std::vector<std::string> names;
    names.reserve(xray_profiles.size());
    for (const auto& kv : xray_profiles) names.push_back(kv.first);
    std::sort(names.begin(), names.end());

    std::ostringstream os;
    char num[64];
    os << "{\"ok\":true"
       << ",\"initialized\":" << (xray_init ? "true" : "false")
       << ",\"layers\":" << C.num_hidden_layers
       << ",\"hidden_size\":" << C.hidden_size
       << ",\"mlp_dim\":" << C.intermediate_size
       << ",\"profiles\":[";
    for (size_t i = 0; i < names.size(); ++i) {
        if (i > 0) os << ",";
        os << "\"" << xray_escape_json(names[i]) << "\"";
    }
    os << "],\"profile_tokens\":{";
    for (size_t i = 0; i < names.size(); ++i) {
        if (i > 0) os << ",";
        const auto& p = xray_profiles.at(names[i]);
        os << "\"" << xray_escape_json(names[i]) << "\":" << p.tokens;
    }
    os << "},\"active_contrast\":\"" << xray_escape_json(xray_active_contrast) << "\"";

    std::snprintf(num, sizeof(num), "%.2f", xray_pin_keep_pct);
    os << ",\"pin\":{\"active\":" << (repo_prune_active ? "true" : "false")
       << ",\"profile\":\"" << xray_escape_json(xray_active_pin_profile) << "\""
       << ",\"keep_pct\":" << num
       << ",\"invert\":" << (xray_pin_invert ? "true" : "false")
       << ",\"masked_neurons\":" << repo_pruned_channels
       << ",\"total_neurons\":" << (repo_total_channels > 0 ? repo_total_channels : (C.num_hidden_layers * C.intermediate_size));
    std::snprintf(num, sizeof(num), "%.2f", repo_energy_retained);
    os << ",\"energy_retained_pct\":" << num << "}";

    std::snprintf(num, sizeof(num), "%.4f", xray_steer_alpha);
    os << ",\"steer\":{\"enabled\":" << (xray_steer_active ? "true" : "false")
       << ",\"layer_lo\":" << xray_steer_lo
       << ",\"layer_hi\":" << xray_steer_hi
       << ",\"alpha\":" << num;
    std::snprintf(num, sizeof(num), "%.4f", xray_steer_thresh);
    os << ",\"cond_thresh\":" << num << "}}";
    return os.str();
}

std::string xray_profile_tokens(const std::string& name, const std::vector<int>& token_ids) {
    if (name.empty() || token_ids.empty()) {
        return "{\"ok\":false,\"error\":\"name and non-empty text are required\"}";
    }
    if (!ensure_xray()) {
        return "{\"ok\":false,\"error\":\"Failed to initialize Pure-Vulkan X-Ray engine (requires all-GPU dense model)\"}";
    }
    const auto& C = model.cfg;
    const int L = C.num_hidden_layers;
    const int H = C.hidden_size;
    const int I = C.intermediate_size;
    auto t0 = std::chrono::steady_clock::now();

    // Measure clean, unmasked, unsteered activations
    const bool prev_prune = repo_prune_active;
    const bool prev_steer = xray_steer_active;
    repo_prune_active = false;
    xray_steer_active = false;

    zero_gpu_buf(b_repo_energy);
    zero_gpu_buf(b_xray_h_acc);
    repo_profile_energy = true;
    xray_profile_h      = true;

    const int seg_cap = std::max(64, std::min(2048, max_ctx - 4));
    const int chunk_b = std::max(1, std::min(LORA_TR_B, prefill_batch_size()));
    int toks_done = 0;
    for (size_t seg0 = 0; seg0 < token_ids.size(); seg0 += (size_t)seg_cap) {
        int seg_len = (int)std::min<size_t>((size_t)seg_cap, token_ids.size() - seg0);
        reset();
        for (int pos0 = 0; pos0 < seg_len; pos0 += chunk_b) {
            int B = std::min(chunk_b, seg_len - pos0);
            verify_batch(token_ids.data() + seg0 + (size_t)pos0, B, pos0, /*skip_lm=*/true, nullptr);
            toks_done += B;
        }
    }

    repo_profile_energy = false;
    xray_profile_h      = false;
    repo_prune_active   = prev_prune;
    xray_steer_active   = prev_steer;
    reset();

    const size_t n_neurons = (size_t)L * (size_t)I;
    const size_t n_hidden  = (size_t)L * (size_t)H;
    std::vector<float> energy(n_neurons, 0.0f);
    std::vector<float> h_mean(n_hidden, 0.0f);
    download_chunked(b_repo_energy, energy.data(), n_neurons * sizeof(float));
    download_chunked(b_xray_h_acc,  h_mean.data(), n_hidden  * sizeof(float));

    const float inv_t = 1.0f / (float)std::max(1, toks_done);
    for (size_t i = 0; i < n_neurons; ++i) energy[i] *= inv_t;
    for (size_t i = 0; i < n_hidden;  ++i) h_mean[i] *= inv_t;

    XrayProfile prof;
    prof.name   = name;
    prof.tokens = toks_done;
    prof.energy = energy;
    prof.h_mean = h_mean;
    xray_profiles[name] = std::move(prof);

    // Global top-10% and top-20% energy concentration
    double total_e = 0.0;
    for (size_t i = 0; i < n_neurons; ++i) total_e += (double)energy[i];
    std::vector<float> sorted_all = energy;
    size_t k10_all = std::max<size_t>(1, (size_t)std::round(0.10 * (double)n_neurons));
    size_t k20_all = std::max<size_t>(1, (size_t)std::round(0.20 * (double)n_neurons));
    k10_all = std::min(k10_all, n_neurons);
    k20_all = std::min(k20_all, n_neurons);
    std::nth_element(sorted_all.begin(), sorted_all.begin() + (ptrdiff_t)k20_all, sorted_all.end(), std::greater<float>());
    double top20_sum = 0.0;
    for (size_t i = 0; i < k20_all; ++i) top20_sum += (double)sorted_all[i];
    std::nth_element(sorted_all.begin(), sorted_all.begin() + (ptrdiff_t)k10_all, sorted_all.begin() + (ptrdiff_t)k20_all, std::greater<float>());
    double top10_sum = 0.0;
    for (size_t i = 0; i < k10_all; ++i) top10_sum += (double)sorted_all[i];
    double top10_pct = (total_e > 1e-12) ? (100.0 * top10_sum / total_e) : 0.0;
    double top20_pct = (total_e > 1e-12) ? (100.0 * top20_sum / total_e) : 0.0;

    // Per-layer energy, top-10% concentration, top-6 neuron indices, and L x 64 binned heatmap
    constexpr int BINS = 64;
    std::vector<double> layer_e_sum((size_t)L, 0.0);
    std::vector<double> layer_top10((size_t)L, 0.0);
    std::vector<std::vector<int>> layer_top6((size_t)L);
    std::vector<std::vector<float>> heatmap((size_t)L, std::vector<float>(BINS, 0.0f));
    double max_layer_e = 1e-12;

    std::vector<std::pair<float, int>> l_ord((size_t)I);
    const int k10_l = std::max(1, std::min(I, (int)std::round(0.10 * (double)I)));
    const int top_k = std::min(6, I);

    for (int li = 0; li < L; ++li) {
        const float* row = energy.data() + (size_t)li * (size_t)I;
        double lsum = 0.0;
        for (int j = 0; j < I; ++j) {
            l_ord[j] = {row[j], j};
            lsum += (double)row[j];
        }
        layer_e_sum[li] = lsum;
        if (lsum > max_layer_e) max_layer_e = lsum;

        std::nth_element(l_ord.begin(), l_ord.begin() + k10_l, l_ord.end(),
                         [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
        double ltop10_sum = 0.0;
        for (int r = 0; r < k10_l; ++r) ltop10_sum += (double)l_ord[r].first;
        layer_top10[li] = (lsum > 1e-12) ? (100.0 * ltop10_sum / lsum) : 0.0;

        std::partial_sort(l_ord.begin(), l_ord.begin() + top_k, l_ord.begin() + std::max(top_k, k10_l),
                          [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
        layer_top6[li].resize((size_t)top_k);
        for (int r = 0; r < top_k; ++r) layer_top6[li][r] = l_ord[r].second;

        float row_max = 1e-12f;
        for (int b = 0; b < BINS; ++b) {
            int j0 = (b * I) / BINS;
            int j1 = std::max(j0 + 1, ((b + 1) * I) / BINS);
            double bs = 0.0;
            for (int j = j0; j < j1; ++j) bs += (double)row[j];
            float mv = (float)(bs / (double)(j1 - j0));
            heatmap[li][b] = mv;
            if (mv > row_max) row_max = mv;
        }
        for (int b = 0; b < BINS; ++b) heatmap[li][b] /= row_max;
    }

    double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[OROCHI X-RAY PROFILE] '%s' | %d tok in %.1f ms | Top10%%=%.2f%% Top20%%=%.2f%% of %zu neurons\n",
                name.c_str(), toks_done, elapsed_ms, top10_pct, top20_pct, n_neurons);
    std::fflush(stdout);

    std::ostringstream os;
    char num[64];
    os << "{\"ok\":true,\"name\":\"" << xray_escape_json(name) << "\""
       << ",\"tokens\":" << toks_done
       << ",\"layers\":" << L
       << ",\"mlp_dim\":" << I
       << ",\"total_neurons\":" << n_neurons;
    std::snprintf(num, sizeof(num), "%.1f", elapsed_ms);
    os << ",\"elapsed_ms\":" << num;
    std::snprintf(num, sizeof(num), "%.2f", top10_pct);
    os << ",\"top10_energy_pct\":" << num;
    std::snprintf(num, sizeof(num), "%.2f", top20_pct);
    os << ",\"top20_energy_pct\":" << num;

    os << ",\"layer_energy\":[";
    for (int li = 0; li < L; ++li) {
        if (li > 0) os << ",";
        std::snprintf(num, sizeof(num), "%.4f", layer_e_sum[li] / max_layer_e);
        os << num;
    }
    os << "],\"layer_top10_pct\":[";
    for (int li = 0; li < L; ++li) {
        if (li > 0) os << ",";
        std::snprintf(num, sizeof(num), "%.2f", layer_top10[li]);
        os << num;
    }
    os << "],\"layer_top_neurons\":[";
    for (int li = 0; li < L; ++li) {
        if (li > 0) os << ",";
        os << "[";
        for (size_t r = 0; r < layer_top6[li].size(); ++r) {
            if (r > 0) os << ",";
            os << layer_top6[li][r];
        }
        os << "]";
    }
    os << "],\"heatmap\":[";
    for (int li = 0; li < L; ++li) {
        if (li > 0) os << ",";
        os << "[";
        for (int b = 0; b < BINS; ++b) {
            if (b > 0) os << ",";
            std::snprintf(num, sizeof(num), "%.3f", heatmap[li][b]);
            os << num;
        }
        os << "]";
    }
    os << "]}";
    return os.str();
}

std::string xray_contrast_profiles(const std::string& pos_name, const std::string& neg_name) {
    if (pos_name.empty() || neg_name.empty()) {
        return "{\"ok\":false,\"error\":\"pos and neg profile names are required\"}";
    }
    if (!ensure_xray()) {
        return "{\"ok\":false,\"error\":\"Failed to initialize Pure-Vulkan X-Ray engine\"}";
    }
    auto it_p = xray_profiles.find(pos_name);
    auto it_n = xray_profiles.find(neg_name);
    if (it_p == xray_profiles.end()) {
        return "{\"ok\":false,\"error\":\"Profile not found: " + xray_escape_json(pos_name) + "\"}";
    }
    if (it_n == xray_profiles.end()) {
        return "{\"ok\":false,\"error\":\"Profile not found: " + xray_escape_json(neg_name) + "\"}";
    }

    const XrayProfile& P = it_p->second;
    const XrayProfile& N = it_n->second;
    const auto& C = model.cfg;
    const int L = C.num_hidden_layers;
    const int H = C.hidden_size;
    const int I = C.intermediate_size;

    // 1. Compute exact physical residual difference steering vector v_steer = h_pos - h_neg & condition vector v_cond = h_neg
    const size_t n_hidden = (size_t)L * (size_t)H;
    std::vector<float> v_steer(n_hidden, 0.0f);
    std::vector<float> v_cond(n_hidden, 0.0f);
    std::vector<float> layer_steer_norm((size_t)L, 0.0f);
    for (int li = 0; li < L; ++li) {
        size_t base = (size_t)li * (size_t)H;
        double s2 = 0.0;
        for (int j = 0; j < H; ++j) {
            float diff = P.h_mean[base + (size_t)j] - N.h_mean[base + (size_t)j];
            v_steer[base + (size_t)j] = diff;
            v_cond[base + (size_t)j]  = N.h_mean[base + (size_t)j];
            s2 += (double)diff * (double)diff;
        }
        layer_steer_norm[li] = (float)std::sqrt(s2);
    }
    upload_chunked(b_xray_steer, v_steer.data(), n_hidden * sizeof(float));
    upload_chunked(b_xray_cond,  v_cond.data(),  n_hidden * sizeof(float));
    xray_active_contrast = pos_name + " - " + neg_name;
    if (xray_steer_active) reset();

    // 2. Per-layer top-15% Jaccard overlap, signed differential heatmap [-1..+1], and pos-exclusive top-6 neurons
    constexpr int BINS = 64;
    const int k15 = std::max(1, std::min(I, (int)std::round(0.15 * (double)I)));
    const int top_k = std::min(6, I);

    std::vector<double> layer_jaccard((size_t)L, 0.0);
    std::vector<std::vector<float>> diff_hm((size_t)L, std::vector<float>(BINS, 0.0f));
    std::vector<std::vector<int>> pos_excl((size_t)L);

    std::vector<std::pair<float, int>> ord_p((size_t)I), ord_n((size_t)I), ord_ratio((size_t)I);
    std::vector<uint8_t> in_pos((size_t)I, 0);
    double sum_jac = 0.0;

    for (int li = 0; li < L; ++li) {
        const float* ep = P.energy.data() + (size_t)li * (size_t)I;
        const float* en = N.energy.data() + (size_t)li * (size_t)I;
        double sp = 0.0, sn = 0.0;
        for (int j = 0; j < I; ++j) {
            ord_p[j] = {ep[j], j};
            ord_n[j] = {en[j], j};
            sp += (double)ep[j];
            sn += (double)en[j];
            in_pos[j] = 0;
        }
        auto gt_pair = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
        std::nth_element(ord_p.begin(), ord_p.begin() + k15, ord_p.end(), gt_pair);
        std::nth_element(ord_n.begin(), ord_n.begin() + k15, ord_n.end(), gt_pair);
        for (int r = 0; r < k15; ++r) in_pos[(size_t)ord_p[r].second] = 1;
        int inter = 0;
        for (int r = 0; r < k15; ++r) if (in_pos[(size_t)ord_n[r].second]) ++inter;
        int uni = 2 * k15 - inter;
        double jac = (uni > 0) ? (100.0 * (double)inter / (double)uni) : 0.0;
        layer_jaccard[li] = jac;
        sum_jac += jac;

        // Relative signed differential heatmap per layer [-1..+1]
        float mean_p = std::max(1e-8f, (float)(sp / (double)std::max(1, I)));
        float mean_n = std::max(1e-8f, (float)(sn / (double)std::max(1, I)));
        float max_abs = 1e-12f;
        for (int b = 0; b < BINS; ++b) {
            int j0 = (b * I) / BINS;
            int j1 = std::max(j0 + 1, ((b + 1) * I) / BINS);
            double bp = 0.0, bn = 0.0;
            for (int j = j0; j < j1; ++j) {
                bp += (double)ep[j];
                bn += (double)en[j];
            }
            float dv = (float)((bp / (double)(j1 - j0)) / (double)mean_p - (bn / (double)(j1 - j0)) / (double)mean_n);
            diff_hm[li][b] = dv;
            float av = std::fabs(dv);
            if (av > max_abs) max_abs = av;
        }
        for (int b = 0; b < BINS; ++b) diff_hm[li][b] = std::clamp(diff_hm[li][b] / max_abs, -1.0f, 1.0f);

        // Pos-exclusive top 6 neurons by e_pos / (e_neg + eps)
        float eps = std::max(1e-5f, 0.05f * mean_n);
        for (int j = 0; j < I; ++j) {
            ord_ratio[j] = {ep[j] / (en[j] + eps), j};
        }
        std::partial_sort(ord_ratio.begin(), ord_ratio.begin() + top_k, ord_ratio.end(), gt_pair);
        pos_excl[li].resize((size_t)top_k);
        for (int r = 0; r < top_k; ++r) pos_excl[li][r] = ord_ratio[r].second;
    }

    double mean_jac = (L > 0) ? (sum_jac / (double)L) : 0.0;
    std::printf("[OROCHI X-RAY CONTRAST] '%s' vs '%s' | Mean Top-15%% Jaccard=%.2f%% | Steering vectors uploaded to GPU\n",
                pos_name.c_str(), neg_name.c_str(), mean_jac);
    std::fflush(stdout);

    std::ostringstream os;
    char num[64];
    os << "{\"ok\":true,\"pos\":\"" << xray_escape_json(pos_name) << "\""
       << ",\"neg\":\"" << xray_escape_json(neg_name) << "\""
       << ",\"layers\":" << L;
    std::snprintf(num, sizeof(num), "%.2f", mean_jac);
    os << ",\"mean_top15_jaccard_pct\":" << num;

    os << ",\"layer_jaccard_pct\":[";
    for (int li = 0; li < L; ++li) {
        if (li > 0) os << ",";
        std::snprintf(num, sizeof(num), "%.2f", layer_jaccard[li]);
        os << num;
    }
    os << "],\"layer_steer_norm\":[";
    for (int li = 0; li < L; ++li) {
        if (li > 0) os << ",";
        std::snprintf(num, sizeof(num), "%.4f", layer_steer_norm[li]);
        os << num;
    }
    os << "],\"diff_heatmap\":[";
    for (int li = 0; li < L; ++li) {
        if (li > 0) os << ",";
        os << "[";
        for (int b = 0; b < BINS; ++b) {
            if (b > 0) os << ",";
            std::snprintf(num, sizeof(num), "%.3f", diff_hm[li][b]);
            os << num;
        }
        os << "]";
    }
    os << "],\"pos_exclusive_top_neurons\":[";
    for (int li = 0; li < L; ++li) {
        if (li > 0) os << ",";
        os << "[";
        for (size_t r = 0; r < pos_excl[li].size(); ++r) {
            if (r > 0) os << ",";
            os << pos_excl[li][r];
        }
        os << "]";
    }
    os << "]}";
    return os.str();
}

std::string xray_pin_hot_path(const std::string& profile_name, float keep_pct, bool invert) {
    if (!ensure_xray()) {
        return "{\"ok\":false,\"error\":\"Failed to initialize Pure-Vulkan X-Ray engine\"}";
    }
    const auto& C = model.cfg;
    const int L = C.num_hidden_layers;
    const int I = C.intermediate_size;
    const int total_neurons = L * I;
    keep_pct = std::clamp(keep_pct, 0.0f, 100.0f);

    if (keep_pct >= 99.9f && !invert) {
        std::vector<float> ones((size_t)total_neurons, 1.0f);
        upload_chunked(b_repo_mask, ones.data(), ones.size() * sizeof(float));
        repo_prune_active       = false;
        repo_prune_ratio        = 0.0f;
        repo_pruned_channels    = 0;
        repo_total_channels     = total_neurons;
        repo_energy_retained    = 100.0f;
        xray_active_pin_profile.clear();
        xray_pin_keep_pct       = 100.0f;
        xray_pin_invert         = false;
        cached_dec_ns_slide     = 0u;
        cached_dec_ns_glob      = 0u;
        reset();
        std::printf("[OROCHI X-RAY PIN] Restored 100%% (%d / %d neurons active)\n", total_neurons, total_neurons);
        std::fflush(stdout);
        std::ostringstream os;
        os << "{\"ok\":true,\"profile\":\"" << xray_escape_json(profile_name) << "\""
           << ",\"keep_pct\":100.0,\"invert\":false"
           << ",\"active_neurons\":" << total_neurons
           << ",\"masked_neurons\":0"
           << ",\"total_neurons\":" << total_neurons
           << ",\"energy_retained_pct\":100.00}";
        return os.str();
    }

    auto it = xray_profiles.find(profile_name);
    if (it == xray_profiles.end()) {
        return "{\"ok\":false,\"error\":\"Profile not found: " + xray_escape_json(profile_name) + "\"}";
    }
    const XrayProfile& P = it->second;

    std::vector<float> mask((size_t)total_neurons, 1.0f);
    std::vector<std::pair<float, int>> order((size_t)I);
    int masked_tot = 0;
    double tot_e = 0.0, kept_e = 0.0;

    for (int li = 0; li < L; ++li) {
        const size_t base = (size_t)li * (size_t)I;
        for (int j = 0; j < I; ++j) {
            float e = P.energy[base + (size_t)j];
            order[j] = {e, j};
            tot_e += (double)e;
        }
        int k_mask = std::clamp((int)std::round((double)I * (100.0 - (double)keep_pct) / 100.0), 0, I);
        if (k_mask > 0) {
            if (!invert) {
                // Keep top keep_pct% hottest -> zero out k_mask coldest neurons
                std::nth_element(order.begin(), order.begin() + k_mask, order.end());
                for (int r = 0; r < k_mask; ++r) {
                    mask[base + (size_t)order[r].second] = 0.0f;
                    ++masked_tot;
                }
            } else {
                // Causal ablation proof: zero out top (100 - keep_pct)% HOTTEST neurons
                int k_keep = I - k_mask;
                std::nth_element(order.begin(), order.begin() + k_keep, order.end());
                for (int r = k_keep; r < I; ++r) {
                    mask[base + (size_t)order[r].second] = 0.0f;
                    ++masked_tot;
                }
            }
        }
        for (int j = 0; j < I; ++j) {
            if (mask[base + (size_t)j] > 0.5f) kept_e += (double)P.energy[base + (size_t)j];
        }
    }

    upload_chunked(b_repo_mask, mask.data(), mask.size() * sizeof(float));
    int active_tot = total_neurons - masked_tot;
    float retained_pct = (tot_e > 1e-12) ? (float)(100.0 * kept_e / tot_e) : 100.0f;

    repo_prune_active       = (masked_tot > 0);
    repo_prune_ratio        = (total_neurons > 0) ? ((float)masked_tot / (float)total_neurons) : 0.0f;
    repo_pruned_channels    = masked_tot;
    repo_total_channels     = total_neurons;
    repo_energy_retained    = retained_pct;
    xray_active_pin_profile = profile_name;
    xray_pin_keep_pct       = keep_pct;
    xray_pin_invert         = invert;

    cached_dec_ns_slide     = 0u;
    cached_dec_ns_glob      = 0u;
    reset();

    std::printf("[OROCHI X-RAY PIN] profile='%s' keep=%.1f%% invert=%s | active=%d masked=%d / %d | energy_retained=%.2f%%\n",
                profile_name.c_str(), keep_pct, invert ? "true" : "false",
                active_tot, masked_tot, total_neurons, retained_pct);
    std::fflush(stdout);

    std::ostringstream os;
    char num[64];
    os << "{\"ok\":true,\"profile\":\"" << xray_escape_json(profile_name) << "\"";
    std::snprintf(num, sizeof(num), "%.2f", keep_pct);
    os << ",\"keep_pct\":" << num
       << ",\"invert\":" << (invert ? "true" : "false")
       << ",\"active_neurons\":" << active_tot
       << ",\"masked_neurons\":" << masked_tot
       << ",\"total_neurons\":" << total_neurons;
    std::snprintf(num, sizeof(num), "%.2f", retained_pct);
    os << ",\"energy_retained_pct\":" << num << "}";
    return os.str();
}

std::string xray_set_steering(bool enabled, int layer_lo, int layer_hi, float alpha, float cond_thresh) {
    if (enabled && !ensure_xray()) {
        return "{\"ok\":false,\"error\":\"Failed to initialize Pure-Vulkan X-Ray engine\"}";
    }
    const int L = std::max(1, model.cfg.num_hidden_layers);
    layer_lo = std::clamp(layer_lo, 0, L - 1);
    layer_hi = std::clamp(layer_hi, layer_lo, L - 1);

    xray_steer_active = (enabled && xray_init);
    xray_steer_lo     = layer_lo;
    xray_steer_hi     = layer_hi;
    xray_steer_alpha  = alpha;
    xray_steer_thresh = cond_thresh;

    cached_dec_ns_slide = 0u;
    cached_dec_ns_glob  = 0u;
    reset();

    std::printf("[OROCHI X-RAY STEER] enabled=%s | layers=[%d..%d] | alpha=%.3f | cond_thresh=%.3f\n",
                xray_steer_active ? "true" : "false", xray_steer_lo, xray_steer_hi, xray_steer_alpha, xray_steer_thresh);
    std::fflush(stdout);
    return xray_status_json();
}
