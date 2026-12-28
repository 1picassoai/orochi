#pragma once
// ============================================================================
// OROCHI Pure Vulkan 1.2 + C++17 — Gemma-4-E2B Same-Family Speculative Drafter
// Zero CUDA · Zero Python · Zero PyTorch · ~1.01 GiB VRAM · ~250 tok/s draft!
// Supports exact Gemma-4-E2B math:
//   - Per-Layer Embeddings (PLE: embed_tokens_per_layer + per_layer_model_projection)
//   - Shared KV Layers (num_kv_shared_layers = 20 -> layers 15..34 reuse L13/L14 KV!)
//   - Double-Wide MLP on KV-shared layers (I=6144 for L0..14, I=12288 for L15..34)
//   - 4-bit S4 compute slab (~980 MB) + mmap BF16 PLE/Embed tables (0 RAM copy!)
// ============================================================================
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#include "model_config.hpp"
#include "safetensors_jit.hpp"
#include "embedded_spv.hpp"

struct Gemma4DraftEngine {
    static constexpr int L = 35;
    static constexpr int H = 1536;
    static constexpr int V = 262144;
    static constexpr int PLE = 256;
    static constexpr int N_Q = 8;
    static constexpr int N_KV = 1;
    static constexpr int FIRST_SHARED = 15; // layers 0..14 own KV, layers 15..34 reuse L13 (sliding) / L14 (full)
    static constexpr int SLIDING_WIN = 512;
    static constexpr float RMS_EPS = 1e-6f;
    static constexpr float SOFTCAP = 30.0f;

    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void* mapped = nullptr;
        VkDeviceSize size = 0;
        bool dl = false;
    };
    struct Pipe {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VkDescriptorSet ds = VK_NULL_HANDLE;
    };
    struct Mat { uint64_t off_q = 0, off_s = 0; int M = 0, K = 0; };
    struct Layer {
        bool is_full = false;
        bool is_shared = false;
        int kv_src = 0;
        int hd = 256;
        int I_dim = 6144;
        Mat wq, wk, wv, wo, wgate, wup, wdown, wple_g, wple_p;
        uint32_t in_ln = 0, q_ln = 0, k_ln = 0, post_attn_ln = 0;
        uint32_t pre_ff_ln = 0, post_ff_ln = 0, post_ple_ln = 0;
        float layer_scalar = 1.0f;
    };

    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};
    CpuPool* pool = nullptr;

    bool active = false;
    int max_ctx = 2048;
    double vram_gib = 0.0;

    // mmap'd safetensors for zero-RAM-copy embed_tokens & embed_tokens_per_layer (Windows + Linux!)
    MappedShard st_shard;
    const uint16_t* embed_bf16 = nullptr;      // [V, H]
    const uint16_t* embed_ple_bf16 = nullptr;  // [V, L*PLE]

    // Fast CPU Stage-1 LM head (col-major int8: V x H = 402 MB!)
    std::vector<int8_t> lm_col_i8;
    std::vector<float>  lm_col_sc;
    std::vector<float>  lm_scores;

    // Weights metadata
    Mat w_ple_proj;
    uint32_t ple_proj_ln = 0, final_ln = 0;
    Layer layers[L];
    uint32_t kv_base_u32[FIRST_SHARED] = {};
    uint32_t kv_max_slots[FIRST_SHARED] = {};

    // Vulkan buffers
    Buf b_slab, b_misc, b_kcache, b_vcache;
    Buf b_x, b_xn, b_q, b_k, b_v, b_qrot, b_aout, b_sub, b_gate, b_up, b_h;
    Buf b_ple_all, b_ple_norm, b_tok_ple, b_ple_cur, b_ple_g, b_ple_h;
    Buf b_io, b_rb, b_attn_split;

    // Vulkan pipelines
    Pipe p_ple_proj, p_q, p_k, p_v, p_o, p_g, p_u, p_d, p_ple_g, p_ple_p;
    Pipe p_rms_x, p_rms_sub, p_rms_ple;
    Pipe p_attn;
    Pipe p_geglu_mlp, p_geglu_ple, p_add_xn, p_add_ple, p_scale_x, p_scale_ple;

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
        fprintf(stderr, "[OROCHI DRAFT ERR] No Vulkan mem type 0x%x\n", req); std::exit(1);
    }

    Buf make_buf(VkDeviceSize sz, VkBufferUsageFlags u, VkMemoryPropertyFlags f) {
        Buf b{}; b.size = sz; b.dl = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &b.buf) != VK_SUCCESS) { fprintf(stderr, "[DRAFT] vkCreateBuffer failed\n"); std::exit(1); }
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = find_mem(req.memoryTypeBits, f);
        if (vkAllocateMemory(dev, &mai, nullptr, &b.mem) != VK_SUCCESS) { fprintf(stderr, "[DRAFT] vkAllocateMemory failed (%.2f MiB)\n", req.size/1048576.0); std::exit(1); }
        vkBindBufferMemory(dev, b.buf, b.mem, 0);
        if (b.dl) vram_gib += (double)req.size / 1073741824.0;
        if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped);
        return b;
    }

    void free_buf(Buf& b) {
        if (b.mapped) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
        if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
        b.size = 0;
    }

    void upload(const Buf& dst, const void* src, size_t nbytes) {
        const size_t CHUNK = 64ULL * 1024 * 1024;
        Buf stg = make_buf(std::min(nbytes, CHUNK), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        const uint8_t* p = (const uint8_t*)src;
        for (size_t off = 0; off < nbytes; off += CHUNK) {
            size_t cur = std::min(CHUNK, nbytes - off);
            std::memcpy(stg.mapped, p + off, cur);
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &bi);
            VkBufferCopy reg{0, off, cur};
            vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &reg);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
        }
        free_buf(stg);
    }

    Pipe make_pipe(const unsigned char* spv, unsigned int spv_len, const std::vector<Buf>& bufs, uint32_t pc_sz) {
        Pipe p{};
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv_len; smci.pCode = (const uint32_t*)spv;
        VkShaderModule sm; vkCreateShaderModule(dev, &smci, nullptr, &sm);
        std::vector<VkDescriptorSetLayoutBinding> binds(bufs.size());
        for (uint32_t i = 0; i < (uint32_t)bufs.size(); ++i) {
            binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = (uint32_t)binds.size(); dslci.pBindings = binds.data();
        vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = pc_sz ? 1u : 0u; plci.pPushConstantRanges = pc_sz ? &pcr : nullptr;
        vkCreatePipelineLayout(dev, &plci, nullptr, &p.layout);
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpci.layout = p.layout;
        vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe);
        vkDestroyShaderModule(dev, sm, nullptr);
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)bufs.size()};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        vkCreateDescriptorPool(dev, &dpci, nullptr, &p.dpool);
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = p.dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &p.dsl;
        vkAllocateDescriptorSets(dev, &dsai, &p.ds);
        std::vector<VkDescriptorBufferInfo> bis(bufs.size());
        std::vector<VkWriteDescriptorSet> ws(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            bis[i] = {bufs[i].buf, 0, bufs[i].size};
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.ds, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bis[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, (uint32_t)ws.size(), ws.data(), 0, nullptr);
        return p;
    }

    inline void bar() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT  | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    inline void disp(const Pipe& p, const void* pc, uint32_t pcsz, uint32_t gx, uint32_t gy = 1) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.ds, 0, nullptr);
        if (pcsz) vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcsz, pc);
        vkCmdDispatch(cmd, gx, gy, 1);
    }

    struct TInfo { uint64_t off = 0, len = 0; int rows = 0, cols = 0; };

    bool load(const std::string& dir, VkDevice d, VkQueue q, VkCommandBuffer cb, VkFence f,
              const VkPhysicalDeviceMemoryProperties& mprops, CpuPool* tp, int ctx_len) {
        dev = d; queue = q; cmd = cb; fence = f; mp = mprops; pool = tp; max_ctx = ctx_len;
        std::string st_path = dir + "/model.safetensors";
        std::unordered_map<std::string, TensorInfo> raw_map;
        if (!parse_safetensors_header(st_path, raw_map)) return false;
        if (!st_shard.open_file(st_path)) return false;

        auto t0 = std::chrono::steady_clock::now();
        const uint8_t* base = st_shard.ptr;
        std::unordered_map<std::string, TInfo> tmap;
        for (const auto& kv : raw_map) {
            if (kv.first.find("language_model") == std::string::npos) continue;
            TInfo ti{};
            ti.off = kv.second.header_base + kv.second.data_begin;
            ti.len = kv.second.data_end - kv.second.data_begin;
            if (kv.second.shape.size() >= 1) ti.rows = (int)kv.second.shape[0];
            if (kv.second.shape.size() >= 2) ti.cols = (int)kv.second.shape[1];
            tmap[kv.first] = ti;
        }
        auto get_t = [&](const std::string& name) -> TInfo {
            auto it = tmap.find(name);
            if (it == tmap.end()) { fprintf(stderr, "[OROCHI DRAFT ERR] Missing tensor %s\n", name.c_str()); std::exit(1); }
            return it->second;
        };
        embed_bf16     = (const uint16_t*)(base + get_t("model.language_model.embed_tokens.weight").off);
        embed_ple_bf16 = (const uint16_t*)(base + get_t("model.language_model.embed_tokens_per_layer.weight").off);

        // Plan single 4-bit S4 compute slab + misc_f32!
        uint64_t slab_cur = 0;
        std::vector<std::pair<Mat*, TInfo>> q_jobs;
        auto plan_m = [&](Mat& m, const std::string& name) {
            TInfo ti = get_t(name);
            m.M = ti.rows; m.K = ti.cols;
            uint64_t qb = ((uint64_t)m.M * (m.K / 2) + 15ULL) & ~15ULL;
            uint64_t sb2 = s4_scale_bytes(m.M, m.K);
            m.off_q = slab_cur; m.off_s = slab_cur + qb;
            slab_cur += qb + sb2;
            q_jobs.push_back({&m, ti});
        };

        std::vector<float> misc_f32;
        auto add_f32 = [&](const std::string& name) -> uint32_t {
            TInfo ti = get_t(name);
            uint32_t off = (uint32_t)misc_f32.size();
            size_t n = ti.len / 2;
            misc_f32.resize(off + n);
            const uint16_t* src = (const uint16_t*)(base + ti.off);
            for (size_t i = 0; i < n; ++i) misc_f32[off + i] = bf16_to_f32(src[i]);
            return off;
        };

        plan_m(w_ple_proj, "model.language_model.per_layer_model_projection.weight");
        ple_proj_ln = add_f32("model.language_model.per_layer_projection_norm.weight");
        final_ln    = add_f32("model.language_model.norm.weight");

        for (int li = 0; li < L; ++li) {
            auto& Ly = layers[li];
            Ly.is_full   = ((li + 1) % 5 == 0);
            Ly.is_shared = (li >= FIRST_SHARED);
            Ly.kv_src    = Ly.is_shared ? (Ly.is_full ? 14 : 13) : li;
            Ly.hd        = Ly.is_full ? 512 : 256;
            Ly.I_dim     = Ly.is_shared ? 12288 : 6144;
            std::string pfx = "model.language_model.layers." + std::to_string(li) + ".";
            Ly.in_ln        = add_f32(pfx + "input_layernorm.weight");
            Ly.q_ln         = add_f32(pfx + "self_attn.q_norm.weight");
            if (!Ly.is_shared) Ly.k_ln = add_f32(pfx + "self_attn.k_norm.weight");
            Ly.post_attn_ln = add_f32(pfx + "post_attention_layernorm.weight");
            Ly.pre_ff_ln    = add_f32(pfx + "pre_feedforward_layernorm.weight");
            Ly.post_ff_ln   = add_f32(pfx + "post_feedforward_layernorm.weight");
            Ly.post_ple_ln  = add_f32(pfx + "post_per_layer_input_norm.weight");
            TInfo ls = get_t(pfx + "layer_scalar");
            Ly.layer_scalar = bf16_to_f32(*(const uint16_t*)(base + ls.off));

            plan_m(Ly.wq, pfx + "self_attn.q_proj.weight");
            if (!Ly.is_shared) {
                plan_m(Ly.wk, pfx + "self_attn.k_proj.weight");
                plan_m(Ly.wv, pfx + "self_attn.v_proj.weight");
            }
            plan_m(Ly.wo,     pfx + "self_attn.o_proj.weight");
            plan_m(Ly.wgate,  pfx + "mlp.gate_proj.weight");
            plan_m(Ly.wup,    pfx + "mlp.up_proj.weight");
            plan_m(Ly.wdown,  pfx + "mlp.down_proj.weight");
            plan_m(Ly.wple_g, pfx + "per_layer_input_gate.weight");
            plan_m(Ly.wple_p, pfx + "per_layer_projection.weight");
        }

        // Load or build quantized S4 slab + col-major int8 LM head cache
        std::string cache_path = dir + "/draft_s4_v1.bin";
        std::vector<uint8_t> slab_host(slab_cur);
        lm_col_i8.resize((size_t)H * V);
        lm_col_sc.resize(H);
        lm_scores.resize(V);
        bool cache_ok = false;
        if (FILE* cf = std::fopen(cache_path.c_str(), "rb")) {
            uint64_t magic = 0, csz = 0;
            if (std::fread(&magic, 8, 1, cf) == 1 && magic == 0x4F524F4452414654ULL &&
                std::fread(&csz, 8, 1, cf) == 1 && csz == slab_cur) {
                if (orochi::oro_fread_chunked(cf, slab_host.data(), slab_cur) &&
                    orochi::oro_fread_chunked(cf, lm_col_sc.data(), (size_t)H * 4ULL) &&
                    orochi::oro_fread_chunked(cf, lm_col_i8.data(), (size_t)H * V)) {
                    cache_ok = true;
                }
            }
            std::fclose(cf);
        }
        if (!cache_ok) {
            pool->run([&](int tid, int nt) {
                std::vector<float> row_f;
                for (size_t ji = (size_t)tid; ji < q_jobs.size(); ji += (size_t)nt) {
                    const Mat& m = *q_jobs[ji].first;
                    const uint16_t* src = (const uint16_t*)(base + q_jobs[ji].second.off);
                    row_f.resize(m.K);
                    uint32_t* q_dst = (uint32_t*)(slab_host.data() + m.off_q);
                    uint16_t* s_dst = (uint16_t*)(slab_host.data() + m.off_s);
                    size_t s_str = s4_row_s16_stride(m.K);
                    int ng128 = m.K >> 7;
                    for (int r = 0; r < m.M; ++r) {
                        const uint16_t* sr = src + (size_t)r * m.K;
                        for (int c = 0; c < m.K; ++c) row_f[c] = bf16_to_f32(sr[c]);
                        uint32_t* rq = q_dst + (size_t)r * (m.K / 8);
                        uint16_t* rs = s_dst + (size_t)r * s_str;
                        for (int g = 0; g < ng128; ++g)
                            quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                    }
                }
            });
            // Build col-major int8 Stage-1 LM head (1536 cols x 262144 vocab)
            pool->run([&](int tid, int nt) {
                for (int c = tid; c < H; c += nt) {
                    float amax = 1e-8f;
                    for (int v = 0; v < V; ++v) {
                        float a = std::fabs(bf16_to_f32(embed_bf16[(size_t)v * H + c]));
                        if (a > amax) amax = a;
                    }
                    lm_col_sc[c] = amax / 127.0f;
                    float inv = 127.0f / amax;
                    int8_t* dst = lm_col_i8.data() + (size_t)c * V;
                    for (int v = 0; v < V; ++v) {
                        int q = (int)std::lrintf(bf16_to_f32(embed_bf16[(size_t)v * H + c]) * inv);
                        dst[v] = (int8_t)std::max(-127, std::min(127, q));
                    }
                }
            });
            std::string tmp_path = cache_path + ".part";
            if (FILE* cf = std::fopen(tmp_path.c_str(), "wb")) {
                uint64_t magic = 0x4F524F4452414654ULL;
                bool okw = (std::fwrite(&magic, 8, 1, cf) == 1) &&
                           (std::fwrite(&slab_cur, 8, 1, cf) == 1) &&
                           orochi::oro_fwrite_chunked(cf, slab_host.data(), slab_cur) &&
                           orochi::oro_fwrite_chunked(cf, lm_col_sc.data(), (size_t)H * 4ULL) &&
                           orochi::oro_fwrite_chunked(cf, lm_col_i8.data(), (size_t)H * V);
                if (okw && std::fflush(cf) != 0) okw = false;
                if (std::fclose(cf) != 0) okw = false;
                if (okw) {
#ifdef _WIN32
                    MoveFileExA(tmp_path.c_str(), cache_path.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
                    std::rename(tmp_path.c_str(), cache_path.c_str());
#endif
                } else {
                    std::remove(tmp_path.c_str());
                }
            }
        }

        // Allocate GPU VRAM buffers!
        const VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        b_slab = make_buf(slab_cur, S, DL);
        upload(b_slab, slab_host.data(), slab_cur);
        std::vector<uint8_t>().swap(slab_host);

        b_misc = make_buf(misc_f32.size() * 4, S, DL);
        upload(b_misc, misc_f32.data(), misc_f32.size() * 4);

        // Compact 4-bit S4 KV cache ONLY for layers 0..14!
        uint32_t kv_u32 = 0;
        for (int li = 0; li < FIRST_SHARED; ++li) {
            kv_base_u32[li] = kv_u32;
            uint32_t slots = layers[li].is_full ? (uint32_t)max_ctx : (uint32_t)std::min(max_ctx, SLIDING_WIN);
            kv_max_slots[li] = slots;
            uint32_t hstr = (uint32_t)(layers[li].hd / 8 + layers[li].hd / 64);
            kv_u32 += slots * (uint32_t)N_KV * hstr;
        }
        b_kcache = make_buf((VkDeviceSize)kv_u32 * 4, S, DL);
        b_vcache = make_buf((VkDeviceSize)kv_u32 * 4, S, DL);

        b_x        = make_buf(H * 4, S, DL);
        b_xn       = make_buf(H * 4, S, DL);
        b_q        = make_buf(N_Q * 512 * 4, S, DL);
        b_k        = make_buf(N_KV * 512 * 4, S, DL);
        b_v        = make_buf(N_KV * 512 * 4, S, DL);
        b_qrot     = make_buf(N_Q * 512 * 4, S, DL);
        b_aout     = make_buf(N_Q * 512 * 4, S, DL);
        b_sub      = make_buf(H * 4, S, DL);
        b_gate     = make_buf(12288 * 4, S, DL);
        b_up       = make_buf(12288 * 4, S, DL);
        b_h        = make_buf(12288 * 4, S, DL);
        b_ple_all  = make_buf(L * PLE * 4, S, DL);
        b_ple_norm = make_buf(L * PLE * 4, S, DL);
        b_tok_ple  = make_buf(L * PLE * 4, S, DL);
        b_ple_cur  = make_buf(PLE * 4, S, DL);
        b_ple_g    = make_buf(PLE * 4, S, DL);
        b_ple_h    = make_buf(PLE * 4, S, DL);
        b_attn_split = make_buf(16 * N_Q * (512 + 2) * 4, S, DL);
        b_io       = make_buf((H + L * PLE) * 4, S, HV);
        b_rb       = make_buf(H * 4, S, HV | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);

        // Build pipelines reusing OROCHI's exact Vulkan 1.2 SPIR-V kernels!
        p_ple_proj  = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_x, b_ple_all}, 32);
        p_q         = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_xn, b_q}, 32);
        p_k         = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_xn, b_k}, 32);
        p_v         = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_xn, b_v}, 32);
        p_o         = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_aout, b_sub}, 32);
        p_g         = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_xn, b_gate}, 32);
        p_u         = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_xn, b_up}, 32);
        p_d         = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_h, b_sub}, 32);
        p_ple_g     = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_x, b_ple_g}, 32);
        p_ple_p     = make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_slab, b_slab, b_ple_h, b_sub}, 32);
        p_rms_x     = make_pipe(rmsnorm_spv, rmsnorm_spv_len, {b_x, b_misc, b_xn}, 16);
        p_rms_sub   = make_pipe(rmsnorm_spv, rmsnorm_spv_len, {b_sub, b_misc, b_xn}, 16);
        p_rms_ple   = make_pipe(rmsnorm_spv, rmsnorm_spv_len, {b_ple_all, b_misc, b_ple_norm}, 16);
        p_attn      = make_pipe(attn_gqa_step_spv, attn_gqa_step_spv_len,
                                {b_q, b_k, b_v, b_misc, b_qrot, b_kcache, b_vcache, b_aout, b_attn_split, b_attn_split}, 92);
        p_geglu_mlp = make_pipe(vec_ops_spv, vec_ops_spv_len, {b_gate, b_up, b_h}, 16);
        p_geglu_ple = make_pipe(vec_ops_spv, vec_ops_spv_len, {b_ple_g, b_ple_cur, b_ple_h}, 16);
        p_add_xn    = make_pipe(vec_ops_spv, vec_ops_spv_len, {b_xn, b_xn, b_x}, 16);
        p_add_ple   = make_pipe(vec_ops_spv, vec_ops_spv_len, {b_tok_ple, b_tok_ple, b_ple_norm}, 16);
        p_scale_x   = make_pipe(vec_ops_spv, vec_ops_spv_len, {b_x, b_x, b_x}, 16);
        p_scale_ple = make_pipe(vec_ops_spv, vec_ops_spv_len, {b_ple_norm, b_ple_norm, b_ple_norm}, 16);

        active = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI DRAFT-E2B] Loaded google/gemma-4-E2B-it (%s) in %.1f ms | VRAM=%.2f GiB (%.2f MiB KV, 35L, 0%% CUDA!)\n",
               cache_ok ? "cache hit" : "JIT quantized", ms, vram_gib, (double)kv_u32 * 8.0 / 1048576.0);
        fflush(stdout);
        return true;
    }

    int step(int tok_id, int pos, bool skip_lm = false) {
        if (!active) return 0;
        int tid = (tok_id >= 0 && tok_id < V) ? tok_id : 0;
        float* io = (float*)b_io.mapped;
        const float esc = std::sqrt((float)H);
        const uint16_t* er = embed_bf16 + (size_t)tid * H;
        for (int i = 0; i < H; ++i) io[i] = bf16_to_f32(er[i]) * esc;
        const float psc = std::sqrt((float)PLE);
        const uint16_t* pr = embed_ple_bf16 + (size_t)tid * (L * PLE);
        for (int i = 0; i < L * PLE; ++i) io[H + i] = bf16_to_f32(pr[i]) * psc;

        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);

        VkBufferCopy cx{0, 0, (VkDeviceSize)H * 4};
        VkBufferCopy cp{(VkDeviceSize)H * 4, 0, (VkDeviceSize)(L * PLE) * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cx);
        vkCmdCopyBuffer(cmd, b_io.buf, b_tok_ple.buf, 1, &cp);
        bar();

        struct GemvPC { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct RmsPC  { uint32_t w, N; float eps; uint32_t opw; };
        struct VecPC  { uint32_t mode, N; float sc; uint32_t pad; };
        struct AttnPC {
            uint32_t ph, kv_base, pos, max_slots, nq, nkv, D, rd, flags, qn, kn, qb, kb, vb;
            float eps, theta, asc;
            uint32_t n_splits, win_len;
        };
        auto emit_m = [&](const Pipe& p, const Mat& m, float sc = 1.0f) {
            GemvPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), 0u, 0u, (uint32_t)m.M, (uint32_t)m.K, 0u, sc};
            disp(p, &pc, sizeof(pc), ((uint32_t)m.M + 7u) / 8u);
        };

        // 1. Compute combined Per-Layer Inputs: (RMSNorm(proj(x0)/sqrt(H)) + tok_ple) * 2^-0.5
        emit_m(p_ple_proj, w_ple_proj, 1.0f / std::sqrt((float)H));
        bar();
        RmsPC rple{ple_proj_ln, (uint32_t)PLE, RMS_EPS, 0u};
        disp(p_rms_ple, &rple, sizeof(rple), (uint32_t)L);
        bar();
        VecPC vap{1u, (uint32_t)(L * PLE), 1.0f, 0u};
        disp(p_add_ple, &vap, sizeof(vap), ((uint32_t)(L * PLE) + 255u) / 256u);
        bar();
        VecPC vsp{5u, (uint32_t)(L * PLE), 0.7071067811865475f, 0u};
        disp(p_scale_ple, &vsp, sizeof(vsp), ((uint32_t)(L * PLE) + 255u) / 256u);
        bar();

        VecPC va_x{1u, (uint32_t)H, 1.0f, 0u};
        for (int li = 0; li < L; ++li) {
            const auto& Ly = layers[li];
            RmsPC r1{Ly.in_ln, (uint32_t)H, RMS_EPS, 0u};
            disp(p_rms_x, &r1, sizeof(r1), 1u);
            bar();

            emit_m(p_q, Ly.wq);
            if (!Ly.is_shared) {
                emit_m(p_k, Ly.wk);
                emit_m(p_v, Ly.wv);
            }
            bar();

            uint32_t win_len = Ly.is_full ? 0u : (uint32_t)SLIDING_WIN;
            uint32_t eff_t = (win_len > 0u) ? std::min<uint32_t>((uint32_t)pos + 1u, win_len) : ((uint32_t)pos + 1u);
            uint32_t n_splits = (eff_t >= 256u) ? 8u : 1u;
            uint32_t flags = 1u | 16u | (Ly.is_full ? 64u : 0u); // qk_norm + v_norm + (full -> prop RoPE)
            uint32_t rd = Ly.is_full ? 128u : 256u;
            float theta = Ly.is_full ? 1000000.0f : 10000.0f;
            AttnPC apc{0u, kv_base_u32[Ly.kv_src], (uint32_t)pos, kv_max_slots[Ly.kv_src],
                       (uint32_t)N_Q, (uint32_t)N_KV, (uint32_t)Ly.hd, rd, flags,
                       Ly.q_ln, Ly.k_ln, 0u, 0u, 0u, RMS_EPS, theta, 1.0f, n_splits, win_len};
            // Shared layers ONLY run Q norm + RoPE (wg = N_Q), skipping K/V cache write!
            disp(p_attn, &apc, sizeof(apc), Ly.is_shared ? (uint32_t)N_Q : (uint32_t)(N_Q + N_KV));
            bar();
            apc.ph = 1u;
            disp(p_attn, &apc, sizeof(apc), (uint32_t)N_KV, n_splits);
            if (n_splits > 1u) { bar(); apc.ph = 2u; disp(p_attn, &apc, sizeof(apc), (uint32_t)N_Q); }
            bar();

            emit_m(p_o, Ly.wo);
            bar();
            RmsPC rpa{Ly.post_attn_ln, (uint32_t)H, RMS_EPS, 0u};
            disp(p_rms_sub, &rpa, sizeof(rpa), 1u);
            bar();
            disp(p_add_xn, &va_x, sizeof(va_x), ((uint32_t)H + 255u) / 256u);
            bar();

            RmsPC rpf{Ly.pre_ff_ln, (uint32_t)H, RMS_EPS, 0u};
            disp(p_rms_x, &rpf, sizeof(rpf), 1u);
            bar();
            emit_m(p_g, Ly.wgate);
            emit_m(p_u, Ly.wup);
            bar();
            VecPC vge{4u, (uint32_t)Ly.I_dim, 1.0f, 0u};
            disp(p_geglu_mlp, &vge, sizeof(vge), ((uint32_t)Ly.I_dim + 255u) / 256u);
            bar();
            emit_m(p_d, Ly.wdown);
            bar();
            RmsPC rpff{Ly.post_ff_ln, (uint32_t)H, RMS_EPS, 0u};
            disp(p_rms_sub, &rpff, sizeof(rpff), 1u);
            bar();
            disp(p_add_xn, &va_x, sizeof(va_x), ((uint32_t)H + 255u) / 256u);
            bar();

            // Per-Layer Embedding gated residual
            emit_m(p_ple_g, Ly.wple_g);
            VkBufferCopy cple{(VkDeviceSize)li * PLE * 4, 0, (VkDeviceSize)PLE * 4};
            vkCmdCopyBuffer(cmd, b_ple_norm.buf, b_ple_cur.buf, 1, &cple);
            bar();
            VecPC vpg{4u, (uint32_t)PLE, 1.0f, 0u};
            disp(p_geglu_ple, &vpg, sizeof(vpg), ((uint32_t)PLE + 255u) / 256u);
            bar();
            emit_m(p_ple_p, Ly.wple_p);
            bar();
            RmsPC rpl{Ly.post_ple_ln, (uint32_t)H, RMS_EPS, 0u};
            disp(p_rms_sub, &rpl, sizeof(rpl), 1u);
            bar();
            disp(p_add_xn, &va_x, sizeof(va_x), ((uint32_t)H + 255u) / 256u);
            if (Ly.layer_scalar != 1.0f) {
                bar();
                VecPC vls{5u, (uint32_t)H, Ly.layer_scalar, 0u};
                disp(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
            }
            bar();
        }

        if (skip_lm) {
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            vkResetFences(dev, 1, &fence);
            vkQueueSubmit(queue, 1, &si, fence);
            vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
            return 0;
        }

        RmsPC rfin{final_ln, (uint32_t)H, RMS_EPS, 0u};
        disp(p_rms_x, &rfin, sizeof(rfin), 1u);
        bar();
        VkBufferCopy crb{0, 0, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &crb);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);

        // Fast Speculative-Draft 2-Stage LM Head (1536 dim, C_ACT=128, K_RERANK=128 -> ~1.5 ms/tok on EPYC!)
        // Target 31B always verifies with 100% exact BF16 rerank so trimmed draft LM head has 0% quality impact!
        const float* x = (const float*)b_rb.mapped;
        struct Ch { float ax; int idx; };
        Ch ch[H];
        for (int i = 0; i < H; ++i) ch[i] = {std::fabs(x[i]), i};
        const int C_ACT = 128;
        std::nth_element(ch, ch + C_ACT, ch + H, [](const Ch& a, const Ch& b){ return a.ax > b.ax; });
        int act_idx[128]; float act_w[128];
        for (int k = 0; k < C_ACT; ++k) { act_idx[k] = ch[k].idx; act_w[k] = x[ch[k].idx] * lm_col_sc[ch[k].idx]; }

        const int K_LOC = 32;
        int nt = pool->n_threads;
        std::vector<std::vector<std::pair<float, int>>> tl_top(nt);
        pool->run([&](int tid, int ntr) {
            int v0 = (int)((int64_t)tid * V / ntr), v1 = (int)((int64_t)(tid + 1) * V / ntr);
            int vn = v1 - v0;
            float* sc = lm_scores.data() + v0;
            std::memset(sc, 0, (size_t)vn * 4);
            const int TILE = 2048;
            for (int off = 0; off < vn; off += TILE) {
                int cur = std::min(TILE, vn - off);
                float* sp = sc + off;
                for (int k = 0; k < C_ACT; ++k) {
                    const int8_t* col = lm_col_i8.data() + (size_t)act_idx[k] * V + v0 + off;
                    __m256 vw = _mm256_set1_ps(act_w[k]);
                    int j = 0;
                    for (; j + 8 <= cur; j += 8) {
                        __m128i b8 = _mm_loadl_epi64((const __m128i*)(col + j));
                        __m256i i32 = _mm256_cvtepi8_epi32(b8);
                        __m256 acc = _mm256_loadu_ps(sp + j);
                        _mm256_storeu_ps(sp + j, _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), vw, acc));
                    }
                    for (; j < cur; ++j) sp[j] += (float)col[j] * act_w[k];
                }
            }
            auto& top = tl_top[tid];
            top.resize(vn);
            for (int j = 0; j < vn; ++j) top[j] = {sc[j], v0 + j};
            int kl = std::min(K_LOC, vn);
            std::nth_element(top.begin(), top.begin() + kl, top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            top.resize(kl);
        });
        std::vector<std::pair<float, int>> cand;
        cand.reserve(nt * K_LOC);
        for (int t = 0; t < nt; ++t) cand.insert(cand.end(), tl_top[t].begin(), tl_top[t].end());
        int kr = std::min(128, (int)cand.size());
        std::nth_element(cand.begin(), cand.begin() + kr, cand.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        cand.resize(kr);

        // Exact BF16 dot rerank + softcap (monotonic, so argmax is identical!)
        int best_tok = cand[0].second;
        float best_val = -1e30f;
        for (int ci = 0; ci < kr; ++ci) {
            int v = cand[ci].second;
            const uint16_t* row = embed_bf16 + (size_t)v * H;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int c = 0; c < H; c += 16) {
                __m128i b0 = _mm_loadu_si128((const __m128i*)(row + c));
                __m128i b1 = _mm_loadu_si128((const __m128i*)(row + c + 8));
                __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
                __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + c), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + c + 8), acc1);
            }
            __m256 s = _mm256_add_ps(acc0, acc1);
            __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
            __m128 m = _mm_add_ps(lo, hi); m = _mm_add_ps(m, _mm_movehl_ps(m, m)); m = _mm_add_ss(m, _mm_shuffle_ps(m, m, 1));
            float val = _mm_cvtss_f32(m);
            if (val > best_val) { best_val = val; best_tok = v; }
        }
        return best_tok;
    }
};
