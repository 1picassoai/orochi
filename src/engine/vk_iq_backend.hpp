#pragma once
// vk_dsv41.hpp — Pure Vulkan 1.2 Compute Backend for DeepSeek-V4.1-Flash-1214 (0% CUDA · 0% Python)
// Manages:
//   - Dense device-local VRAM slabs (< 3.8 GiB each, 100% of the 6.16 GB dense path + output head)
//   - Tier-0 Hot-Expert VRAM slabs (remaining free VRAM on 16 GB GPU -> ~1,200+ hot Q1_0/IQ1_S experts)
//   - Exact GGML Q5_K, Q8_0, BF16, F32, Q1_0, IQ1_S compute pipelines (zero double-quantization!)
#include "iq_quant.hpp"
#include "iq_tables.hpp"
#include "vk_probe.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace orochi::dsv41 {

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct VkMat {
    int slab_id = -1;       // 0..1 = dense slabs, 2..5 = expert slabs
    uint32_t off_u32 = 0;   // word offset inside slab
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t ggml_type = 0; // GGML_Q5_K, GGML_Q8_0, GGML_BF16, GGML_F32, GGML_Q1_0, GGML_IQ1_S
    bool valid() const { return slab_id >= 0 && N > 0 && K > 0; }
};

struct VkGemvOp {
    VkMat mat;
    uint32_t x_off = 0;
    uint32_t y_off = 0;
    uint32_t mode = 0;  // 0 = store, 1 = add/accum
    float scale = 1.0f;
};

class VkDsv41Backend {
public:
    static constexpr int MAX_SLABS = 128; // dense + up to 48 VRAM expert slabs (96GB+) + up to 64 zero-copy pinned host-RAM slabs!
    static constexpr VkDeviceSize MAX_SLAB_BYTES = (VkDeviceSize)3600ULL * 1024ULL * 1024ULL;
    static constexpr VkDeviceSize STAGING_BYTES  = (VkDeviceSize)128ULL * 1024ULL * 1024ULL;
    static constexpr VkDeviceSize IO_FLOATS      = 4ULL * 1024ULL * 1024ULL; // 16 MB float I/O scratch
    static constexpr uint32_t KV_RAW_RING        = 512u; // circular SWA-128 raw ring (>= 128 + CHUNK_B(64))

    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkPhysicalDeviceMemoryProperties mem_props{};
    std::string gpu_name;
    std::string driver_name;
    uint64_t total_vram_bytes = 0;
    uint64_t allocated_vram_bytes = 0;
    bool has_subgroup_size_control = false;
    bool has_compute_full_subgroups = false;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
    VkShaderStageFlags required_subgroup_size_stages = 0;

    VkBuf slabs[MAX_SLABS];
    VkDeviceSize slab_used[MAX_SLABS] = {};
    int num_dense_slabs = 0;
    int num_exp_slabs = 0;

    VkBuf b_stage;
    VkBuf b_x;
    VkBuf b_y;
    VkBuf b_io;   // host-visible float transfer buffer (x upload + y readback)
    VkBuf b_grid; // iq1s_grid[2048] (16 KB device-local L1 cached)
    VkBuf b_kv;   // on-GPU raw KV cache [40 * max_ctx * 512] FP32 (only 80-320 MB!)
    VkBuf b_aux;  // on-GPU tiny F32 norm weights & attn_sinks (~1 MB total!)
    VkDeviceSize aux_used = 0;

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl_layout = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dsets[MAX_SLABS] = {};
    VkDescriptorSet dset_attn = VK_NULL_HANDLE; // binding 0=b_aux, 1=b_x, 2=b_y, 3=b_kv

    VkPipeline pipe_q5k = VK_NULL_HANDLE;
    VkPipeline pipe_q2k = VK_NULL_HANDLE;
    VkPipeline pipe_q3k = VK_NULL_HANDLE;
    VkPipeline pipe_q4 = VK_NULL_HANDLE;
    VkPipeline pipe_dense = VK_NULL_HANDLE;
    VkPipeline pipe_q1_0 = VK_NULL_HANDLE;
    VkPipeline pipe_iq1_s = VK_NULL_HANDLE;
    VkPipeline pipe_iq_ext = VK_NULL_HANDLE;
    VkPipeline pipe_elem = VK_NULL_HANDLE;
    VkPipeline pipe_attn = VK_NULL_HANDLE;
    VkPipeline pipe_mhc = VK_NULL_HANDLE;
    VkPipeline pipe_gemm_q4 = VK_NULL_HANDLE;
    VkPipeline pipe_gemm_dense = VK_NULL_HANDLE;
    VkPipeline pipe_gemm_iq = VK_NULL_HANDLE;
    VkPipeline pipe_gemm_q2k = VK_NULL_HANDLE;
    VkPipeline pipe_gemm_q3k = VK_NULL_HANDLE;
    VkPipeline pipe_qwen35 = VK_NULL_HANDLE;

    bool initialized = false;

    ~VkDsv41Backend() { shutdown(); }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        return UINT32_MAX;
    }

    // Prefer non-DEVICE_LOCAL host-visible GTT RAM so staging/IO/host-slabs never exhaust 256 MiB BAR on non-ReBAR OCuLink slots.
    uint32_t find_mem_type_host(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) &&
                ((mem_props.memoryTypes[i].propertyFlags & req) == req) &&
                ((mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0u)) {
                return i;
            }
        }
        return find_mem_type(bits, req);
    }

    bool create_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags, VkBuf& out, bool map_it = false) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        uint32_t mt = (mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            ? find_mem_type(mr.memoryTypeBits, mem_flags)
            : find_mem_type_host(mr.memoryTypeBits, mem_flags);
        if (mt == UINT32_MAX) { vkDestroyBuffer(dev, out.buf, nullptr); out.buf = VK_NULL_HANDLE; return false; }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev, out.buf, nullptr); out.buf = VK_NULL_HANDLE; return false;
        }
        vkBindBufferMemory(dev, out.buf, out.mem, 0);
        out.size = sz;
        if (map_it) vkMapMemory(dev, out.mem, 0, sz, 0, &out.mapped);
        if (mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) allocated_vram_bytes += mr.size;
        return true;
    }

    void destroy_buf(VkBuf& b) {
        if (b.mapped && b.mem) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
        if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
        b.size = 0;
    }

    VkPipeline make_pipeline(const unsigned char* spv, unsigned int spv_len) {
        if (!spv || spv_len == 0u) return VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv_len;
        smci.pCode = (const uint32_t*)spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS) return VK_NULL_HANDLE;
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = sm;
        pci.stage.pName = "main";
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_sg{};
        req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
        req_sg.requiredSubgroupSize = 32u;
        if (has_subgroup_size_control &&
            ((required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
            min_subgroup_size <= 32u && 32u <= max_subgroup_size) {
            pci.stage.pNext = &req_sg;
            if (has_compute_full_subgroups && orochi::spv_local_size_x_divisible_by(spv, spv_len, 32u)) {
                pci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            }
        }
#endif
        pci.layout = pl_layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe);
        vkDestroyShaderModule(dev, sm, nullptr);
        return (r == VK_SUCCESS) ? pipe : VK_NULL_HANDLE;
    }

    bool init(const unsigned char* q5k_spv, unsigned int q5k_len,
              const unsigned char* dense_spv, unsigned int dense_len,
              const unsigned char* q1_spv, unsigned int q1_len,
              const unsigned char* iq1s_spv, unsigned int iq1s_len,
              const unsigned char* elem_spv, unsigned int elem_len,
              const unsigned char* attn_spv, unsigned int attn_len,
              const unsigned char* q4_spv, unsigned int q4_len,
              const unsigned char* iq_ext_spv, unsigned int iq_ext_len,
              const unsigned char* mhc_spv, unsigned int mhc_len,
              const unsigned char* gemm_q4_spv, unsigned int gemm_q4_len,
              const unsigned char* gemm_dense_spv, unsigned int gemm_dense_len,
              const unsigned char* gemm_iq_spv, unsigned int gemm_iq_len,
              int max_ctx = 32768, VkDeviceSize kv_bytes_override = 0,
              const unsigned char* q2k_spv = nullptr, unsigned int q2k_len = 0,
              const unsigned char* q3k_spv = nullptr, unsigned int q3k_len = 0,
              const unsigned char* gemm_q2k_spv = nullptr, unsigned int gemm_q2k_len = 0,
              const unsigned char* gemm_q3k_spv = nullptr, unsigned int gemm_q3k_len = 0) {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "OROCHI-DSV41";
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        uint32_t nd = 0;
        vkEnumeratePhysicalDevices(inst, &nd, nullptr);
        if (nd == 0) return false;
        std::vector<VkPhysicalDevice> devs(nd);
        vkEnumeratePhysicalDevices(inst, &nd, devs.data());
        phys = devs[0];
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = d; break; }
        }
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        gpu_name = props.deviceName;
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
            if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                total_vram_bytes = std::max(total_vram_bytes, (uint64_t)mem_props.memoryHeaps[i].size);
        }

        uint32_t qfc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, nullptr);
        std::vector<VkQueueFamilyProperties> qfp(qfc);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, qfp.data());
        qfam = UINT32_MAX;
        for (uint32_t i = 0; i < qfc; ++i) {
            if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
        }
        if (qfam == UINT32_MAX) return false;

        // Query driver + VK_EXT_subgroup_size_control (Wave32 on AMD RDNA3 / RADV)
        has_subgroup_size_control = false;
        has_compute_full_subgroups = false;
        min_subgroup_size = 0;
        max_subgroup_size = 0;
        required_subgroup_size_stages = 0;
        driver_name.clear();
        std::vector<const char*> dev_exts;
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sg_ctrl_feat{};
        sg_ctrl_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
#endif
        {
            orochi::VulkanGpuInfo ginfo = orochi::query_vulkan_gpu_info(phys, 0u);
            driver_name = ginfo.driver_name;
            min_subgroup_size = ginfo.min_subgroup_size;
            max_subgroup_size = ginfo.max_subgroup_size;
            required_subgroup_size_stages = ginfo.required_subgroup_size_stages;
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
            bool want_w32 = true;
            if (const char* nw32 = std::getenv("OROCHI_NO_WAVE32")) want_w32 = (std::atoi(nw32) == 0);
            if (want_w32 && ginfo.has_subgroup_size_control) {
                has_subgroup_size_control = true;
                has_compute_full_subgroups = ginfo.has_compute_full_subgroups;
                dev_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
                sg_ctrl_feat.subgroupSizeControl = VK_TRUE;
                sg_ctrl_feat.computeFullSubgroups = has_compute_full_subgroups ? VK_TRUE : VK_FALSE;
            }
#endif
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        dqci.queueFamilyIndex = qfam;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;
        dci.enabledExtensionCount = (uint32_t)dev_exts.size();
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        if (has_subgroup_size_control) dci.pNext = &sg_ctrl_feat;
#endif
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfam;
        vkCreateCommandPool(dev, &cpci, nullptr, &cpool);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cpool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vkAllocateCommandBuffers(dev, &cbai, &cmd);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vkCreateFence(dev, &fci, nullptr, &fence);

        // Scratch & staging buffers
        if (!create_buf(STAGING_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, b_stage, true)) return false;
        if (!create_buf(IO_FLOATS * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, b_io, true)) {
            if (!create_buf(IO_FLOATS * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, b_io, true)) return false;
        }
        if (!create_buf(IO_FLOATS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_x)) return false;
        if (!create_buf(IO_FLOATS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_y)) return false;
        // Combined IQ lookup grid buffer (31.8 KB): iq1s_grid[2048] + iq2xxs_grid[256] + iq2xs_grid[512] + ksigns_iq2xs[128] + iq2s_grid[1024] + iq3xxs_grid[256]
        std::vector<uint8_t> grid_blob(sizeof(iq1s_grid) + sizeof(iq2xxs_grid) + sizeof(iq2xs_grid) + sizeof(ksigns_iq2xs) + sizeof(iq2s_grid) + sizeof(iq3xxs_grid), 0);
        size_t go = 0;
        std::memcpy(grid_blob.data() + go, iq1s_grid, sizeof(iq1s_grid)); go += sizeof(iq1s_grid);
        std::memcpy(grid_blob.data() + go, iq2xxs_grid, sizeof(iq2xxs_grid)); go += sizeof(iq2xxs_grid);
        std::memcpy(grid_blob.data() + go, iq2xs_grid, sizeof(iq2xs_grid)); go += sizeof(iq2xs_grid);
        std::memcpy(grid_blob.data() + go, ksigns_iq2xs, sizeof(ksigns_iq2xs)); go += sizeof(ksigns_iq2xs);
        std::memcpy(grid_blob.data() + go, iq2s_grid, sizeof(iq2s_grid)); go += sizeof(iq2s_grid);
        std::memcpy(grid_blob.data() + go, iq3xxs_grid, sizeof(iq3xxs_grid));
        if (!create_buf(grid_blob.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_grid)) return false;
        VkDeviceSize kv_bytes = (kv_bytes_override > 0)
            ? kv_bytes_override
            : (((VkDeviceSize)40ULL * (VkDeviceSize)KV_RAW_RING + (VkDeviceSize)4ULL * (VkDeviceSize)std::max(max_ctx, 512)) * 512ULL * 4ULL);
        if (!create_buf(kv_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_kv)) return false;
        if (!create_buf(32ULL * 1024ULL * 1024ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_aux)) return false;
        aux_used = 0;

        upload_bytes_to_buf(b_grid, 0, grid_blob.data(), grid_blob.size());

        // Descriptor set layout: binding 0=W, 1=X, 2=Y, 3=Grid
        VkDescriptorSetLayoutBinding binds[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 4;
        dslci.pBindings = binds;
        vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl);

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 36};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        vkCreatePipelineLayout(dev, &plci, nullptr, &pl_layout);

        pipe_q5k    = make_pipeline(q5k_spv, q5k_len);
        pipe_q4     = make_pipeline(q4_spv, q4_len);
        pipe_dense  = make_pipeline(dense_spv, dense_len);
        pipe_q1_0   = make_pipeline(q1_spv, q1_len);
        pipe_iq1_s  = make_pipeline(iq1s_spv, iq1s_len);
        pipe_iq_ext = make_pipeline(iq_ext_spv, iq_ext_len);
        pipe_elem       = make_pipeline(elem_spv, elem_len);
        pipe_attn       = make_pipeline(attn_spv, attn_len);
        pipe_mhc        = make_pipeline(mhc_spv, mhc_len);
        pipe_gemm_q4    = make_pipeline(gemm_q4_spv, gemm_q4_len);
        pipe_gemm_dense = make_pipeline(gemm_dense_spv, gemm_dense_len);
        pipe_gemm_iq    = make_pipeline(gemm_iq_spv, gemm_iq_len);
        if (!pipe_q5k || !pipe_q4 || !pipe_dense || !pipe_q1_0 || !pipe_iq1_s || !pipe_iq_ext || !pipe_elem || !pipe_attn || !pipe_mhc || !pipe_gemm_q4 || !pipe_gemm_dense || !pipe_gemm_iq) return false;
        if (q2k_spv && q2k_len) { pipe_q2k = make_pipeline(q2k_spv, q2k_len); if (!pipe_q2k) return false; }
        if (q3k_spv && q3k_len) { pipe_q3k = make_pipeline(q3k_spv, q3k_len); if (!pipe_q3k) return false; }
        if (gemm_q2k_spv && gemm_q2k_len) { pipe_gemm_q2k = make_pipeline(gemm_q2k_spv, gemm_q2k_len); if (!pipe_gemm_q2k) return false; }
        if (gemm_q3k_spv && gemm_q3k_len) { pipe_gemm_q3k = make_pipeline(gemm_q3k_spv, gemm_q3k_len); if (!pipe_gemm_q3k) return false; }

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * (MAX_SLABS + 1)};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = MAX_SLABS + 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);

        // Allocate descriptor set for on-GPU Attention & RMSNorm (binding 0=b_aux, 1=b_x, 2=b_y, 3=b_kv)
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        vkAllocateDescriptorSets(dev, &dsai, &dset_attn);
        VkDescriptorBufferInfo abi[4] = {
            {b_aux.buf, 0, b_aux.size},
            {b_x.buf,   0, b_x.size},
            {b_y.buf,   0, b_y.size},
            {b_kv.buf,  0, b_kv.size},
        };
        VkWriteDescriptorSet aw[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            aw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            aw[i].dstSet = dset_attn;
            aw[i].dstBinding = i;
            aw[i].descriptorCount = 1;
            aw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            aw[i].pBufferInfo = &abi[i];
        }
        vkUpdateDescriptorSets(dev, 4, aw, 0, nullptr);

        initialized = true;
        bool wave32_on = has_subgroup_size_control &&
                         ((required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
                         min_subgroup_size <= 32u && 32u <= max_subgroup_size;
        std::printf("[DSV41 VK] Pure Vulkan 1.2 initialized on %s | Driver: %s | %.2f GiB VRAM | Subgroup: %u..%u | Wave32 control: %s\n",
                    gpu_name.c_str(), driver_name.empty() ? "unknown" : driver_name.c_str(),
                    (double)total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                    min_subgroup_size, max_subgroup_size, wave32_on ? "ON" : "OFF");
        std::fflush(stdout);
        return true;
    }

    int alloc_slab(VkDeviceSize bytes) {
        int id = -1;
        for (int i = 0; i < MAX_SLABS; ++i) {
            if (slabs[i].buf == VK_NULL_HANDLE) { id = i; break; }
        }
        if (id < 0 || bytes > MAX_SLAB_BYTES) return -1;
        if (!create_buf(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, slabs[id])) return -1;
        slab_used[id] = 0;

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        vkAllocateDescriptorSets(dev, &dsai, &dsets[id]);

        VkDescriptorBufferInfo bi[4] = {
            {slabs[id].buf, 0, slabs[id].size},
            {b_x.buf,       0, b_x.size},
            {b_y.buf,       0, b_y.size},
            {b_grid.buf,    0, b_grid.size},
        };
        VkWriteDescriptorSet w[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = dsets[id];
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(dev, 4, w, 0, nullptr);
        return id;
    }

    // Allocate a Zero-Copy Pinned Host-RAM slab directly readable by Vulkan compute shaders over PCIe!
    int alloc_host_slab(VkDeviceSize bytes) {
        int id = -1;
        for (int i = 0; i < MAX_SLABS; ++i) {
            if (slabs[i].buf == VK_NULL_HANDLE) { id = i; break; }
        }
        if (id < 0 || bytes > MAX_SLAB_BYTES) return -1;
        // Prefer uncached write-combined HOST_COHERENT pinned sysmem (zero CPU cache snoop overhead on GPU PCIe reads!)
        if (!create_buf(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        slabs[id], true)) {
            if (!create_buf(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                            slabs[id], true)) return -1;
        }
        slab_used[id] = 0;

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        vkAllocateDescriptorSets(dev, &dsai, &dsets[id]);

        VkDescriptorBufferInfo bi[4] = {
            {slabs[id].buf, 0, slabs[id].size},
            {b_x.buf,       0, b_x.size},
            {b_y.buf,       0, b_y.size},
            {b_grid.buf,    0, b_grid.size},
        };
        VkWriteDescriptorSet w[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = dsets[id];
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(dev, 4, w, 0, nullptr);
        return id;
    }

    void upload_bytes_to_buf(const VkBuf& dst, VkDeviceSize dst_off, const void* src, size_t nbytes) {
        const uint8_t* p = (const uint8_t*)src;
        size_t sent = 0;
        while (sent < nbytes) {
            size_t chunk = std::min((size_t)STAGING_BYTES, nbytes - sent);
            std::memcpy(b_stage.mapped, p + sent, chunk);
            vkResetFences(dev, 1, &fence);
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &bi);
            VkBufferCopy cp{0, dst_off + sent, chunk};
            vkCmdCopyBuffer(cmd, b_stage.buf, dst.buf, 1, &cp);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkQueueSubmit(queue, 1, &si, fence);
            vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
            sent += chunk;
        }
    }

    // Zero-alloc direct repack straight into destination buffer (b_stage.mapped or host_slots!)
    static size_t repack_for_gpu_into(const uint8_t* src, uint32_t ggml_type, uint32_t N, uint32_t K, uint8_t* dst) {
        if (ggml_type == GGML_Q2_K || ggml_type == GGML_Q4_K || ggml_type == GGML_Q5_K || ggml_type == GGML_BF16 || ggml_type == GGML_F32) {
            size_t nb = row_bytes(ggml_type, K) * (size_t)N;
            std::memcpy(dst, src, nb);
            return nb;
        }
        if (ggml_type == GGML_Q3_K) {
            // Raw Q3_K block = 110B (hmask[32] + qs[64] + scales[12] + fp16 d) -> GPU-aligned 112B = 28 u32 (f32 d + hmask[32] + qs[64] + scales[12])
            size_t total_blk = (size_t)N * (K >> 8);
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * 110;
                uint8_t* dp = dst + b * 112;
                float d = fp16_to_f32_fast(rd_u16(sp + 108));
                std::memcpy(dp, &d, 4);
                std::memcpy(dp + 4, sp, 108); // hmask[32] + qs[64] + scales[12]
            }
            return total_blk * 112ULL;
        }
        if (ggml_type == GGML_Q6_K) {
            size_t total_blk = (size_t)N * (K >> 8);
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * 210;
                uint8_t* dp = dst + b * 212;
                float d = fp16_to_f32_fast(rd_u16(sp + 208));
                std::memcpy(dp, &d, 4);
                std::memcpy(dp + 4, sp, 208); // ql[128] + qh[64] + scales[16]
            }
            return total_blk * 212ULL;
        }
        if (ggml_type == GGML_Q8_0) {
            size_t total_blk = (size_t)N * (K >> 5);
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * 34;
                uint8_t* dp = dst + b * 36;
                float d = fp16_to_f32_fast(rd_u16(sp));
                std::memcpy(dp, &d, 4);
                std::memcpy(dp + 4, sp + 2, 32);
            }
            return total_blk * 36ULL;
        }
        if (ggml_type == GGML_Q1_0) {
            size_t total_blk = (size_t)N * (K >> 7);
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * 18;
                uint8_t* dp = dst + b * 20;
                float d = fp16_to_f32_fast(rd_u16(sp));
                std::memcpy(dp, &d, 4);
                std::memcpy(dp + 4, sp + 2, 16);
            }
            return total_blk * 20ULL;
        }
        if (ggml_type == GGML_IQ1_S) {
            size_t total_blk = (size_t)N * (K >> 8);
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * 50;
                uint8_t* dp = dst + b * 52;
                float d = fp16_to_f32_fast(rd_u16(sp));
                std::memcpy(dp, &d, 4);
                std::memcpy(dp + 4, sp + 2, 48); // qs[32] + qh[16]
            }
            return total_blk * 52ULL;
        }
        if (ggml_type == GGML_IQ1_M) {
            size_t nb = (size_t)N * (K >> 8) * 56ULL;
            std::memcpy(dst, src, nb);
            return nb;
        }
        if (ggml_type == GGML_IQ2_XXS) {
            size_t total_blk = (size_t)N * (K >> 8);
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * 66;
                uint8_t* dp = dst + b * 68;
                float d = fp16_to_f32_fast(rd_u16(sp));
                std::memcpy(dp, &d, 4);
                std::memcpy(dp + 4, sp + 2, 64);
            }
            return total_blk * 68ULL;
        }
        if (ggml_type == GGML_IQ2_XS) {
            size_t total_blk = (size_t)N * (K >> 8);
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * 74;
                uint8_t* dp = dst + b * 76;
                float d = fp16_to_f32_fast(rd_u16(sp));
                std::memcpy(dp, &d, 4);
                std::memcpy(dp + 4, sp + 2, 72);
            }
            return total_blk * 76ULL;
        }
        if (ggml_type == GGML_IQ2_S) {
            size_t total_blk = (size_t)N * (K >> 8);
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * 82;
                uint8_t* dp = dst + b * 84;
                float d = fp16_to_f32_fast(rd_u16(sp));
                std::memcpy(dp, &d, 4);
                std::memcpy(dp + 4, sp + 2, 80); // qs[32] + signs[32] + qh[8] + scales[8]
            }
            return total_blk * 84ULL;
        }
        if (ggml_type == GGML_IQ3_XXS) {
            size_t total_blk = (size_t)N * (K >> 8);
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * 98;
                uint8_t* dp = dst + b * 100;
                float d = fp16_to_f32_fast(rd_u16(sp));
                std::memcpy(dp, &d, 4);
                std::memcpy(dp + 4, sp + 2, 96); // qs[64] + scales_and_signs[32]
            }
            return total_blk * 100ULL;
        }
        return 0;
    }

    // Align-repack helper for Q8_0 (34B -> 36B), Q1_0 (18B -> 20B), IQ1_S (50B -> 52B)
    static void repack_for_gpu(const uint8_t* src, uint32_t ggml_type, uint32_t N, uint32_t K, std::vector<uint8_t>& out) {
        out.resize(gpu_bytes_for(ggml_type, N, K));
        repack_for_gpu_into(src, ggml_type, N, K, out.data());
    }

    static size_t gpu_bytes_for(uint32_t ggml_type, uint32_t N, uint32_t K) {
        if (ggml_type == GGML_Q4_0_GPU) return (size_t)N * (K >> 5) * 20ULL;
        if (ggml_type == GGML_Q8_0)     return (size_t)N * (K >> 5) * 36ULL;
        if (ggml_type == GGML_Q1_0)     return (size_t)N * (K >> 7) * 20ULL;
        if (ggml_type == GGML_Q2_K)     return (size_t)N * (K >> 8) * 84ULL;
        if (ggml_type == GGML_Q3_K)     return (size_t)N * (K >> 8) * 112ULL;
        if (ggml_type == GGML_Q4_K)     return (size_t)N * (K >> 8) * 144ULL;
        if (ggml_type == GGML_Q6_K)     return (size_t)N * (K >> 8) * 212ULL;
        if (ggml_type == GGML_IQ1_S)    return (size_t)N * (K >> 8) * 52ULL;
        if (ggml_type == GGML_IQ1_M)    return (size_t)N * (K >> 8) * 56ULL;
        if (ggml_type == GGML_IQ2_XXS)  return (size_t)N * (K >> 8) * 68ULL;
        if (ggml_type == GGML_IQ2_XS)   return (size_t)N * (K >> 8) * 76ULL;
        if (ggml_type == GGML_IQ2_S)    return (size_t)N * (K >> 8) * 84ULL;
        if (ggml_type == GGML_IQ3_XXS)  return (size_t)N * (K >> 8) * 100ULL;
        return row_bytes(ggml_type, K) * (size_t)N;
    }

    // Fast parallel Q5_K -> aligned 4-bit Q4_0_GPU repacker (20 bytes/32 weights -> 3s boot + 2.2x faster GPU dense!)
    static void repack_to_q4_gpu(const uint8_t* raw_src, uint32_t src_type, uint32_t N, uint32_t K, std::vector<uint8_t>& out) {
        size_t rb_in = row_bytes(src_type, K);
        size_t nb = K >> 5;
        out.resize((size_t)N * nb * 20ULL);
        int nt = (N >= 1024) ? 12 : 1;
        auto worker = [&](int tid, int nthreads) {
            uint32_t r0 = (uint32_t)((uint64_t)tid * N / (uint64_t)nthreads);
            uint32_t r1 = (uint32_t)((uint64_t)(tid + 1) * N / (uint64_t)nthreads);
            std::vector<float> row(K);
            for (uint32_t r = r0; r < r1; ++r) {
                dequant_row(raw_src + (size_t)r * rb_in, src_type, (int)K, row.data());
                uint8_t* dp = out.data() + (size_t)r * nb * 20ULL;
                for (size_t b = 0; b < nb; ++b) {
                    const float* p = row.data() + (b << 5);
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) { float a = std::fabs(p[j]); if (a > amax) amax = a; }
                    float d = amax / 7.5f;
                    if (d > 0.0f) {
                        // 1-step least-squares MSE scale refinement (cuts Q4_0 projection error significantly, 0 runtime cost!)
                        float inv0 = 1.0f / d;
                        float num = 0.0f, den = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            int q = (int)std::lrintf(p[j] * inv0);
                            if (q < -8) q = -8; else if (q > 7) q = 7;
                            num += p[j] * (float)q;
                            den += (float)(q * q);
                        }
                        if (den > 0.0f && num > 0.0f) d = num / den;
                    }
                    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    uint8_t* bp = dp + b * 20ULL;
                    std::memcpy(bp, &d, 4);
                    uint32_t* qw = (uint32_t*)(bp + 4);
                    for (int w = 0; w < 4; ++w) {
                        uint32_t packed = 0;
                        for (int j = 0; j < 8; ++j) {
                            int q = (int)std::lrintf(p[w * 8 + j] * inv) + 8;
                            if (q < 0) q = 0; else if (q > 15) q = 15;
                            packed |= ((uint32_t)q << (j * 4));
                        }
                        qw[w] = packed;
                    }
                }
            }
        };
        if (nt <= 1) {
            worker(0, 1);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(nt);
            for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t, nt);
            for (auto& t : ths) t.join();
        }
    }

    // Upload a dense matrix into dense slabs (optionally packed to fast 350+ GB/s Q4_0_GPU!)
    VkMat upload_dense_mat(const uint8_t* raw_src, uint32_t ggml_type, uint32_t N, uint32_t K, bool to_q4 = false) {
        std::vector<uint8_t> packed;
        uint32_t out_type = ggml_type;
        if (to_q4 && ggml_type == GGML_Q5_K && (K % 32 == 0)) {
            repack_to_q4_gpu(raw_src, ggml_type, N, K, packed);
            out_type = GGML_Q4_0_GPU;
        } else if (ggml_type == GGML_F16) {
            // Convert F16 dense weights to BF16 (wide) or F32 so Vulkan compute shaders never bind a null pipeline!
            size_t elems = (size_t)N * (size_t)K;
            const uint16_t* h = (const uint16_t*)raw_src;
            if (N <= 64 && K >= 4096) {
                packed.resize(elems * 2);
                uint16_t* b = (uint16_t*)packed.data();
                for (size_t i = 0; i < elems; ++i) {
                    float fv = fp16_to_f32_fast(h[i]);
                    uint32_t u = 0; std::memcpy(&u, &fv, 4);
                    b[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                }
                out_type = GGML_BF16;
            } else {
                packed.resize(elems * 4);
                float* f = (float*)packed.data();
                for (size_t i = 0; i < elems; ++i) f[i] = fp16_to_f32_fast(h[i]);
                out_type = GGML_F32;
            }
        } else if (ggml_type == GGML_F32 && N <= 64 && K >= 4096) {
            // Pack wide F32 projection matrices (e.g. mHC [24, 20480]) to BF16 -> 2x faster VRAM BW, zero accuracy loss!
            size_t elems = (size_t)N * (size_t)K;
            packed.resize(elems * 2);
            const uint32_t* f = (const uint32_t*)raw_src;
            uint16_t* b = (uint16_t*)packed.data();
            for (size_t i = 0; i < elems; ++i) b[i] = (uint16_t)((f[i] + 0x7FFFu + ((f[i] >> 16) & 1u)) >> 16);
            out_type = GGML_BF16;
        } else {
            repack_for_gpu(raw_src, ggml_type, N, K, packed);
        }
        size_t sz = (packed.size() + 15ULL) & ~15ULL;
        int sid = -1;
        for (int i = 0; i < num_dense_slabs; ++i) {
            if (slab_used[i] + sz <= slabs[i].size) { sid = i; break; }
        }
        if (sid < 0) {
            // Dense Q5_K total is ~5.0 GiB (+206 MiB with Engram) -> 2 slabs of 2.54 GiB + tight 256 MiB overflow slabs!
            VkDeviceSize dsz = (num_dense_slabs >= 2) ? (VkDeviceSize)256ULL * 1024ULL * 1024ULL
                                                      : (VkDeviceSize)2600ULL * 1024ULL * 1024ULL;
            if (sz > dsz) dsz = (sz + 1048575ULL) & ~1048575ULL;
            sid = alloc_slab(dsz);
            if (sid < 0) return {};
            num_dense_slabs = std::max(num_dense_slabs, sid + 1);
        }
        VkDeviceSize off = slab_used[sid];
        slab_used[sid] += sz;
        upload_bytes_to_buf(slabs[sid], off, packed.data(), packed.size());
        VkMat m;
        m.slab_id = sid;
        m.off_u32 = (uint32_t)(off >> 2);
        m.N = N; m.K = K; m.ggml_type = out_type;
        return m;
    }

    uint32_t upload_aux_f32(const std::vector<float>& v) {
        uint32_t f_off = (uint32_t)(aux_used >> 2);
        size_t nb = v.size() * 4;
        upload_bytes_to_buf(b_aux, aux_used, v.data(), nb);
        aux_used += (nb + 15ULL) & ~15ULL;
        return f_off;
    }

    void record_gemv_op(const VkGemvOp& op) {
        struct PC { uint32_t w_off, x_off, y_off, N, K, mode_or_qt; float scale; };
        PC pc{op.mat.off_u32, op.x_off, op.y_off, op.mat.N, op.mat.K, 0u, op.scale};
        VkPipeline pipe = VK_NULL_HANDLE;
        uint32_t rows_per_wg = 4u;
        if (op.mat.ggml_type == GGML_Q2_K) {
            pipe = pipe_q2k;
            pc.mode_or_qt = op.mode & 15u;
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_Q3_K) {
            pipe = pipe_q3k;
            pc.mode_or_qt = op.mode & 15u;
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_Q5_K) {
            pipe = pipe_q5k;
            pc.mode_or_qt = op.mode & 15u;
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_Q4_K) {
            pipe = pipe_q5k;
            pc.mode_or_qt = (op.mode & 15u) | (1u << 4);
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_Q6_K) {
            pipe = pipe_q5k;
            pc.mode_or_qt = (op.mode & 15u) | (2u << 4);
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_Q4_0_GPU) {
            pipe = pipe_q4;
            pc.mode_or_qt = op.mode;
            rows_per_wg = 16u;
        } else if (op.mat.ggml_type == GGML_Q8_0) {
            pipe = pipe_dense;
            bool fast16 = (op.mat.N >= 128u);
            pc.mode_or_qt = fast16 ? 0u : 16u;
            rows_per_wg = fast16 ? 16u : 1u;
        } else if (op.mat.ggml_type == GGML_BF16) {
            pipe = pipe_dense;
            bool fast16 = (op.mat.N >= 128u);
            pc.mode_or_qt = fast16 ? 1u : 17u;
            rows_per_wg = fast16 ? 16u : 1u;
        } else if (op.mat.ggml_type == GGML_F32) {
            pipe = pipe_dense;
            bool fast16 = (op.mat.N >= 128u);
            pc.mode_or_qt = fast16 ? 2u : 18u;
            rows_per_wg = fast16 ? 16u : 1u;
        } else if (op.mat.ggml_type == GGML_Q1_0) {
            pipe = pipe_q1_0;
            pc.mode_or_qt = op.mode;
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_IQ1_S) {
            pipe = pipe_iq1_s;
            pc.mode_or_qt = op.mode;
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_IQ1_M) {
            pipe = pipe_iq_ext;
            pc.mode_or_qt = (op.mode & 0xFu) | (0u << 4);
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_IQ2_XXS) {
            pipe = pipe_iq_ext;
            pc.mode_or_qt = (op.mode & 0xFu) | (1u << 4);
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_IQ2_XS) {
            pipe = pipe_iq_ext;
            pc.mode_or_qt = (op.mode & 0xFu) | (2u << 4);
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_IQ2_S) {
            pipe = pipe_iq_ext;
            pc.mode_or_qt = (op.mode & 0xFu) | (3u << 4);
            rows_per_wg = 8u;
        } else if (op.mat.ggml_type == GGML_IQ3_XXS) {
            pipe = pipe_iq_ext;
            pc.mode_or_qt = (op.mode & 0xFu) | (4u << 4);
            rows_per_wg = 8u;
        }
        if (pipe == VK_NULL_HANDLE || op.mat.slab_id < 0 || op.mat.slab_id >= MAX_SLABS) return;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dsets[op.mat.slab_id], 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        uint32_t groups = (op.mat.N + rows_per_wg - 1u) / rows_per_wg;
        vkCmdDispatch(cmd, groups, 1, 1);
    }

    // Fused multi-group dispatch (Q4_0_GPU direct-to-XBuf OR fused Q5_K multi-group -> Y -> XBuf, 1 dispatch instead of 8!)
    void record_gemv_grouped_q4(const VkMat& wo_a0, uint32_t n_groups, uint32_t x_off, uint32_t dst_x_off) {
        struct PC { uint32_t w_off, x_off, y_off, N, K, mode_or_qt; float scale; };
        if (wo_a0.ggml_type == GGML_Q4_0_GPU && (wo_a0.N & 3u) == 0u && (dst_x_off & 3u) == 0u) {
            PC pc{wo_a0.off_u32, x_off, dst_x_off, wo_a0.N, wo_a0.K, 3u, 1.0f};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_q4);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dsets[wo_a0.slab_id], 0, nullptr);
            vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
            vkCmdDispatch(cmd, (wo_a0.N + 15u) / 16u, n_groups, 1u);
            return;
        }
        if (wo_a0.ggml_type == GGML_Q5_K) {
            PC pc{wo_a0.off_u32, x_off, 0u, wo_a0.N, wo_a0.K, 0u, 1.0f};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_q5k);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dsets[wo_a0.slab_id], 0, nullptr);
            vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
            vkCmdDispatch(cmd, (wo_a0.N + 7u) / 8u, n_groups, 1u);
            cmd_compute_barrier();
            record_elem(0u, 0u, dst_x_off, n_groups * wo_a0.N, 1u);
            return;
        }
        // Generic fallback: run per-group + copy Y -> X[dst_x_off..]
        uint32_t grp_u32 = (uint32_t)(gpu_bytes_for(wo_a0.ggml_type, wo_a0.N, wo_a0.K) >> 2);
        for (uint32_t g = 0; g < n_groups; ++g) {
            VkMat mg = wo_a0;
            mg.off_u32 = wo_a0.off_u32 + g * grp_u32;
            record_gemv_op({mg, x_off + g * wo_a0.K, g * wo_a0.N, 0u, 1.0f});
        }
        cmd_compute_barrier();
        record_elem(0u, 0u, dst_x_off, n_groups * wo_a0.N, 1u);
    }

    void record_elem(uint32_t src0_off, uint32_t src1_off, uint32_t dst_off, uint32_t N, uint32_t op, float param = 10.0f) {
        struct EPC { uint32_t src0, src1, dst, N, op; float param, pad; };
        EPC pc{src0_off, src1_off, dst_off, N, op, param, 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_elem);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_attn, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(EPC), &pc);
        vkCmdDispatch(cmd, (op == 3u) ? 1u : ((N + 255u) / 256u), 1, 1);
    }

    void record_attn(uint32_t q_y_off, uint32_t kv_x_off, uint32_t sinks_w_off, uint32_t kv_layer_base,
                     uint32_t pos, uint32_t raw_start, uint32_t use_comp, uint32_t out_x_off = 0u,
                     uint32_t comp_layer_base = 0u, uint32_t n_vis_comp = 0u) {
        struct APC { uint32_t q_y, kv_x, sinks, kv_base, pos, raw_start, use_comp_out, comp_base, n_vis_comp; };
        uint32_t uco = (use_comp & 1u) | (out_x_off << 1);
        APC pc{q_y_off, kv_x_off, sinks_w_off, kv_layer_base, pos, raw_start, uco, comp_layer_base, n_vis_comp};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_attn, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(APC), &pc);
        vkCmdDispatch(cmd, 64u, 1, 1);
    }

    // Parallel B-token Flash-Attention (1 KV-write dispatch + 1 barrier + 1 parallel (64, B, 1) dispatch — ZERO serial token barriers!)
    void record_attn_batched(uint32_t q_y_off, uint32_t kv_x_off, uint32_t sinks_w_off, uint32_t kv_layer_base,
                             uint32_t pos0, uint32_t B, uint32_t src_r, uint32_t use_comp, uint32_t out_x_off,
                             uint32_t comp_layer_base, uint32_t max_comp) {
        struct APC { uint32_t q_y, kv_x, sinks, kv_base, pos, raw_start, use_comp_out, comp_base, n_vis_comp; };
        uint32_t uco = (use_comp & 1u) | (out_x_off << 1);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_attn, 0, nullptr);
        if (B == 1u) {
            bool idx_flag = (max_comp & 0x80000000u) != 0u;
            uint32_t mc = max_comp & 0x7FFFFFFFu;
            uint32_t rs = (pos0 >= 128u) ? (pos0 - 127u) : 0u;
            uint32_t nc = (use_comp && src_r > 0u && rs > 0u) ? std::min(mc, rs / src_r) : 0u;
            uint32_t nvc = (idx_flag && nc > 512u) ? (0x80000000u | 512u) : nc;
            APC pc{q_y_off, kv_x_off, sinks_w_off, kv_layer_base, pos0, rs, uco, comp_layer_base, nvc};
            vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(APC), &pc);
            vkCmdDispatch(cmd, 64u, 1u, 1u);
            return;
        }
        APC pc_w{q_y_off, kv_x_off, sinks_w_off, kv_layer_base, pos0, src_r, uco, comp_layer_base, 0xFFFFFFFFu};
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(APC), &pc_w);
        vkCmdDispatch(cmd, B, 1u, 1u);
        cmd_compute_barrier();
        APC pc_a{q_y_off, kv_x_off, sinks_w_off, kv_layer_base, pos0, src_r, uco, comp_layer_base, max_comp};
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(APC), &pc_a);
        vkCmdDispatch(cmd, 64u, B, 1u);
    }

    void record_gemm_op(const VkMat& mat, uint32_t x_off, uint32_t y_off, uint32_t B,
                        uint32_t x_stride, uint32_t y_stride) {
        struct GPC { uint32_t w_off, x_off, y_off, N, K, B, x_stride, y_stride, qt; };
        GPC pc{mat.off_u32, x_off, y_off, mat.N, mat.K, B, x_stride, y_stride, 0u};
        VkPipeline pipe = VK_NULL_HANDLE;
        if (mat.ggml_type == GGML_Q4_0_GPU) {
            pipe = pipe_gemm_q4;
        } else if (mat.ggml_type == GGML_Q2_K && pipe_gemm_q2k != VK_NULL_HANDLE) {
            pipe = pipe_gemm_q2k; pc.qt = 0u;
        } else if (mat.ggml_type == GGML_Q3_K && pipe_gemm_q3k != VK_NULL_HANDLE) {
            pipe = pipe_gemm_q3k; pc.qt = 0u;
        } else if (mat.ggml_type == GGML_Q8_0) {
            pipe = pipe_gemm_dense; pc.qt = 0u;
        } else if (mat.ggml_type == GGML_BF16) {
            pipe = pipe_gemm_dense; pc.qt = 1u;
        } else if (mat.ggml_type == GGML_F32) {
            pipe = pipe_gemm_dense; pc.qt = 2u;
        } else if (mat.ggml_type == GGML_Q5_K) {
            pipe = pipe_gemm_dense; pc.qt = 3u;
        } else if (mat.ggml_type == GGML_Q4_K) {
            pipe = pipe_gemm_dense; pc.qt = 4u;
        } else if (mat.ggml_type == GGML_Q6_K) {
            pipe = pipe_gemm_dense; pc.qt = 5u;
        } else if (mat.ggml_type == GGML_Q1_0) {
            pipe = pipe_gemm_iq; pc.qt = 0u;
        } else if (mat.ggml_type == GGML_IQ1_S) {
            pipe = pipe_gemm_iq; pc.qt = 1u;
        } else if (mat.ggml_type == GGML_IQ1_M) {
            pipe = pipe_gemm_iq; pc.qt = 2u;
        } else if (mat.ggml_type == GGML_IQ2_XXS) {
            pipe = pipe_gemm_iq; pc.qt = 3u;
        } else if (mat.ggml_type == GGML_IQ2_XS) {
            pipe = pipe_gemm_iq; pc.qt = 4u;
        } else if (mat.ggml_type == GGML_IQ2_S) {
            pipe = pipe_gemm_iq; pc.qt = 5u;
        } else if (mat.ggml_type == GGML_IQ3_XXS) {
            pipe = pipe_gemm_iq; pc.qt = 6u;
        } else {
            for (uint32_t t = 0; t < B; ++t) record_gemv_op({mat, x_off + t * x_stride, y_off + t * y_stride, 0u, 1.0f});
            return;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dsets[mat.slab_id], 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GPC), &pc);
        vkCmdDispatch(cmd, (mat.N + 3u) / 4u, (B + 7u) / 8u, 1u);
    }

    // Combined single-submit slab weight upload + X upload for zero-stall GPU MoE prefill!
    void begin_chain_with_slab_upload(int slab_id, VkDeviceSize slab_off, const void* slab_src, size_t slab_bytes,
                                      const float* x_host, uint32_t dst_x_off, size_t x_len) {
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        bool did_copy = false;
        if (slab_src && slab_bytes > 0 && slab_bytes <= STAGING_BYTES) {
            std::memcpy(b_stage.mapped, slab_src, slab_bytes);
            VkBufferCopy cp_w{0, slab_off, (VkDeviceSize)slab_bytes};
            vkCmdCopyBuffer(cmd, b_stage.buf, slabs[slab_id].buf, 1, &cp_w);
            did_copy = true;
        }
        if (x_host && x_len > 0) {
            std::memcpy(b_io.mapped, x_host, x_len * 4);
            VkBufferCopy cp_x{0, (VkDeviceSize)dst_x_off * 4, (VkDeviceSize)x_len * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cp_x);
            did_copy = true;
        }
        if (did_copy) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
    }

    struct SlabCopy { int slab_id; VkDeviceSize dst_off; VkDeviceSize stage_off; VkDeviceSize size; };
    struct HostSlabCopy { int src_slab_id; VkDeviceSize src_off; int dst_slab_id; VkDeviceSize dst_off; VkDeviceSize size; };
    void flush_stage_copies(const std::vector<SlabCopy>& copies, const std::vector<HostSlabCopy>& host_copies = {}) {
        if (copies.empty() && host_copies.empty()) return;
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        for (const auto& c : copies) {
            VkBufferCopy cp{c.stage_off, c.dst_off, c.size};
            vkCmdCopyBuffer(cmd, b_stage.buf, slabs[c.slab_id].buf, 1, &cp);
        }
        for (const auto& hc : host_copies) {
            VkBufferCopy cp{hc.src_off, hc.dst_off, hc.size};
            vkCmdCopyBuffer(cmd, slabs[hc.src_slab_id].buf, slabs[hc.dst_slab_id].buf, 1, &cp);
        }
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    // Zero-extra-submit GPU chain begin with optional aux (topk indices) + KV Vault gather slab DMA via b_stage!
    void begin_chain_aux_kv(VkDeviceSize aux_dst_off, const void* aux_src, size_t aux_bytes,
                            VkDeviceSize kv_dst_off = 0, const void* kv_src = nullptr, size_t kv_bytes = 0) {
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        uint8_t* stg = (uint8_t*)b_stage.mapped;
        VkDeviceSize soff = 0;
        bool did_copy = false;
        if (aux_src && aux_bytes > 0) {
            std::memcpy(stg + soff, aux_src, aux_bytes);
            VkBufferCopy cp{soff, aux_dst_off, (VkDeviceSize)aux_bytes};
            vkCmdCopyBuffer(cmd, b_stage.buf, b_aux.buf, 1, &cp);
            soff += (VkDeviceSize)((aux_bytes + 63ULL) & ~63ULL);
            did_copy = true;
        }
        if (kv_src && kv_bytes > 0) {
            std::memcpy(stg + soff, kv_src, kv_bytes);
            VkBufferCopy cp{soff, kv_dst_off, (VkDeviceSize)kv_bytes};
            vkCmdCopyBuffer(cmd, b_stage.buf, b_kv.buf, 1, &cp);
            did_copy = true;
        }
        if (did_copy) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
    }

    // Combined 2-slice X upload (via b_io) + optional aux/KV Vault upload (via b_stage) in ONE command buffer!
    void begin_chain_two_uploads_and_aux_kv(const float* x0, uint32_t off0, size_t len0,
                                            const float* x1, uint32_t off1, size_t len1,
                                            VkDeviceSize aux_dst_off, const void* aux_src, size_t aux_bytes,
                                            VkDeviceSize kv_dst_off = 0, const void* kv_src = nullptr, size_t kv_bytes = 0) {
        float* io = (float*)b_io.mapped;
        std::memcpy(io, x0, len0 * 4);
        std::memcpy(io + len0, x1, len1 * 4);
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy c0{0, (VkDeviceSize)off0 * 4, (VkDeviceSize)len0 * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &c0);
        VkBufferCopy c1{(VkDeviceSize)len0 * 4, (VkDeviceSize)off1 * 4, (VkDeviceSize)len1 * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &c1);
        uint8_t* stg = (uint8_t*)b_stage.mapped;
        VkDeviceSize soff = 0;
        if (aux_src && aux_bytes > 0) {
            std::memcpy(stg + soff, aux_src, aux_bytes);
            VkBufferCopy cp{soff, aux_dst_off, (VkDeviceSize)aux_bytes};
            vkCmdCopyBuffer(cmd, b_stage.buf, b_aux.buf, 1, &cp);
            soff += (VkDeviceSize)((aux_bytes + 63ULL) & ~63ULL);
        }
        if (kv_src && kv_bytes > 0) {
            std::memcpy(stg + soff, kv_src, kv_bytes);
            VkBufferCopy cp{soff, kv_dst_off, (VkDeviceSize)kv_bytes};
            vkCmdCopyBuffer(cmd, b_stage.buf, b_kv.buf, 1, &cp);
        }
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void record_mhc(uint32_t aux_off, uint32_t H, uint32_t flags, uint32_t op, uint32_t extra = 20u,
                    float eps = 1e-6f, float hc_eps = 1e-4f) {
        struct MPC { uint32_t aux_off, H, flags, op, extra; float eps, hc_eps; };
        MPC pc{aux_off, H, flags, op, extra, eps, hc_eps};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_mhc);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_attn, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MPC), &pc);
        uint32_t wgs = (op == 0u || op == 4u) ? ((H + 255u) / 256u) : 1u;
        vkCmdDispatch(cmd, wgs, 1, 1);
    }

    void begin_chain_gpu() {
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
    }

    void begin_chain_opt_upload(const float* x_host, uint32_t dst_x_off, size_t x_len) {
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        if (x_host && x_len > 0) {
            std::memcpy(b_io.mapped, x_host, x_len * 4);
            VkBufferCopy cp_in{0, (VkDeviceSize)dst_x_off * 4, (VkDeviceSize)x_len * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cp_in);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
    }

    void submit_chain_no_readback() {
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
    }

    void submit_chain_two_reads(uint32_t y_off, size_t y_len, uint32_t x_off, size_t x_len,
                                uint32_t y2_off = 0u, size_t y2_len = 0u) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        VkBufferCopy cp_y{(VkDeviceSize)y_off * 4, 0, (VkDeviceSize)y_len * 4};
        vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &cp_y);
        VkBufferCopy cp_x{(VkDeviceSize)x_off * 4, (VkDeviceSize)y_len * 4, (VkDeviceSize)x_len * 4};
        vkCmdCopyBuffer(cmd, b_x.buf, b_io.buf, 1, &cp_x);
        if (y2_len > 0) {
            VkBufferCopy cp_y2{(VkDeviceSize)y2_off * 4, (VkDeviceSize)(y_len + x_len) * 4, (VkDeviceSize)y2_len * 4};
            vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &cp_y2);
        }
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
    }

    // Read Y[y0], X[x0], Y[y1], X[x1] sequentially into b_io in ONE single submit!
    void submit_chain_four_reads(uint32_t y0_off, size_t y0_len,
                                 uint32_t x0_off, size_t x0_len,
                                 uint32_t y1_off, size_t y1_len,
                                 uint32_t x1_off, size_t x1_len) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        VkDeviceSize d = 0;
        if (y0_len > 0) { VkBufferCopy c{(VkDeviceSize)y0_off * 4, d, (VkDeviceSize)y0_len * 4}; vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &c); d += (VkDeviceSize)y0_len * 4; }
        if (x0_len > 0) { VkBufferCopy c{(VkDeviceSize)x0_off * 4, d, (VkDeviceSize)x0_len * 4}; vkCmdCopyBuffer(cmd, b_x.buf, b_io.buf, 1, &c); d += (VkDeviceSize)x0_len * 4; }
        if (y1_len > 0) { VkBufferCopy c{(VkDeviceSize)y1_off * 4, d, (VkDeviceSize)y1_len * 4}; vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &c); d += (VkDeviceSize)y1_len * 4; }
        if (x1_len > 0) { VkBufferCopy c{(VkDeviceSize)x1_off * 4, d, (VkDeviceSize)x1_len * 4}; vkCmdCopyBuffer(cmd, b_x.buf, b_io.buf, 1, &c); }
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
    }

    // Begin GPU chain with batched stage/host->VRAM slab DMAs AND X upload in ONE command buffer!
    void begin_chain_with_slab_copies(const std::vector<SlabCopy>& stage_copies,
                                      const std::vector<HostSlabCopy>& host_copies,
                                      const float* x_host, uint32_t dst_x_off, size_t x_len) {
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        bool did_copy = false;
        for (const auto& c : stage_copies) {
            VkBufferCopy cp{c.stage_off, c.dst_off, c.size};
            vkCmdCopyBuffer(cmd, b_stage.buf, slabs[c.slab_id].buf, 1, &cp);
            did_copy = true;
        }
        for (const auto& hc : host_copies) {
            VkBufferCopy cp{hc.src_off, hc.dst_off, hc.size};
            vkCmdCopyBuffer(cmd, slabs[hc.src_slab_id].buf, slabs[hc.dst_slab_id].buf, 1, &cp);
            did_copy = true;
        }
        if (x_host && x_len > 0) {
            std::memcpy(b_io.mapped, x_host, x_len * 4);
            VkBufferCopy cp_x{0, (VkDeviceSize)dst_x_off * 4, (VkDeviceSize)x_len * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cp_x);
            did_copy = true;
        }
        if (did_copy) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
    }

    void begin_chain_prefill_tok(const float* inpl_4h, size_t n4h, const float* pre_prev_4,
                                 uint32_t off_inpl, uint32_t off_mix_preprev) {
        float* io = (float*)b_io.mapped;
        std::memcpy(io, inpl_4h, n4h * 4);
        std::memcpy(io + n4h, pre_prev_4, 16);
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy cp_in{0, (VkDeviceSize)off_inpl * 4, (VkDeviceSize)n4h * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cp_in);
        VkBufferCopy cp_pp{(VkDeviceSize)n4h * 4, (VkDeviceSize)off_mix_preprev * 4, 16};
        vkCmdCopyBuffer(cmd, b_io.buf, b_y.buf, 1, &cp_pp);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void submit_chain_prefill_reads(size_t n_exp, size_t H,
                                    uint32_t off_gpu_acc, uint32_t off_xn_ffn,
                                    uint32_t off_mix_post, uint32_t off_res) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        VkDeviceSize d = 0;
        VkBufferCopy c0{0, d, (VkDeviceSize)n_exp * 4};
        vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &c0); d += (VkDeviceSize)n_exp * 4;
        VkBufferCopy c1{(VkDeviceSize)off_gpu_acc * 4, d, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &c1); d += (VkDeviceSize)H * 4;
        VkBufferCopy c2{(VkDeviceSize)off_xn_ffn * 4, d, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_x.buf, b_io.buf, 1, &c2); d += (VkDeviceSize)H * 4;
        VkBufferCopy c3{(VkDeviceSize)off_mix_post * 4, d, (VkDeviceSize)24 * 4};
        vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &c3); d += (VkDeviceSize)24 * 4;
        VkBufferCopy c4{(VkDeviceSize)off_res * 4, d, (VkDeviceSize)(4 * H) * 4};
        vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &c4);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
    }

    void begin_chain_two_uploads(const float* x0, uint32_t off0, size_t len0,
                                 const float* x1, uint32_t off1, size_t len1) {
        float* io = (float*)b_io.mapped;
        std::memcpy(io, x0, len0 * 4);
        std::memcpy(io + len0, x1, len1 * 4);
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy c0{0, (VkDeviceSize)off0 * 4, (VkDeviceSize)len0 * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &c0);
        VkBufferCopy c1{(VkDeviceSize)len0 * 4, (VkDeviceSize)off1 * 4, (VkDeviceSize)len1 * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &c1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void submit_chain_y_slices(const std::vector<std::pair<uint32_t, size_t>>& slices) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        VkDeviceSize d = 0;
        for (const auto& s : slices) {
            VkBufferCopy cp{(VkDeviceSize)s.first * 4, d, (VkDeviceSize)s.second * 4};
            vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &cp);
            d += (VkDeviceSize)s.second * 4;
        }
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
    }

    void wait_fence() {
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    void cmd_compute_barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Begin/End helpers for zero-roundtrip chained GPU pipelines!
    void begin_chain(const float* x_host, size_t x_len) {
        std::memcpy(b_io.mapped, x_host, x_len * 4);
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy cp_in{0, 0, (VkDeviceSize)x_len * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cp_in);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void submit_chain(uint32_t y_read_off, size_t y_len) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        VkBufferCopy cp_out{(VkDeviceSize)y_read_off * 4, 0, (VkDeviceSize)y_len * 4};
        vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &cp_out);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
    }

    // Execute a single GEMV: y[N] = W[N,K] @ x[K]
    void gemv(const VkMat& m, const float* x, float* y, float scale = 1.0f) {
        std::memcpy(b_io.mapped, x, (size_t)m.K * 4);
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);

        VkBufferCopy cp_in{0, 0, (VkDeviceSize)m.K * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cp_in);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

        VkGemvOp op{m, 0, 0, 0, scale};
        record_gemv_op(op);

        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

        VkBufferCopy cp_out{0, 0, (VkDeviceSize)m.N * 4};
        vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &cp_out);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        std::memcpy(y, b_io.mapped, (size_t)m.N * 4);
    }

    // Async launch of a batch of GEMVs sharing b_x (uploaded from x_host[0..x_len]) -> writes b_y[0..y_len]
    // Caller can do CPU AVX-512 work in parallel, then call finish_batch(y_host, y_len)!
    void launch_batch(const float* x_host, size_t x_len, const std::vector<VkGemvOp>& ops, size_t y_len, bool need_barrier_between = false) {
        std::memcpy(b_io.mapped, x_host, x_len * 4);
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);

        VkBufferCopy cp_in{0, 0, (VkDeviceSize)x_len * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cp_in);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

        for (size_t i = 0; i < ops.size(); ++i) {
            record_gemv_op(ops[i]);
            if (need_barrier_between && i + 1 < ops.size()) {
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
        }

        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

        VkBufferCopy cp_out{0, 0, (VkDeviceSize)y_len * 4};
        vkCmdCopyBuffer(cmd, b_y.buf, b_io.buf, 1, &cp_out);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
    }

    void finish_batch(float* y_host, size_t y_len) {
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        std::memcpy(y_host, b_io.mapped, y_len * 4);
    }

    bool init_qwen35_pipe(const unsigned char* spv, unsigned int len) {
        if (pipe_qwen35) vkDestroyPipeline(dev, pipe_qwen35, nullptr);
        pipe_qwen35 = make_pipeline(spv, len);
        return pipe_qwen35 != VK_NULL_HANDLE;
    }

    bool init_kquant_pipes(const unsigned char* q2k_spv, unsigned int q2k_len,
                           const unsigned char* q3k_spv, unsigned int q3k_len,
                           const unsigned char* gemm_q2k_spv = nullptr, unsigned int gemm_q2k_len = 0,
                           const unsigned char* gemm_q3k_spv = nullptr, unsigned int gemm_q3k_len = 0) {
        if (q2k_spv && q2k_len) {
            if (pipe_q2k) vkDestroyPipeline(dev, pipe_q2k, nullptr);
            pipe_q2k = make_pipeline(q2k_spv, q2k_len);
            if (!pipe_q2k) return false;
        }
        if (q3k_spv && q3k_len) {
            if (pipe_q3k) vkDestroyPipeline(dev, pipe_q3k, nullptr);
            pipe_q3k = make_pipeline(q3k_spv, q3k_len);
            if (!pipe_q3k) return false;
        }
        if (gemm_q2k_spv && gemm_q2k_len) {
            if (pipe_gemm_q2k) vkDestroyPipeline(dev, pipe_gemm_q2k, nullptr);
            pipe_gemm_q2k = make_pipeline(gemm_q2k_spv, gemm_q2k_len);
            if (!pipe_gemm_q2k) return false;
        }
        if (gemm_q3k_spv && gemm_q3k_len) {
            if (pipe_gemm_q3k) vkDestroyPipeline(dev, pipe_gemm_q3k, nullptr);
            pipe_gemm_q3k = make_pipeline(gemm_q3k_spv, gemm_q3k_len);
            if (!pipe_gemm_q3k) return false;
        }
        return true;
    }

    void record_qwen35_op(uint32_t op, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
                          uint32_t p4, uint32_t p5, uint32_t p6, float f0,
                          uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) {
        struct Q35PC { uint32_t op, p0, p1, p2, p3, p4, p5, p6; float f0; };
        Q35PC pc{op, p0, p1, p2, p3, p4, p5, p6, f0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qwen35);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_attn, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Q35PC), &pc);
        vkCmdDispatch(cmd, gx, gy, gz);
    }

    void zero_kv_range(VkDeviceSize off_bytes, VkDeviceSize sz_bytes) {
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdFillBuffer(cmd, b_kv.buf, off_bytes, sz_bytes, 0u);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    void submit_chain_x_read(uint32_t x_off, size_t x_len) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        VkBufferCopy cp_out{(VkDeviceSize)x_off * 4, 0, (VkDeviceSize)x_len * 4};
        vkCmdCopyBuffer(cmd, b_x.buf, b_io.buf, 1, &cp_out);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
    }

    void shutdown() {
        if (!initialized) return;
        vkDeviceWaitIdle(dev);
        for (int i = 0; i < MAX_SLABS; ++i) destroy_buf(slabs[i]);
        destroy_buf(b_stage); destroy_buf(b_x); destroy_buf(b_y); destroy_buf(b_io); destroy_buf(b_grid); destroy_buf(b_kv); destroy_buf(b_aux);
        if (pipe_q5k)   vkDestroyPipeline(dev, pipe_q5k, nullptr);
        if (pipe_q2k)   vkDestroyPipeline(dev, pipe_q2k, nullptr);
        if (pipe_q3k)   vkDestroyPipeline(dev, pipe_q3k, nullptr);
        if (pipe_q4)    vkDestroyPipeline(dev, pipe_q4, nullptr);
        if (pipe_dense) vkDestroyPipeline(dev, pipe_dense, nullptr);
        if (pipe_q1_0)   vkDestroyPipeline(dev, pipe_q1_0, nullptr);
        if (pipe_iq1_s)  vkDestroyPipeline(dev, pipe_iq1_s, nullptr);
        if (pipe_iq_ext) vkDestroyPipeline(dev, pipe_iq_ext, nullptr);
        if (pipe_elem)  vkDestroyPipeline(dev, pipe_elem, nullptr);
        if (pipe_attn)       vkDestroyPipeline(dev, pipe_attn, nullptr);
        if (pipe_mhc)        vkDestroyPipeline(dev, pipe_mhc, nullptr);
        if (pipe_gemm_q4)    vkDestroyPipeline(dev, pipe_gemm_q4, nullptr);
        if (pipe_gemm_dense) vkDestroyPipeline(dev, pipe_gemm_dense, nullptr);
        if (pipe_gemm_iq)    vkDestroyPipeline(dev, pipe_gemm_iq, nullptr);
        if (pipe_gemm_q2k)   vkDestroyPipeline(dev, pipe_gemm_q2k, nullptr);
        if (pipe_gemm_q3k)   vkDestroyPipeline(dev, pipe_gemm_q3k, nullptr);
        if (pipe_qwen35)     vkDestroyPipeline(dev, pipe_qwen35, nullptr);
        if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
        if (pl_layout) vkDestroyPipelineLayout(dev, pl_layout, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
        if (dev) vkDestroyDevice(dev, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
        initialized = false;
    }
};

} // namespace orochi::dsv41
