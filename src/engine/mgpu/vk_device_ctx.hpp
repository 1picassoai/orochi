#pragma once
// vk_device_ctx.hpp — Self-Contained Per-GPU Vulkan 1.2 Compute Context for Multi-GPU Pipeline Parallelism
// Pure Vulkan 1.2 (0% CUDA · 0% Python · 0% host-RAM model mirroring):
//   - Enables VK_EXT_subgroup_size_control (requiredSubgroupSize = 32 + REQUIRE_FULL_SUBGROUPS_BIT_EXT)
//     for native RDNA3 (W7900 Mesa RADV) Wave32 correctness & peak bandwidth.
//   - Dynamic unlimited weight_slabs (3.5 GiB each -> scales to 48 GiB/card = 192 GiB across 4 GPUs).
//   - Single reusable 128 MiB host-pinned staging buffer (non-DEVICE_LOCAL for OCuLink non-ReBAR safety).
//   - Tiny HOST_CACHED hidden-state transfer mailbox for microsecond inter-GPU stage handoffs.
#include "../iq_quant.hpp"
#include "../iq_tables.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace orochi::mgpu {

// Standard GGML on-disk quantization type IDs
enum DiskGgmlType : uint32_t {
    DISK_F32     = 0,
    DISK_F16     = 1,
    DISK_Q4_0    = 2,
    DISK_Q4_1    = 3,
    DISK_Q5_0    = 6,
    DISK_Q5_1    = 7,
    DISK_Q8_0    = 8,
    DISK_Q2_K    = 10,
    DISK_Q3_K    = 11,
    DISK_Q4_K    = 12,
    DISK_Q5_K    = 13,
    DISK_Q6_K    = 14,
    DISK_IQ2_XXS = 16,
    DISK_IQ2_XS  = 17,
    DISK_IQ1_S   = 19,
    DISK_IQ4_NL  = 20,
    DISK_IQ2_S   = 22,
    DISK_IQ4_XS  = 23,
    DISK_IQ1_M   = 29,
    DISK_BF16    = 30,
    DISK_MXFP4   = 39,
    DISK_Q1_0    = 41,
};

// Native GPU storage format inside DEVICE_LOCAL Vulkan weight slabs
enum GpuQuantType : uint32_t {
    GPU_F32 = 0,
    GPU_F16,
    GPU_BF16,
    GPU_Q8_0,     // 36B / 32 weights (f32 d + i8[32])
    GPU_Q4_0,     // 20B / 32 weights (f32 d + 4 u32 sequential 4-bit nibbles)
    GPU_Q2_K,     // 84B / 256 weights (raw GGML, 21 u32)
    GPU_Q3_K,     // 116B / 256 weights (f32 d + i8_sc[16] + hmask[32] + qs[64], 29 u32)
    GPU_Q4_K,     // 144B / 256 weights (raw GGML, 36 u32)
    GPU_Q5_K,     // 176B / 256 weights (raw GGML, 44 u32)
    GPU_Q6_K,     // 212B / 256 weights (f32 d + ql[128] + qh[64] + sc[16], 53 u32)
    GPU_Q1_0,     // 20B / 128 weights (f32 d + 4 u32 bits)
    GPU_IQ1_S,    // 52B / 256 weights (f32 d + qs[32] + qh[16], 13 u32)
    GPU_IQ1_M,    // 56B / 256 weights (raw GGML, 14 u32)
    GPU_IQ2_XXS,  // 68B / 256 weights (f32 d + qs[64], 17 u32)
    GPU_IQ2_XS,   // 76B / 256 weights (f32 d + qs[64] + sc[8], 19 u32)
    GPU_IQ2_S,    // 84B / 256 weights (f32 d + qs[32] + signs[32] + qh[8] + sc[8], 21 u32)
};

static inline GpuQuantType disk_to_gpu_quant(uint32_t dt) {
    switch (dt) {
        case DISK_F32:     return GPU_F32;
        case DISK_F16:     return GPU_F16;
        case DISK_BF16:    return GPU_BF16;
        case DISK_Q8_0:    return GPU_Q8_0;
        case DISK_Q4_0:    return GPU_Q4_0;
        case DISK_Q2_K:    return GPU_Q2_K;
        case DISK_Q3_K:    return GPU_Q3_K;
        case DISK_Q4_K:    return GPU_Q4_K;
        case DISK_Q5_K:    return GPU_Q5_K;
        case DISK_Q6_K:    return GPU_Q6_K;
        case DISK_Q1_0:    return GPU_Q1_0;
        case DISK_IQ1_S:   return GPU_IQ1_S;
        case DISK_IQ1_M:   return GPU_IQ1_M;
        case DISK_IQ2_XXS: return GPU_IQ2_XXS;
        case DISK_IQ2_XS:  return GPU_IQ2_XS;
        case DISK_IQ2_S:   return GPU_IQ2_S;
        // Fallback rare GGML formats (Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, MXFP4) -> virtually lossless Q8_0 on GPU
        default:           return GPU_Q8_0;
    }
}

static inline bool is_zero_repack_type(uint32_t dt) {
    return dt == DISK_F32 || dt == DISK_F16 || dt == DISK_BF16 ||
           dt == DISK_Q2_K || dt == DISK_Q4_K || dt == DISK_Q5_K || dt == DISK_IQ1_M;
}

static inline size_t gpu_row_bytes(GpuQuantType gt, int64_t K) {
    switch (gt) {
        case GPU_F32:     return (size_t)K * 4ULL;
        case GPU_F16:     return (size_t)K * 2ULL;
        case GPU_BF16:    return (size_t)K * 2ULL;
        case GPU_Q8_0:    return (size_t)((K + 31) / 32) * 36ULL;
        case GPU_Q4_0:    return (size_t)((K + 31) / 32) * 20ULL;
        case GPU_Q2_K:    return (size_t)((K + 255) / 256) * 84ULL;
        case GPU_Q3_K:    return (size_t)((K + 255) / 256) * 116ULL;
        case GPU_Q4_K:    return (size_t)((K + 255) / 256) * 144ULL;
        case GPU_Q5_K:    return (size_t)((K + 255) / 256) * 176ULL;
        case GPU_Q6_K:    return (size_t)((K + 255) / 256) * 212ULL;
        case GPU_Q1_0:    return (size_t)((K + 127) / 128) * 20ULL;
        case GPU_IQ1_S:   return (size_t)((K + 255) / 256) * 52ULL;
        case GPU_IQ1_M:   return (size_t)((K + 255) / 256) * 56ULL;
        case GPU_IQ2_XXS: return (size_t)((K + 255) / 256) * 68ULL;
        case GPU_IQ2_XS:  return (size_t)((K + 255) / 256) * 76ULL;
        case GPU_IQ2_S:   return (size_t)((K + 255) / 256) * 84ULL;
    }
    return 0;
}

static inline size_t gpu_matrix_bytes(GpuQuantType gt, uint32_t N, uint32_t K) {
    return (size_t)N * gpu_row_bytes(gt, K);
}

static inline const char* gpu_quant_name(GpuQuantType gt) {
    switch (gt) {
        case GPU_F32: return "F32";
        case GPU_F16: return "F16";
        case GPU_BF16: return "BF16";
        case GPU_Q8_0: return "Q8_0";
        case GPU_Q4_0: return "Q4_0";
        case GPU_Q2_K: return "Q2_K";
        case GPU_Q3_K: return "Q3_K";
        case GPU_Q4_K: return "Q4_K";
        case GPU_Q5_K: return "Q5_K";
        case GPU_Q6_K: return "Q6_K";
        case GPU_Q1_0: return "Q1_0";
        case GPU_IQ1_S: return "IQ1_S";
        case GPU_IQ1_M: return "IQ1_M";
        case GPU_IQ2_XXS: return "IQ2_XXS";
        case GPU_IQ2_XS: return "IQ2_XS";
        case GPU_IQ2_S: return "IQ2_S";
    }
    return "?";
}

struct SpvBlob {
    const unsigned char* data = nullptr;
    unsigned int len = 0;
};

struct MgpuShaderPack {
    SpvBlob gemv_q5k;      // Q5_K, Q4_K, Q6_K
    SpvBlob gemv_dense;    // Q8_0, BF16, F32
    SpvBlob gemv_q4;       // Q4_0_GPU
    SpvBlob gemv_q1_0;     // Q1_0
    SpvBlob gemv_iq1_s;    // IQ1_S
    SpvBlob gemv_iq_ext;   // IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S
    SpvBlob gemv_k23;      // Q2_K, Q3_K, F16
    SpvBlob gemv_k24_dp4a; // Hardware DP4A Q2_K & Q4_K (optional; falls back to FP32 if unavailable)
    SpvBlob gemm_dense;    // Q8_0, BF16, F32, Q5_K, Q4_K, Q6_K
    SpvBlob gemm_iq;       // Q1_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S
    SpvBlob gemm_q4;       // Q4_0_GPU
    SpvBlob gemm_k23;      // Q2_K, Q3_K, F16
    SpvBlob ops;           // RMSNorm, Add, BiasAdd, SwiGLU, GeGLU, RoPE+QKNorm, KVWrite, Softcap, QuantizeQ8_16
    SpvBlob attn_gqa;      // FP16 KV-cache Flash Online-Softmax GQA Attention
};

struct GpuInfo {
    int ordinal = 0;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    std::string name;
    uint32_t vendor_id = 0;
    VkPhysicalDeviceType dev_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint64_t total_vram_bytes = 0;
    uint64_t avail_vram_bytes = 0;
    bool has_mem_budget = false;
    bool has_subgroup_ctrl = false;
    bool has_dp4a_ext = false;
    uint32_t max_ssbo_range = 0;
};

// Shared Vulkan 1.2 instance that discovers and queries all available GPUs
struct VkMultiInstance {
    VkInstance inst = VK_NULL_HANDLE;
    std::vector<GpuInfo> gpus;

    ~VkMultiInstance() {
        if (inst != VK_NULL_HANDLE) {
            vkDestroyInstance(inst, nullptr);
            inst = VK_NULL_HANDLE;
        }
    }

    bool init() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "OROCHI-MGPU";
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
            std::fprintf(stderr, "[MGPU ERR] vkCreateInstance failed!\n");
            return false;
        }
        uint32_t nd = 0;
        vkEnumeratePhysicalDevices(inst, &nd, nullptr);
        if (nd == 0) {
            std::fprintf(stderr, "[MGPU ERR] No Vulkan physical devices found!\n");
            return false;
        }
        std::vector<VkPhysicalDevice> devs(nd);
        vkEnumeratePhysicalDevices(inst, &nd, devs.data());

        gpus.clear();
        for (uint32_t i = 0; i < nd; ++i) {
            VkPhysicalDevice d = devs[i];
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(d, &props);
            // Skip CPU software rasterizers (llvmpipe) unless it's the only device
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && nd > 1) continue;

            uint32_t ext_cnt = 0;
            vkEnumerateDeviceExtensionProperties(d, nullptr, &ext_cnt, nullptr);
            std::vector<VkExtensionProperties> exts(ext_cnt);
            if (ext_cnt > 0) vkEnumerateDeviceExtensionProperties(d, nullptr, &ext_cnt, exts.data());
            auto has_ext = [&](const char* name) {
                for (const auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
                return false;
            };

            GpuInfo gi;
            gi.ordinal = (int)gpus.size();
            gi.phys = d;
            gi.name = props.deviceName;
            gi.vendor_id = props.vendorID;
            gi.dev_type = props.deviceType;
            gi.max_ssbo_range = props.limits.maxStorageBufferRange;
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
            gi.has_subgroup_ctrl = has_ext(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
#endif
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
            gi.has_mem_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
#endif
#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
            gi.has_dp4a_ext = has_ext(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
#endif
            VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
            VkPhysicalDeviceMemoryBudgetPropertiesEXT mbp{};
            mbp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            if (gi.has_mem_budget) mp2.pNext = &mbp;
#endif
            vkGetPhysicalDeviceMemoryProperties2(d, &mp2);
            const auto& mp = mp2.memoryProperties;
            uint64_t best_total = 0;
            uint64_t best_avail = 0;
            for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
                if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    uint64_t hsz = (uint64_t)mp.memoryHeaps[h].size;
                    if (hsz > best_total) {
                        best_total = hsz;
                        best_avail = hsz;
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
                        if (gi.has_mem_budget && mbp.heapBudget[h] > 0) {
                            uint64_t bud = (uint64_t)mbp.heapBudget[h];
                            uint64_t use = (uint64_t)mbp.heapUsage[h];
                            best_avail = (bud > use) ? (bud - use) : 0ULL;
                        }
#endif
                    }
                }
            }
            gi.total_vram_bytes = best_total;
            gi.avail_vram_bytes = (best_avail > 0) ? best_avail : best_total;
            gpus.push_back(std::move(gi));
        }
        return !gpus.empty();
    }
};

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize alloc_size = 0;
    void* mapped = nullptr;
    bool is_device_local = false;
};

struct GpuMat {
    int slab_id = -1;
    uint32_t off_u32 = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    GpuQuantType qtype = GPU_F32;
    bool valid() const { return slab_id >= 0 && N > 0 && K > 0; }
};

class VkDeviceCtx {
public:
    static constexpr VkDeviceSize DEFAULT_SLAB_BYTES = (VkDeviceSize)3584ULL * 1024ULL * 1024ULL; // 3.5 GiB
    static constexpr VkDeviceSize STAGING_BYTES      = (VkDeviceSize)128ULL * 1024ULL * 1024ULL;  // 128 MiB
    static constexpr uint32_t MAX_DESCRIPTOR_SETS    = 256u; // up to ~250 slabs = 875 GiB VRAM/GPU

    int gpu_ordinal = 0;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = UINT32_MAX;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkPhysicalDeviceMemoryProperties mem_props{};
    std::string gpu_name;
    uint64_t total_vram_bytes = 0;
    uint64_t avail_vram_bytes = 0;
    uint64_t allocated_vram_bytes = 0;
    VkDeviceSize slab_cap_bytes = DEFAULT_SLAB_BYTES;

    bool wave32_enforced = false;
    bool full_subgroups_enforced = false;
    bool has_dp4a = false;

    // Unlimited dynamic weight slabs (3.5 GiB each -> full 48 GiB/card = 192 GiB across 4 GPUs!)
    std::vector<VkBuf> weight_slabs;
    std::vector<VkDeviceSize> slab_used;
    std::vector<VkDescriptorSet> slab_dsets;

    // Reusable 128 MiB host-pinned staging buffer (allocated during weight upload, releasable afterwards!)
    VkBuf b_stage;
    // Tiny HOST_CACHED hidden-state / logits transfer mailbox
    VkBuf b_mailbox;
    // Device-local compute buffers
    VkBuf b_x;
    VkBuf b_y;
    VkBuf b_aux;
    VkBuf b_grid;
    VkBuf b_kv;
    VkDeviceSize aux_used = 0;

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl_layout = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset_ops = VK_NULL_HANDLE; // binding 0=b_aux, 1=b_x, 2=b_y, 3=b_kv

    // Compute pipelines
    VkPipeline pipe_gemv_q5k    = VK_NULL_HANDLE;
    VkPipeline pipe_gemv_dense  = VK_NULL_HANDLE;
    VkPipeline pipe_gemv_q4     = VK_NULL_HANDLE;
    VkPipeline pipe_gemv_q1_0   = VK_NULL_HANDLE;
    VkPipeline pipe_gemv_iq1_s  = VK_NULL_HANDLE;
    VkPipeline pipe_gemv_iq_ext = VK_NULL_HANDLE;
    VkPipeline pipe_gemv_k23      = VK_NULL_HANDLE;
    VkPipeline pipe_gemv_k24_dp4a = VK_NULL_HANDLE;
    VkPipeline pipe_gemm_dense    = VK_NULL_HANDLE;
    VkPipeline pipe_gemm_iq     = VK_NULL_HANDLE;
    VkPipeline pipe_gemm_q4     = VK_NULL_HANDLE;
    VkPipeline pipe_gemm_k23    = VK_NULL_HANDLE;
    VkPipeline pipe_ops         = VK_NULL_HANDLE;
    VkPipeline pipe_attn        = VK_NULL_HANDLE;

    bool initialized = false;

    VkDeviceCtx() = default;
    VkDeviceCtx(const VkDeviceCtx&) = delete;
    VkDeviceCtx& operator=(const VkDeviceCtx&) = delete;
    ~VkDeviceCtx() { shutdown(); }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req, bool forbid_device_local = false) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if (!(bits & (1u << i))) continue;
            VkMemoryPropertyFlags pf = mem_props.memoryTypes[i].propertyFlags;
            if ((pf & req) != req) continue;
            if (forbid_device_local && (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
            return i;
        }
        return UINT32_MAX;
    }

    bool create_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags req,
                    VkBuf& out, bool map_it = false, bool prefer_non_device_local = false) {
        if (sz == 0) sz = 256;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        uint32_t mt = UINT32_MAX;
        if (prefer_non_device_local) {
            mt = find_mem_type(mr.memoryTypeBits, req, true);
        }
        if (mt == UINT32_MAX) {
            mt = find_mem_type(mr.memoryTypeBits, req, false);
        }
        if (mt == UINT32_MAX) {
            vkDestroyBuffer(dev, out.buf, nullptr);
            out.buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev, out.buf, nullptr);
            out.buf = VK_NULL_HANDLE;
            return false;
        }
        if (vkBindBufferMemory(dev, out.buf, out.mem, 0) != VK_SUCCESS) {
            vkFreeMemory(dev, out.mem, nullptr);
            vkDestroyBuffer(dev, out.buf, nullptr);
            out.buf = VK_NULL_HANDLE;
            out.mem = VK_NULL_HANDLE;
            return false;
        }
        out.size = sz;
        out.alloc_size = mr.size;
        out.is_device_local = (mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        if (out.is_device_local) allocated_vram_bytes += mr.size;
        if (map_it) {
            if (vkMapMemory(dev, out.mem, 0, sz, 0, &out.mapped) != VK_SUCCESS) {
                destroy_buf(out);
                return false;
            }
        }
        return true;
    }

    // Host-pinned non-ReBAR safe staging buffer (explicitly avoids DEVICE_LOCAL PCIe BAR!)
    bool create_host_pinned_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkBuf& out, bool want_cached) {
        VkMemoryPropertyFlags base = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (want_cached) {
            if (create_buf(sz, usage, base | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, out, true, true)) return true;
        }
        if (create_buf(sz, usage, base, out, true, true)) return true;
        return create_buf(sz, usage, base, out, true, false);
    }

    void destroy_buf(VkBuf& b) {
        if (b.mapped && b.mem) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
        if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) {
            if (b.is_device_local && allocated_vram_bytes >= b.alloc_size) {
                allocated_vram_bytes -= b.alloc_size;
            }
            vkFreeMemory(dev, b.mem, nullptr);
            b.mem = VK_NULL_HANDLE;
        }
        b.size = 0;
        b.alloc_size = 0;
        b.is_device_local = false;
    }

    bool ensure_staging(VkDeviceSize cap_bytes = STAGING_BYTES) {
        if (b_stage.buf != VK_NULL_HANDLE) return true;
        if (cap_bytes < (4ULL * 1024ULL * 1024ULL)) cap_bytes = 4ULL * 1024ULL * 1024ULL;
        return create_host_pinned_buf(cap_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, b_stage, false);
    }

    void release_staging() {
        if (dev && b_stage.buf != VK_NULL_HANDLE) {
            vkQueueWaitIdle(queue);
            destroy_buf(b_stage);
        }
    }

    VkPipeline make_pipeline(const SpvBlob& spv, bool force_wave32 = true) {
        if (!spv.data || spv.len == 0) return VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.len;
        smci.pCode = reinterpret_cast<const uint32_t*>(spv.data);
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS) return VK_NULL_HANDLE;

        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = sm;
        pci.stage.pName = "main";
        pci.layout = pl_layout;

#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_sg{};
        req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
        req_sg.requiredSubgroupSize = 32u;
        if (force_wave32 && wave32_enforced) {
            pci.stage.pNext = &req_sg;
            if (full_subgroups_enforced) {
                pci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            }
        }
#else
        (void)force_wave32;
#endif
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe);
        vkDestroyShaderModule(dev, sm, nullptr);
        return (r == VK_SUCCESS) ? pipe : VK_NULL_HANDLE;
    }

    bool init(const GpuInfo& gi,
              const MgpuShaderPack& shaders,
              VkDeviceSize x_bytes,
              VkDeviceSize y_bytes,
              VkDeviceSize mailbox_bytes,
              VkDeviceSize kv_bytes,
              VkDeviceSize aux_bytes = 16ULL * 1024ULL * 1024ULL) {
        gpu_ordinal = gi.ordinal;
        phys = gi.phys;
        gpu_name = gi.name;
        total_vram_bytes = gi.total_vram_bytes;
        avail_vram_bytes = gi.avail_vram_bytes;

        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        if (props.limits.maxStorageBufferRange > 0) {
            VkDeviceSize lim = (VkDeviceSize)props.limits.maxStorageBufferRange & ~4095ULL;
            if (lim >= 256ULL * 1024ULL * 1024ULL) {
                slab_cap_bytes = std::min(DEFAULT_SLAB_BYTES, lim);
            }
        }

        uint32_t qfc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, nullptr);
        std::vector<VkQueueFamilyProperties> qfp(qfc);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, qfp.data());
        qfam = UINT32_MAX;
        // Prefer dedicated compute queue if available, else any compute queue
        for (uint32_t i = 0; i < qfc; ++i) {
            if ((qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                qfam = i; break;
            }
        }
        if (qfam == UINT32_MAX) {
            for (uint32_t i = 0; i < qfc; ++i) {
                if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
            }
        }
        if (qfam == UINT32_MAX) {
            std::fprintf(stderr, "[MGPU ERR] GPU %d (%s) has no compute queue family!\n", gpu_ordinal, gpu_name.c_str());
            return false;
        }

        std::vector<const char*> dev_exts;
        void* pnext_head = nullptr;
        wave32_enforced = false;
        full_subgroups_enforced = false;
        has_dp4a = false;

#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sg_feat{};
        sg_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
        if (gi.has_subgroup_ctrl) {
            VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sg_props{};
            sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2.pNext = &sg_props;
            vkGetPhysicalDeviceProperties2(phys, &p2);

            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &sg_feat;
            vkGetPhysicalDeviceFeatures2(phys, &f2);

            if (sg_feat.subgroupSizeControl == VK_TRUE &&
                sg_props.minSubgroupSize <= 32u && sg_props.maxSubgroupSize >= 32u &&
                (sg_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
                wave32_enforced = true;
                full_subgroups_enforced = (sg_feat.computeFullSubgroups == VK_TRUE);
                dev_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
                sg_feat.pNext = pnext_head;
                pnext_head = &sg_feat;
            }
        }
#endif
#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dp4a_feat{};
        dp4a_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
        bool want_dp4a = true;
        if (const char* ndp = std::getenv("OROCHI_NO_DP4A")) want_dp4a = (std::atoi(ndp) == 0);
        if (want_dp4a && gi.has_dp4a_ext) {
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &dp4a_feat;
            vkGetPhysicalDeviceFeatures2(phys, &f2);
            if (dp4a_feat.shaderIntegerDotProduct == VK_TRUE) {
                has_dp4a = true;
                dev_exts.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
                dp4a_feat.pNext = pnext_head;
                pnext_head = &dp4a_feat;
            }
        }
#endif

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
        dci.pNext = pnext_head;

        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) {
            std::fprintf(stderr, "[MGPU ERR] vkCreateDevice failed on GPU %d (%s)\n", gpu_ordinal, gpu_name.c_str());
            return false;
        }
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfam;
        if (vkCreateCommandPool(dev, &cpci, nullptr, &cpool) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cpool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS) return false;

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) return false;

        // Allocate runtime buffers
        if (!create_host_pinned_buf(mailbox_bytes,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, b_mailbox, true)) {
            std::fprintf(stderr, "[MGPU ERR] GPU %d failed to alloc mailbox (%llu B)\n",
                         gpu_ordinal, (unsigned long long)mailbox_bytes);
            return false;
        }
        if (!create_buf(x_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_x)) return false;
        if (!create_buf(y_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_y)) return false;
        if (!create_buf(aux_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_aux)) return false;
        aux_used = 0;

        if (!create_buf(kv_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_kv)) {
            std::fprintf(stderr, "[MGPU ERR] GPU %d failed to alloc FP16 KV cache (%.2f GiB)\n",
                         gpu_ordinal, (double)kv_bytes / 1073741824.0);
            return false;
        }

        // Upload combined IQ lookup tables (30.8 KiB) to device-local L1-cached b_grid
        {
            using namespace orochi::dsv41;
            std::vector<uint8_t> grid_blob(sizeof(iq1s_grid) + sizeof(iq2xxs_grid) +
                                           sizeof(iq2xs_grid) + sizeof(ksigns_iq2xs) + sizeof(iq2s_grid), 0);
            size_t go = 0;
            std::memcpy(grid_blob.data() + go, iq1s_grid, sizeof(iq1s_grid)); go += sizeof(iq1s_grid);
            std::memcpy(grid_blob.data() + go, iq2xxs_grid, sizeof(iq2xxs_grid)); go += sizeof(iq2xxs_grid);
            std::memcpy(grid_blob.data() + go, iq2xs_grid, sizeof(iq2xs_grid)); go += sizeof(iq2xs_grid);
            std::memcpy(grid_blob.data() + go, ksigns_iq2xs, sizeof(ksigns_iq2xs)); go += sizeof(ksigns_iq2xs);
            std::memcpy(grid_blob.data() + go, iq2s_grid, sizeof(iq2s_grid));
            if (!create_buf(grid_blob.size(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_grid)) return false;
            // Small direct copy via b_mailbox so we don't need 128 MiB staging yet
            upload_via_mailbox(b_grid, 0, grid_blob.data(), grid_blob.size());
        }

        // Descriptor set layout: 4 storage buffer bindings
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
        if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;

        // 48-byte push constant covers both 28/36B GEMV/GEMM and 48B ops/attention shaders
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &pl_layout) != VK_SUCCESS) return false;

        // Build all compute pipelines (Wave32 enforced on all!)
        pipe_gemv_q5k    = make_pipeline(shaders.gemv_q5k, true);
        pipe_gemv_dense  = make_pipeline(shaders.gemv_dense, true);
        pipe_gemv_q4     = make_pipeline(shaders.gemv_q4, true);
        pipe_gemv_q1_0   = make_pipeline(shaders.gemv_q1_0, true);
        pipe_gemv_iq1_s  = make_pipeline(shaders.gemv_iq1_s, true);
        pipe_gemv_iq_ext = make_pipeline(shaders.gemv_iq_ext, true);
        pipe_gemv_k23    = make_pipeline(shaders.gemv_k23, true);
        pipe_gemv_k24_dp4a = VK_NULL_HANDLE;
        if (has_dp4a && shaders.gemv_k24_dp4a.data && shaders.gemv_k24_dp4a.len >= 20u) {
            uint32_t magic = 0u;
            std::memcpy(&magic, shaders.gemv_k24_dp4a.data, 4u);
            if (magic == 0x07230203u) {
                pipe_gemv_k24_dp4a = make_pipeline(shaders.gemv_k24_dp4a, true);
            }
        }
        if (pipe_gemv_k24_dp4a == VK_NULL_HANDLE) {
            has_dp4a = false;
        }
        pipe_gemm_dense  = make_pipeline(shaders.gemm_dense, true);
        pipe_gemm_iq     = make_pipeline(shaders.gemm_iq, true);
        pipe_gemm_q4     = make_pipeline(shaders.gemm_q4, true);
        pipe_gemm_k23    = make_pipeline(shaders.gemm_k23, true);
        pipe_ops         = make_pipeline(shaders.ops, true);
        pipe_attn        = make_pipeline(shaders.attn_gqa, true);

        if (!pipe_gemv_q5k || !pipe_gemv_dense || !pipe_gemv_q4 || !pipe_gemv_q1_0 ||
            !pipe_gemv_iq1_s || !pipe_gemv_iq_ext || !pipe_gemv_k23 ||
            !pipe_gemm_dense || !pipe_gemm_iq || !pipe_gemm_q4 || !pipe_gemm_k23 ||
            !pipe_ops || !pipe_attn) {
            std::fprintf(stderr, "[MGPU ERR] GPU %d failed creating one or more compute pipelines!\n", gpu_ordinal);
            return false;
        }

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u * MAX_DESCRIPTOR_SETS};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = MAX_DESCRIPTOR_SETS;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool) != VK_SUCCESS) return false;

        // Allocate descriptor set for ops & attention (0=b_aux, 1=b_x, 2=b_y, 3=b_kv)
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        if (vkAllocateDescriptorSets(dev, &dsai, &dset_ops) != VK_SUCCESS) return false;

        VkDescriptorBufferInfo obi[4] = {
            {b_aux.buf, 0, b_aux.size},
            {b_x.buf,   0, b_x.size},
            {b_y.buf,   0, b_y.size},
            {b_kv.buf,  0, b_kv.size},
        };
        VkWriteDescriptorSet ow[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            ow[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ow[i].dstSet = dset_ops;
            ow[i].dstBinding = i;
            ow[i].descriptorCount = 1;
            ow[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ow[i].pBufferInfo = &obi[i];
        }
        vkUpdateDescriptorSets(dev, 4, ow, 0, nullptr);

        initialized = true;
        return true;
    }

    // Reserve space in dynamic unlimited weight slabs; returns slab_id and byte offset
    bool reserve_weight_space(size_t nbytes, size_t remaining_hint_bytes, int& out_slab_id, VkDeviceSize& out_off) {
        size_t aligned = (nbytes + 15ULL) & ~15ULL;
        for (size_t i = 0; i < weight_slabs.size(); ++i) {
            if (slab_used[i] + aligned <= weight_slabs[i].size) {
                out_slab_id = (int)i;
                out_off = slab_used[i];
                slab_used[i] += aligned;
                return true;
            }
        }
        // Allocate new slab: capped at slab_cap_bytes (3.5 GiB), sized tightly if remaining_hint is smaller
        VkDeviceSize want = slab_cap_bytes;
        if (remaining_hint_bytes > 0) {
            VkDeviceSize tight = ((VkDeviceSize)remaining_hint_bytes + (64ULL * 1024ULL * 1024ULL) + 1048575ULL) & ~1048575ULL;
            if (tight < want) want = tight;
        }
        if (want < aligned) want = (aligned + 1048575ULL) & ~1048575ULL;
        if (want > slab_cap_bytes) {
            std::fprintf(stderr, "[MGPU ERR] GPU %d single tensor (%.2f GiB) exceeds maxStorageBufferRange (%.2f GiB)\n",
                         gpu_ordinal, (double)aligned / 1073741824.0, (double)slab_cap_bytes / 1073741824.0);
            return false;
        }
        if (weight_slabs.size() + 2 >= MAX_DESCRIPTOR_SETS) {
            std::fprintf(stderr, "[MGPU ERR] GPU %d exceeded descriptor set pool (%u)\n", gpu_ordinal, MAX_DESCRIPTOR_SETS);
            return false;
        }

        VkBuf slab;
        if (!create_buf(want, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, slab)) {
            // Retry with tighter fit if OS fragmented memory
            VkDeviceSize tighter = (aligned + (16ULL * 1024ULL * 1024ULL) + 1048575ULL) & ~1048575ULL;
            if (tighter >= want || !create_buf(tighter, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, slab)) {
                std::fprintf(stderr, "[MGPU ERR] GPU %d OOM allocating %.2f GiB weight slab (used %.2f / %.2f GiB)\n",
                             gpu_ordinal, (double)want / 1073741824.0,
                             (double)allocated_vram_bytes / 1073741824.0,
                             (double)total_vram_bytes / 1073741824.0);
                return false;
            }
        }

        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        if (vkAllocateDescriptorSets(dev, &dsai, &ds) != VK_SUCCESS) {
            destroy_buf(slab);
            return false;
        }
        VkDescriptorBufferInfo bi[4] = {
            {slab.buf,   0, slab.size},
            {b_x.buf,    0, b_x.size},
            {b_y.buf,    0, b_y.size},
            {b_grid.buf, 0, b_grid.size},
        };
        VkWriteDescriptorSet w[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(dev, 4, w, 0, nullptr);

        int sid = (int)weight_slabs.size();
        weight_slabs.push_back(slab);
        slab_used.push_back(aligned);
        slab_dsets.push_back(ds);
        out_slab_id = sid;
        out_off = 0;
        return true;
    }

    // Synchronous copy from b_stage[0..nbytes) -> weight_slabs[slab_id][dst_off..)
    bool copy_stage_to_slab(int slab_id, VkDeviceSize dst_off, size_t nbytes) {
        if (nbytes == 0) return true;
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy cp{0, dst_off, (VkDeviceSize)nbytes};
        vkCmdCopyBuffer(cmd, b_stage.buf, weight_slabs[slab_id].buf, 1, &cp);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
        return vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    // Small helper upload via b_mailbox (used for norms, biases, rope_inv_freq, IQ grid)
    bool upload_via_mailbox(const VkBuf& dst, VkDeviceSize dst_off, const void* src, size_t nbytes) {
        const uint8_t* p = (const uint8_t*)src;
        size_t sent = 0;
        while (sent < nbytes) {
            size_t chunk = std::min((size_t)b_mailbox.size, nbytes - sent);
            std::memcpy(b_mailbox.mapped, p + sent, chunk);
            vkResetFences(dev, 1, &fence);
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &bi);
            VkBufferCopy cp{0, dst_off + sent, (VkDeviceSize)chunk};
            vkCmdCopyBuffer(cmd, b_mailbox.buf, dst.buf, 1, &cp);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
            if (vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
            sent += chunk;
        }
        return true;
    }

    uint32_t upload_aux_f32(const float* data, size_t count) {
        size_t nb = count * 4ULL;
        size_t aligned = (nb + 15ULL) & ~15ULL;
        if (aux_used + aligned > b_aux.size) {
            std::fprintf(stderr, "[MGPU ERR] GPU %d b_aux overflow (%llu + %llu > %llu)\n",
                         gpu_ordinal, (unsigned long long)aux_used, (unsigned long long)aligned,
                         (unsigned long long)b_aux.size);
            return UINT32_MAX;
        }
        uint32_t f_off = (uint32_t)(aux_used >> 2);
        if (!upload_via_mailbox(b_aux, aux_used, data, nb)) return UINT32_MAX;
        aux_used += aligned;
        return f_off;
    }

    uint32_t upload_aux_f32(const std::vector<float>& v) {
        return upload_aux_f32(v.data(), v.size());
    }

    // ---- Command Recording Primitives ----
    void begin_cmd() {
        vkResetFences(dev, 1, &fence);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
    }

    bool wait_fence_low_latency() {
        for (int spin = 0; spin < 40000; ++spin) {
            VkResult r = vkGetFenceStatus(dev, fence);
            if (r == VK_SUCCESS) return true;
            if (r != VK_NOT_READY) return false;
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
        return vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool submit_and_wait() {
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
        return wait_fence_low_latency();
    }

    // Submit a pre-recorded reusable primary command buffer and wait on the device fence
    bool submit_cmd_and_wait(VkCommandBuffer cb) {
        vkResetFences(dev, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
        return wait_fence_low_latency();
    }

    void barrier_compute() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_transfer_to_compute() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_compute_to_transfer() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_transfer_to_host() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void cmd_copy_mailbox_to_x(uint32_t x_off_floats, uint32_t n_floats) {
        VkBufferCopy cp{0, (VkDeviceSize)x_off_floats * 4ULL, (VkDeviceSize)n_floats * 4ULL};
        vkCmdCopyBuffer(cmd, b_mailbox.buf, b_x.buf, 1, &cp);
    }

    void cmd_copy_mailbox_to_y(uint32_t y_off_floats, uint32_t n_floats) {
        VkBufferCopy cp{0, (VkDeviceSize)y_off_floats * 4ULL, (VkDeviceSize)n_floats * 4ULL};
        vkCmdCopyBuffer(cmd, b_mailbox.buf, b_y.buf, 1, &cp);
    }

    void cmd_copy_x_to_mailbox(uint32_t x_off_floats, uint32_t n_floats) {
        VkBufferCopy cp{(VkDeviceSize)x_off_floats * 4ULL, 0, (VkDeviceSize)n_floats * 4ULL};
        vkCmdCopyBuffer(cmd, b_x.buf, b_mailbox.buf, 1, &cp);
    }

    void cmd_copy_y_to_mailbox(uint32_t y_off_floats, uint32_t n_floats) {
        VkBufferCopy cp{(VkDeviceSize)y_off_floats * 4ULL, 0, (VkDeviceSize)n_floats * 4ULL};
        vkCmdCopyBuffer(cmd, b_y.buf, b_mailbox.buf, 1, &cp);
    }

    // Record B=1 GEMV: Y[y_off..] = W * X[x_off..]
    void cmd_gemv(const GpuMat& mat, uint32_t x_off, uint32_t y_off) {
        struct PC { uint32_t w_off, x_off, y_off, N, K, mode_qt; float scale; };
        PC pc{mat.off_u32, x_off, y_off, mat.N, mat.K, 0u, 1.0f};
        VkPipeline pipe = VK_NULL_HANDLE;
        uint32_t rows_per_wg = 8u;

        switch (mat.qtype) {
            case GPU_Q5_K:    pipe = pipe_gemv_q5k;    pc.mode_qt = (0u << 4); rows_per_wg = 8u; break;
            case GPU_Q4_K:    pipe = pipe_gemv_q5k;    pc.mode_qt = (1u << 4); rows_per_wg = 8u; break;
            case GPU_Q6_K:    pipe = pipe_gemv_q5k;    pc.mode_qt = (2u << 4); rows_per_wg = 8u; break;
            case GPU_Q2_K:    pipe = pipe_gemv_k23;    pc.mode_qt = (0u << 4); rows_per_wg = 8u; break;
            case GPU_Q3_K:    pipe = pipe_gemv_k23;    pc.mode_qt = (1u << 4); rows_per_wg = 8u; break;
            case GPU_F16:     pipe = pipe_gemv_k23;    pc.mode_qt = (2u << 4); rows_per_wg = 8u; break;
            case GPU_Q4_0:    pipe = pipe_gemv_q4;     pc.mode_qt = 0u;        rows_per_wg = 16u; break;
            case GPU_Q8_0: {
                pipe = pipe_gemv_dense;
                bool fast16 = (mat.N >= 128u);
                pc.mode_qt = fast16 ? 0u : 16u;
                rows_per_wg = fast16 ? 16u : 1u;
                break;
            }
            case GPU_BF16: {
                pipe = pipe_gemv_dense;
                bool fast16 = (mat.N >= 128u);
                pc.mode_qt = fast16 ? 1u : 17u;
                rows_per_wg = fast16 ? 16u : 1u;
                break;
            }
            case GPU_F32: {
                pipe = pipe_gemv_dense;
                bool fast16 = (mat.N >= 128u);
                pc.mode_qt = fast16 ? 2u : 18u;
                rows_per_wg = fast16 ? 16u : 1u;
                break;
            }
            case GPU_Q1_0:    pipe = pipe_gemv_q1_0;   pc.mode_qt = 0u;        rows_per_wg = 8u; break;
            case GPU_IQ1_S:   pipe = pipe_gemv_iq1_s;  pc.mode_qt = 0u;        rows_per_wg = 8u; break;
            case GPU_IQ1_M:   pipe = pipe_gemv_iq_ext; pc.mode_qt = (0u << 4); rows_per_wg = 8u; break;
            case GPU_IQ2_XXS: pipe = pipe_gemv_iq_ext; pc.mode_qt = (1u << 4); rows_per_wg = 8u; break;
            case GPU_IQ2_XS:  pipe = pipe_gemv_iq_ext; pc.mode_qt = (2u << 4); rows_per_wg = 8u; break;
            case GPU_IQ2_S:   pipe = pipe_gemv_iq_ext; pc.mode_qt = (3u << 4); rows_per_wg = 8u; break;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &slab_dsets[mat.slab_id], 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(cmd, (mat.N + rows_per_wg - 1u) / rows_per_wg, 1u, 1u);
    }

    bool can_dp4a(const GpuMat& mat) const {
        return has_dp4a && pipe_gemv_k24_dp4a != VK_NULL_HANDLE &&
               (mat.qtype == GPU_Q2_K || mat.qtype == GPU_Q4_K) &&
               ((mat.K & 255u) == 0u);
    }

    // Record B=1 Hardware DP4A GEMV for Q2_K / Q4_K reading pre-quantized Q8_16 at XBuf[x_q8_off..]
    void cmd_gemv_dp4a(const GpuMat& mat, uint32_t x_q8_off, uint32_t y_off) {
        struct PC { uint32_t w_off, x_off, y_off, N, K, mode_qt; float scale; };
        uint32_t qt = (mat.qtype == GPU_Q4_K) ? 1u : 0u;
        PC pc{mat.off_u32, x_q8_off, y_off, mat.N, mat.K, qt << 4u, 1.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemv_k24_dp4a);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &slab_dsets[mat.slab_id], 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(cmd, (mat.N + 7u) / 8u, 1u, 1u);
    }

    // Smart matmul: dispatches DP4A when B == 1 && can_dp4a(mat), otherwise falls back to FP32 GEMV/GEMM
    void cmd_matmul_dp4a(const GpuMat& mat, uint32_t x_off, uint32_t x_q8_off, uint32_t y_off,
                         uint32_t B, uint32_t x_stride, uint32_t y_stride) {
        if (B == 1u && can_dp4a(mat)) {
            cmd_gemv_dp4a(mat, x_q8_off, y_off);
        } else {
            cmd_matmul(mat, x_off, y_off, B, x_stride, y_stride);
        }
    }

    // Record batched GEMM (B >= 1; automatically dispatches fast GEMV when B == 1)
    void cmd_matmul(const GpuMat& mat, uint32_t x_off, uint32_t y_off,
                    uint32_t B, uint32_t x_stride, uint32_t y_stride) {
        if (B == 1u) {
            cmd_gemv(mat, x_off, y_off);
            return;
        }
        struct GPC { uint32_t w_off, x_off, y_off, N, K, B, x_stride, y_stride, qt; };
        GPC pc{mat.off_u32, x_off, y_off, mat.N, mat.K, B, x_stride, y_stride, 0u};
        VkPipeline pipe = VK_NULL_HANDLE;

        switch (mat.qtype) {
            case GPU_Q8_0:    pipe = pipe_gemm_dense; pc.qt = 0u; break;
            case GPU_BF16:    pipe = pipe_gemm_dense; pc.qt = 1u; break;
            case GPU_F32:     pipe = pipe_gemm_dense; pc.qt = 2u; break;
            case GPU_Q5_K:    pipe = pipe_gemm_dense; pc.qt = 3u; break;
            case GPU_Q4_K:    pipe = pipe_gemm_dense; pc.qt = 4u; break;
            case GPU_Q6_K:    pipe = pipe_gemm_dense; pc.qt = 5u; break;
            case GPU_Q2_K:    pipe = pipe_gemm_k23;   pc.qt = 0u; break;
            case GPU_Q3_K:    pipe = pipe_gemm_k23;   pc.qt = 1u; break;
            case GPU_F16:     pipe = pipe_gemm_k23;   pc.qt = 2u; break;
            case GPU_Q4_0:    pipe = pipe_gemm_q4;    pc.qt = 0u; break;
            case GPU_Q1_0:    pipe = pipe_gemm_iq;    pc.qt = 0u; break;
            case GPU_IQ1_S:   pipe = pipe_gemm_iq;    pc.qt = 1u; break;
            case GPU_IQ1_M:   pipe = pipe_gemm_iq;    pc.qt = 2u; break;
            case GPU_IQ2_XXS: pipe = pipe_gemm_iq;    pc.qt = 3u; break;
            case GPU_IQ2_XS:  pipe = pipe_gemm_iq;    pc.qt = 4u; break;
            case GPU_IQ2_S:   pipe = pipe_gemm_iq;    pc.qt = 5u; break;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &slab_dsets[mat.slab_id], 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GPC), &pc);
        vkCmdDispatch(cmd, (mat.N + 3u) / 4u, (B + 7u) / 8u, 1u);
    }

    struct OpsPC {
        uint32_t op, a_off, b_off, c_off, d_off, n0, n1, n2, n3, n4;
        float f0, f1;
    };

    void cmd_rmsnorm(uint32_t src_off, uint32_t dst_off, uint32_t w_aux_off,
                     uint32_t dim, uint32_t B, uint32_t src_stride, uint32_t dst_stride,
                     float eps, bool src_is_y = false, bool dst_is_y = false) {
        uint32_t flags = (src_is_y ? 1u : 0u) | (dst_is_y ? 2u : 0u);
        OpsPC pc{0u, src_off, dst_off, w_aux_off, 0u, dim, src_stride, dst_stride, flags, 0u, eps, 1.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ops);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_ops, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OpsPC), &pc);
        vkCmdDispatch(cmd, 1u, B, 1u);
    }

    void cmd_res_add(uint32_t y_src_off, uint32_t x_dst_off, uint32_t dim,
                     uint32_t B, uint32_t y_stride, uint32_t x_stride) {
        OpsPC pc{1u, y_src_off, x_dst_off, 0u, 0u, dim, y_stride, x_stride, 0u, 0u, 0.0f, 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ops);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_ops, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OpsPC), &pc);
        vkCmdDispatch(cmd, (dim + 255u) / 256u, B, 1u);
    }

    void cmd_bias_add_y(uint32_t y_off, uint32_t bias_aux_off, uint32_t dim, uint32_t B, uint32_t y_stride) {
        OpsPC pc{2u, y_off, 0u, bias_aux_off, 0u, dim, y_stride, 0u, 0u, 0u, 0.0f, 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ops);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_ops, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OpsPC), &pc);
        vkCmdDispatch(cmd, (dim + 255u) / 256u, B, 1u);
    }

    void cmd_act_mul(uint32_t gate_y_off, uint32_t up_y_off, uint32_t dst_x_off,
                     uint32_t ff, uint32_t B, uint32_t y_stride, uint32_t x_stride, bool use_geglu) {
        OpsPC pc{use_geglu ? 4u : 3u, gate_y_off, up_y_off, dst_x_off, 0u, ff, y_stride, x_stride, 0u, 0u, 0.0f, 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ops);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_ops, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OpsPC), &pc);
        vkCmdDispatch(cmd, (ff + 255u) / 256u, B, 1u);
    }

    void cmd_rope_q(uint32_t q_y_off, uint32_t rope_inv_aux_off, uint32_t qnorm_aux_off,
                    uint32_t n_heads, uint32_t head_dim, uint32_t rot_dim,
                    uint32_t pos0, uint32_t B, uint32_t q_stride, bool is_neox, float rms_eps) {
        OpsPC pc{5u, q_y_off, 0u, rope_inv_aux_off, qnorm_aux_off,
                 head_dim, rot_dim, pos0, is_neox ? 1u : 0u, q_stride, rms_eps, 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ops);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_ops, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OpsPC), &pc);
        vkCmdDispatch(cmd, n_heads, B, 1u);
    }

    void cmd_rope_kv_write(uint32_t k_y_off, uint32_t v_y_off, uint32_t rope_inv_aux_off,
                           uint32_t kv_layer_base_u32, uint32_t knorm_aux_off,
                           uint32_t n_kv_heads, uint32_t head_dim, uint32_t rot_dim,
                           uint32_t pos0, uint32_t B, uint32_t kv_stride, uint32_t max_ctx,
                           bool is_neox, float rms_eps) {
        uint32_t d_rot = (head_dim & 0xFFFFu) | ((rot_dim & 0xFFFFu) << 16);
        uint32_t ctx_neox = (max_ctx & 0x7FFFFFFFu) | (is_neox ? 0x80000000u : 0u);
        OpsPC pc{6u, k_y_off, v_y_off, rope_inv_aux_off, kv_layer_base_u32,
                 d_rot, kv_stride, pos0, knorm_aux_off, ctx_neox, rms_eps, 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ops);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_ops, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OpsPC), &pc);
        vkCmdDispatch(cmd, n_kv_heads, B, 1u);
    }

    void cmd_attn_gqa(uint32_t q_y_off, uint32_t out_x_off, uint32_t kv_layer_base_u32,
                      uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                      uint32_t q_stride, uint32_t out_stride, uint32_t pos0, uint32_t B,
                      uint32_t max_ctx, uint32_t sliding_window, float attn_scale, float attn_softcap) {
        struct APC {
            uint32_t q_off, out_off, kv_base, heads_packed, head_dim, q_stride, out_stride;
            uint32_t pos0, max_ctx, sliding_window;
            float attn_scale, attn_softcap;
        };
        uint32_t hp = (n_heads & 0xFFFFu) | ((n_kv_heads & 0xFFFFu) << 16);
        APC pc{q_y_off, out_x_off, kv_layer_base_u32, hp, head_dim, q_stride, out_stride,
               pos0, max_ctx, sliding_window, attn_scale, attn_softcap};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_ops, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(APC), &pc);
        vkCmdDispatch(cmd, n_heads, B, 1u);
    }

    void cmd_logit_softcap(uint32_t y_off, uint32_t vocab_size, float softcap, float scale) {
        OpsPC pc{7u, y_off, 0u, 0u, 0u, vocab_size, 0u, 0u, 0u, 0u, softcap, scale};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ops);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_ops, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OpsPC), &pc);
        vkCmdDispatch(cmd, (vocab_size + 255u) / 256u, 1u, 1u);
    }

    void cmd_quantize_q8(uint32_t src_off, uint32_t dst_q8_off, uint32_t K, bool src_is_y = false) {
        OpsPC pc{8u, src_off, dst_q8_off, 0u, 0u, K, 0u, 0u, src_is_y ? 1u : 0u, 0u, 0.0f, 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ops);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &dset_ops, 0, nullptr);
        vkCmdPushConstants(cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OpsPC), &pc);
        vkCmdDispatch(cmd, (K + 255u) / 256u, 1u, 1u);
    }

    void shutdown() {
        if (dev == VK_NULL_HANDLE) return;
        vkDeviceWaitIdle(dev);

        auto dp = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(dev, p, nullptr); p = VK_NULL_HANDLE; } };
        dp(pipe_gemv_q5k); dp(pipe_gemv_dense); dp(pipe_gemv_q4); dp(pipe_gemv_q1_0);
        dp(pipe_gemv_iq1_s); dp(pipe_gemv_iq_ext); dp(pipe_gemv_k23); dp(pipe_gemv_k24_dp4a);
        dp(pipe_gemm_dense); dp(pipe_gemm_iq); dp(pipe_gemm_q4); dp(pipe_gemm_k23);
        dp(pipe_ops); dp(pipe_attn);

        if (dpool) { vkDestroyDescriptorPool(dev, dpool, nullptr); dpool = VK_NULL_HANDLE; }
        if (pl_layout) { vkDestroyPipelineLayout(dev, pl_layout, nullptr); pl_layout = VK_NULL_HANDLE; }
        if (dsl) { vkDestroyDescriptorSetLayout(dev, dsl, nullptr); dsl = VK_NULL_HANDLE; }

        for (auto& s : weight_slabs) destroy_buf(s);
        weight_slabs.clear();
        slab_used.clear();
        slab_dsets.clear();

        destroy_buf(b_stage);
        destroy_buf(b_mailbox);
        destroy_buf(b_x);
        destroy_buf(b_y);
        destroy_buf(b_aux);
        destroy_buf(b_grid);
        destroy_buf(b_kv);

        if (fence) { vkDestroyFence(dev, fence, nullptr); fence = VK_NULL_HANDLE; }
        if (cpool) { vkDestroyCommandPool(dev, cpool, nullptr); cpool = VK_NULL_HANDLE; }
        vkDestroyDevice(dev, nullptr);
        dev = VK_NULL_HANDLE;
        initialized = false;
    }
};

} // namespace orochi::mgpu
