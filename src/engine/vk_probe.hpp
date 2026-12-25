#pragma once
// vk_probe.hpp — Pure Vulkan 1.2 Multi-GPU Hardware & Subgroup Size Control Probe (0% CUDA · 0% Python)
// Enumerates all Vulkan physical devices with vendor, driver, DEVICE_LOCAL VRAM, subgroup min/max, and Wave32 control.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace orochi {

struct VulkanGpuInfo {
    uint32_t index = 0;
    std::string name;
    uint32_t vendor_id = 0;
    std::string vendor;
    std::string driver_name;
    std::string driver_info;
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint32_t api_version = 0;
    uint64_t vram_bytes = 0;
    double vram_mib = 0.0;
    double vram_gib = 0.0;
    uint32_t default_subgroup_size = 0;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
    uint32_t max_compute_workgroup_subgroups = 0;
    VkShaderStageFlags required_subgroup_size_stages = 0;
    bool has_subgroup_size_control = false;
    bool has_compute_full_subgroups = false;
    bool supports_wave32_control = false;
};

inline std::string vk_vendor_name(uint32_t vendor_id) {
    switch (vendor_id) {
        case 0x1002u: return "AMD";
        case 0x10DEu: return "NVIDIA";
        case 0x8086u: return "Intel";
        case 0x106Bu: return "Apple";
        case 0x13B5u: return "ARM";
        case 0x5143u: return "Qualcomm";
        default: {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "0x%04X", vendor_id);
            return std::string(buf);
        }
    }
}

// Inspect a SPIR-V binary's OpExecutionMode LocalSize X dimension to validate
// VUID-VkPipelineShaderStageCreateInfo-flags-02758 before setting REQUIRE_FULL_SUBGROUPS_BIT_EXT.
inline bool spv_local_size_x_divisible_by(const unsigned char* spv, unsigned int spv_len, uint32_t divisor) {
    if (!spv || spv_len < 20u || (spv_len & 3u) != 0u || divisor == 0u) return false;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(spv);
    const uint32_t nwords = spv_len >> 2u;
    if (words[0] != 0x07230203u) return false; // SPIR-V magic
    uint32_t i = 5u;
    while (i < nwords) {
        uint32_t hdr = words[i];
        uint32_t wc = hdr >> 16u;
        uint32_t op = hdr & 0xFFFFu;
        if (wc == 0u || i + wc > nwords) break;
        if (op == 54u) break; // OpFunction — all OpExecutionMode precede functions
        // OpExecutionMode (16), ExecutionMode LocalSize (17): [hdr, entry_point, 17, lx, ly, lz]
        if (op == 16u && wc >= 6u && words[i + 2u] == 17u) {
            uint32_t lx = words[i + 3u];
            return (lx > 0u) && ((lx % divisor) == 0u);
        }
        i += wc;
    }
    return false;
}

inline VulkanGpuInfo query_vulkan_gpu_info(VkPhysicalDevice phys, uint32_t index) {
    VulkanGpuInfo info{};
    info.index = index;

    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, nullptr);
    std::vector<VkExtensionProperties> exts(ext_cnt);
    if (ext_cnt > 0) vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, exts.data());

    bool has_sg_ctrl_ext = false;
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) {
            has_sg_ctrl_ext = true;
            break;
        }
    }
#endif

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkPhysicalDeviceDriverProperties drv_props{};
    drv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    props2.pNext = &drv_props;
    drv_props.pNext = &sg_props;
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sg_ctrl_props{};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
    if (has_sg_ctrl_ext) {
        sg_props.pNext = &sg_ctrl_props;
    }
#endif
    vkGetPhysicalDeviceProperties2(phys, &props2);

    info.name = props2.properties.deviceName;
    info.vendor_id = props2.properties.vendorID;
    info.vendor = vk_vendor_name(props2.properties.vendorID);
    info.driver_name = drv_props.driverName;
    info.driver_info = drv_props.driverInfo;
    info.device_type = props2.properties.deviceType;
    info.api_version = props2.properties.apiVersion;
    info.default_subgroup_size = sg_props.subgroupSize;
    info.min_subgroup_size = sg_props.subgroupSize;
    info.max_subgroup_size = sg_props.subgroupSize;

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
        if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            info.vram_bytes = std::max<uint64_t>(info.vram_bytes, static_cast<uint64_t>(mp.memoryHeaps[h].size));
        }
    }
    info.vram_mib = static_cast<double>(info.vram_bytes) / (1024.0 * 1024.0);
    info.vram_gib = static_cast<double>(info.vram_bytes) / (1024.0 * 1024.0 * 1024.0);

#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
    if (has_sg_ctrl_ext) {
        info.min_subgroup_size = sg_ctrl_props.minSubgroupSize;
        info.max_subgroup_size = sg_ctrl_props.maxSubgroupSize;
        info.max_compute_workgroup_subgroups = sg_ctrl_props.maxComputeWorkgroupSubgroups;
        info.required_subgroup_size_stages = sg_ctrl_props.requiredSubgroupSizeStages;

        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sg_ctrl_feat{};
        sg_ctrl_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
        f2.pNext = &sg_ctrl_feat;
        vkGetPhysicalDeviceFeatures2(phys, &f2);

        info.has_subgroup_size_control = (sg_ctrl_feat.subgroupSizeControl == VK_TRUE);
        info.has_compute_full_subgroups = (sg_ctrl_feat.computeFullSubgroups == VK_TRUE);
        info.supports_wave32_control =
            info.has_subgroup_size_control &&
            ((info.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
            (info.min_subgroup_size <= 32u) && (32u <= info.max_subgroup_size);
    }
#endif
    return info;
}

inline std::vector<VulkanGpuInfo> probe_all_vulkan_gpus(bool print_table = true) {
    std::vector<VulkanGpuInfo> out;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "orochi-probe";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        if (print_table) std::fprintf(stderr, "[OROCHI PROBE] Failed to create Vulkan 1.2 instance.\n");
        return out;
    }

    uint32_t nd = 0;
    if (vkEnumeratePhysicalDevices(inst, &nd, nullptr) != VK_SUCCESS || nd == 0u) {
        if (print_table) std::fprintf(stderr, "[OROCHI PROBE] No Vulkan physical devices found.\n");
        vkDestroyInstance(inst, nullptr);
        return out;
    }

    std::vector<VkPhysicalDevice> devs(nd);
    if (vkEnumeratePhysicalDevices(inst, &nd, devs.data()) == VK_SUCCESS) {
        out.reserve(nd);
        for (uint32_t i = 0; i < nd; ++i) {
            out.push_back(query_vulkan_gpu_info(devs[i], i));
        }
    }
    vkDestroyInstance(inst, nullptr);

    if (print_table) {
        std::printf("================================================================================\n");
        std::printf("  OROCHI Vulkan 1.2 Multi-GPU Probe (%zu device%s)\n", out.size(), out.size() == 1 ? "" : "s");
        std::printf("================================================================================\n");
        for (const auto& g : out) {
            std::printf("  [%u] %-6s | %s\n", g.index, g.vendor.c_str(), g.name.c_str());
            std::printf("      Driver: %-20s | VRAM: %.0f MiB (%.2f GiB) | Subgroup: %u..%u (def %u) | Wave32 control: %s\n",
                        g.driver_name.empty() ? "unknown" : g.driver_name.c_str(),
                        g.vram_mib, g.vram_gib,
                        g.min_subgroup_size, g.max_subgroup_size, g.default_subgroup_size,
                        g.supports_wave32_control ? "ON" : "OFF");
        }
        std::printf("================================================================================\n");
        std::fflush(stdout);
    }
    return out;
}

} // namespace orochi
