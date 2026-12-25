#pragma once
#ifndef _WIN32
#include <sys/mman.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 0
#endif
static inline int madvise(void*, size_t, int) { return 0; }
#endif
// vk_dense_engine.hpp — Model-Agnostic Pure Vulkan 1.2 Full 4-bit S4 + Dual-Brain AVX2 Engine (Dense & MoE)
// Includes Built-In Vulkan 1.2 Hardware Probe (`./orochi probe`) + Zero-2-Bit Hot-Neuron / Hot-Expert GPU Promotion!
// ZERO CUDA, ZERO PyTorch, ZERO Python, ZERO 2-bit quantization!
#include "../safetensors_jit.hpp"
#include "../gguf_jit.hpp"
#include "embedded_spv.hpp"

#include <vulkan/vulkan.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define ORO_VK_CHECK(call) do { \
    VkResult err__ = (call); \
    if (err__ != VK_SUCCESS) { \
        fprintf(stderr, "[OROCHI-VK ERR] Vulkan %d at %s:%d\n", (int)err__, __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)


namespace orochi {

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize alloc_size = 0;
    void* mapped = nullptr;
    bool is_device_local = false;
};

struct VkPipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
};

} // namespace orochi
