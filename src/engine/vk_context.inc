// vk_context.inc — Vulkan 1.2 device init, VRAM/host-pinned buffers, pipelines, and GPU probe
    bool init_vulkan() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "orochi"; app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        ORO_VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t nd = 0; ORO_VK_CHECK(vkEnumeratePhysicalDevices(instance, &nd, nullptr));
        if (nd == 0) { fprintf(stderr, "[OROCHI ERR] No Vulkan GPU found!\n"); return false; }
        std::vector<VkPhysicalDevice> devs(nd); ORO_VK_CHECK(vkEnumeratePhysicalDevices(instance, &nd, devs.data()));
        phys = devs[0];
        for (auto d : devs) {
            VkPhysicalDeviceProperties pr{}; vkGetPhysicalDeviceProperties(d, &pr);
            if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = d; break; }
        }
        VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(phys, &props);
        gpu_name = props.deviceName;
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
            if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                total_vram_bytes = std::max<uint64_t>(total_vram_bytes, mem_props.memoryHeaps[i].size);
        }
        uint32_t qc = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qp(qc); vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, qp.data());
        for (uint32_t i = 0; i < qc; ++i) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfamily = i; break; }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        dqci.queueFamilyIndex = qfamily; dqci.queueCount = 1; dqci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &dqci;
        ORO_VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfamily, 0, &queue);
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qfamily; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        ORO_VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmd_pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        ORO_VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; ORO_VK_CHECK(vkCreateFence(dev, &fci, nullptr, &sync_fence));
        return true;
    }

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req) {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
        fprintf(stderr, "[OROCHI ERR] No Vulkan mem type for 0x%x\n", req); std::exit(1);
    }

    VkBuf make_buf(VkDeviceSize sz, VkBufferUsageFlags u, VkMemoryPropertyFlags f) {
        VkBuf b{}; b.size = sz;
        b.is_device_local = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ORO_VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = find_mem(req.memoryTypeBits, f);
        ORO_VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        ORO_VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        if (b.is_device_local) vram_used_gib += (double)req.size / 1073741824.0;
        if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ORO_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    // Allocate pinned System RAM (HOST_VISIBLE | HOST_COHERENT, NEVER touching 256MB PCIe BAR DEVICE_LOCAL!)
    VkBuf make_host_pinned_buf(VkDeviceSize sz, VkBufferUsageFlags u) {
        VkBuf b{}; b.size = sz; b.is_device_local = false;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ORO_VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                ((mem_props.memoryTypes[i].propertyFlags & want) == want) &&
                ((mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0)) {
                mt = i; break;
            }
        }
        if (mt == UINT32_MAX) mt = find_mem(req.memoryTypeBits, want);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = mt;
        ORO_VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        ORO_VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        ORO_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    // Allocate CPU-CACHED pinned System RAM (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED)
    // Critical for fast GPU->CPU readbacks (avoids 50 MB/s uncached Write-Combining reads!).
    VkBuf make_host_cached_buf(VkDeviceSize sz, VkBufferUsageFlags u) {
        VkBuf b{}; b.size = sz; b.is_device_local = false;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ORO_VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryPropertyFlags want_cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        VkMemoryPropertyFlags want_fb     = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                ((mem_props.memoryTypes[i].propertyFlags & want_cached) == want_cached) &&
                ((mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0)) {
                mt = i; break;
            }
        }
        if (mt == UINT32_MAX) mt = find_mem(req.memoryTypeBits, want_fb);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = mt;
        ORO_VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        ORO_VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        ORO_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    void free_buf(VkBuf& b) {
        if (b.mapped) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
        if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) {
            if (b.is_device_local) vram_used_gib -= (double)b.size / 1073741824.0;
            vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE;
        }
        b.size = 0;
    }

    void free_pipe(VkPipe& p) {
        if (p.pipe)   { vkDestroyPipeline(dev, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
        if (p.layout) { vkDestroyPipelineLayout(dev, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
        if (p.dpool)  { vkDestroyDescriptorPool(dev, p.dpool, nullptr); p.dpool = VK_NULL_HANDLE; }
        if (p.dsl)    { vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
    }

    void upload_chunked(const VkBuf& dst, const void* src, size_t nbytes) {
        const size_t CHUNK = 64ULL * 1024 * 1024;
        VkBuf stg = make_buf(std::min(nbytes, CHUNK), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        const uint8_t* p = (const uint8_t*)src;
        for (size_t off = 0; off < nbytes; off += CHUNK) {
            size_t cur = std::min(CHUNK, nbytes - off);
            std::memcpy(stg.mapped, p + off, cur);
            ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            VkBufferCopy reg{0, off, cur};
            vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &reg);
            ORO_VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            ORO_VK_CHECK(vkQueueWaitIdle(queue));
        }
        free_buf(stg);
    }

    VkPipe make_pipe_mem(const unsigned char* spv, unsigned int spv_len, const std::vector<VkBuf>& bufs, uint32_t pc_sz) {
        VkPipe p{};
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv_len; smci.pCode = (const uint32_t*)spv;
        VkShaderModule sm; ORO_VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

        std::vector<VkDescriptorSetLayoutBinding> binds(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i)
            binds[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = (uint32_t)binds.size(); dslci.pBindings = binds.data();
        ORO_VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = pc_sz ? 1 : 0; plci.pPushConstantRanges = pc_sz ? &pcr : nullptr;
        ORO_VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &p.layout));

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
        cpci.layout = p.layout;
        ORO_VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));
        vkDestroyShaderModule(dev, sm, nullptr);

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)bufs.size()};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        ORO_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &p.dpool));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = p.dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &p.dsl;
        ORO_VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &p.dset));

        std::vector<VkDescriptorBufferInfo> dbi(bufs.size());
        std::vector<VkWriteDescriptorSet> wr(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            dbi[i] = {bufs[i].buf, 0, bufs[i].size};
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.dset, (uint32_t)i, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, (uint32_t)wr.size(), wr.data(), 0, nullptr);
        return p;
    }

    inline void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void dispatch(const VkPipe& p, const void* pc, uint32_t sz, uint32_t gx) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
        vkCmdDispatch(cmd, gx, 1, 1);
    }

    inline void dispatch2d(const VkPipe& p, const void* pc, uint32_t sz, uint32_t gx, uint32_t gy) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
        vkCmdDispatch(cmd, gx, gy, 1);
    }

    void begin_cmd() {
        ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    }

    void submit_and_wait() {
        ORO_VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
        ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));
        ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
    }

    // Built-in Vulkan 1.2 Hardware Probe (0.2s real VRAM + memory bandwidth benchmark, 0% CUDA!)
    bool probe_gpu(bool verbose) {
        if (!dev && !init_vulkan()) return false;
        const uint64_t bytes = 256ULL * 1024 * 1024;
        const uint32_t count = (uint32_t)(bytes / 16ULL);
        VkBuf b_in   = make_buf(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkBuf b_sink = make_buf(1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkPipe p_bw  = make_pipe_mem(bw_probe_spv, bw_probe_spv_len, {b_in, b_sink}, 4);

        auto run_once = [&](int iters) {
            begin_cmd();
            for (int i = 0; i < iters; ++i) {
                dispatch(p_bw, &count, 4, 2048);
                barrier();
            }
            submit_and_wait();
        };
        run_once(2); // warmup
        auto t0 = std::chrono::steady_clock::now();
        const int ITERS = 12;
        run_once(ITERS);
        double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        measured_bw_gbs = ((double)bytes * ITERS) / (dt * 1e9);

        free_pipe(p_bw);
        free_buf(b_in);
        free_buf(b_sink);
        vram_used_gib = 0.0;

        double vram_gib = (double)total_vram_bytes / 1073741824.0;
        if (verbose) {
            printf("================================================================\n");
            printf("  OROCHI Vulkan 1.2 Hardware Probe (0%% CUDA · 0%% Python)\n");
            printf("================================================================\n");
            printf("  GPU Device        : %s\n", gpu_name.c_str());
            printf("  Dedicated VRAM    : %.2f GiB\n", vram_gib);
            printf("  Real GDDR BW      : %.1f GB/s (measured live)\n", measured_bw_gbs);
            printf("  MoE Precision     : 100%% Full 4-bit S4 (0%% 2-bit)\n");
            printf("  71.9 GB 35B MoE   : %s\n",
                   (vram_gib >= 7.5) ? "READY (Dual-Brain GPU+RAM)" : "Needs >= 8 GB VRAM");
            printf("  55.6 GB 27B Dense : %s\n",
                   (vram_gib >= 15.0) ? "READY (All-GPU)" : "READY (Dual-Brain GPU+RAM)");
            printf("  <=14B Dense (28G) : %s\n",
                   (vram_gib >= 7.5) ? "FITS 100% ON GPU (4-bit S4)" : "Dual-Brain GPU+RAM (4-bit S4)");
            printf("================================================================\n");
        } else {
            printf("[OROCHI PROBE] %s | %.2f GiB VRAM | %.1f GB/s real GDDR BW | Vulkan 1.2 (0%% CUDA)\n",
                   gpu_name.c_str(), vram_gib, measured_bw_gbs);
        }
        fflush(stdout);
        return true;
    }

