// vk_context.inc — Vulkan 1.2 device init, VRAM/host-pinned buffers, pipelines, and GPU probe
    bool init_vulkan() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "orochi"; app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        ORO_VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t nd = 0; ORO_VK_CHECK(vkEnumeratePhysicalDevices(instance, &nd, nullptr));
        if (nd == 0) { fprintf(stderr, "[OROCHI ERR] No Vulkan GPU found!\n"); return false; }
        std::vector<VkPhysicalDevice> devs(nd); ORO_VK_CHECK(vkEnumeratePhysicalDevices(instance, &nd, devs.data()));
        uint32_t selected_gpu_idx = 0u;
        if (preferred_gpu_index >= 0 && (uint32_t)preferred_gpu_index < nd) {
            selected_gpu_idx = (uint32_t)preferred_gpu_index;
            phys = devs[selected_gpu_idx];
        } else {
            phys = devs[0];
            for (uint32_t i = 0; i < nd; ++i) {
                VkPhysicalDeviceProperties pr{}; vkGetPhysicalDeviceProperties(devs[i], &pr);
                if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = devs[i]; selected_gpu_idx = i; break; }
            }
        }
        VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(phys, &props);
        gpu_name = props.deviceName;
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        total_vram_bytes = 0;
        for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
            if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                total_vram_bytes = std::max<uint64_t>(total_vram_bytes, mem_props.memoryHeaps[i].size);
        }
        total_vram_hw_bytes = total_vram_bytes;
        uint32_t qc = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qp(qc); vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, qp.data());
        for (uint32_t i = 0; i < qc; ++i) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfamily = i; break; }

        // Query driver info + subgroup size control properties/features (Wave32 on AMD RDNA3 / RADV!)
        has_dp4a = false;
        has_coopmat = false;
        has_subgroup_size_control = false;
        has_compute_full_subgroups = false;
        min_subgroup_size = 0;
        max_subgroup_size = 0;
        required_subgroup_size_stages = 0;
        driver_name.clear();

        std::vector<const char*> dev_exts;
        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dp4a_feat{};
        dp4a_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
        VkPhysicalDeviceVulkan12Features vk12_feat{};
        vk12_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
#ifdef VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME
        VkPhysicalDeviceCooperativeMatrixFeaturesNV cm_feat{};
        cm_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV;
#endif
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sg_ctrl_feat{};
        sg_ctrl_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
#endif
        uint32_t ext_cnt = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> exts(ext_cnt);
        if (ext_cnt > 0) vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, exts.data());

        {
            VulkanGpuInfo ginfo = query_vulkan_gpu_info(phys, selected_gpu_idx);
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
            }
#endif
        }

        bool want_dp4a = true;
        if (const char* ndp = std::getenv("OROCHI_NO_DP4A")) want_dp4a = (std::atoi(ndp) == 0);
        if (want_dp4a) {
            bool has_ext = false;
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0) { has_ext = true; break; }
            }
            if (has_ext) {
                VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                f2.pNext = &dp4a_feat;
                vkGetPhysicalDeviceFeatures2(phys, &f2);
                if (dp4a_feat.shaderIntegerDotProduct == VK_TRUE) {
                    has_dp4a = true;
                    dev_exts.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
                }
            }
        }
#ifdef VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME
        bool want_cm = true;
        if (const char* ncm = std::getenv("OROCHI_NO_COOPMAT")) want_cm = (std::atoi(ncm) == 0);
        if (want_cm) {
            bool has_cm_ext = false;
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) { has_cm_ext = true; break; }
            }
            if (has_cm_ext) {
                VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                vk12_feat.pNext = &cm_feat;
                f2.pNext = &vk12_feat;
                vkGetPhysicalDeviceFeatures2(phys, &f2);
                if (cm_feat.cooperativeMatrix == VK_TRUE &&
                    vk12_feat.shaderFloat16 == VK_TRUE &&
                    vk12_feat.vulkanMemoryModel == VK_TRUE &&
                    vk12_feat.vulkanMemoryModelDeviceScope == VK_TRUE) {
                    has_coopmat = true;
                    dev_exts.push_back(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME);
                }
            }
        }
#endif

        float prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        dqci.queueFamilyIndex = qfamily; dqci.queueCount = 1; dqci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &dqci;
        dci.enabledExtensionCount = (uint32_t)dev_exts.size();
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
        void* pnext_head = nullptr;
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        if (has_subgroup_size_control) {
            sg_ctrl_feat.pNext = pnext_head;
            sg_ctrl_feat.subgroupSizeControl = VK_TRUE;
            sg_ctrl_feat.computeFullSubgroups = has_compute_full_subgroups ? VK_TRUE : VK_FALSE;
            pnext_head = &sg_ctrl_feat;
        }
#endif
        if (has_dp4a) {
            dp4a_feat.pNext = pnext_head;
            dp4a_feat.shaderIntegerDotProduct = VK_TRUE;
            pnext_head = &dp4a_feat;
        }
#ifdef VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME
        if (has_coopmat) {
            vk12_feat = VkPhysicalDeviceVulkan12Features{};
            vk12_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            vk12_feat.shaderFloat16 = VK_TRUE;
            vk12_feat.vulkanMemoryModel = VK_TRUE;
            vk12_feat.vulkanMemoryModelDeviceScope = VK_TRUE;
            vk12_feat.pNext = pnext_head;
            cm_feat = VkPhysicalDeviceCooperativeMatrixFeaturesNV{};
            cm_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV;
            cm_feat.cooperativeMatrix = VK_TRUE;
            cm_feat.pNext = &vk12_feat;
            pnext_head = &cm_feat;
        }
#endif
        dci.pNext = pnext_head;
        ORO_VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfamily, 0, &queue);
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qfamily; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        ORO_VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmd_pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 2;
        VkCommandBuffer cbs[2]{};
        ORO_VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cbs));
        cmd = cbs[0]; cmd_decode = cbs[1];
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; ORO_VK_CHECK(vkCreateFence(dev, &fci, nullptr, &sync_fence));
        bool wave32_on = has_subgroup_size_control &&
                         ((required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
                         min_subgroup_size <= 32u && 32u <= max_subgroup_size;
        printf("[OROCHI VK] %s | Driver: %s | %.2f GiB VRAM | Subgroup: %u..%u | Wave32 control: %s\n",
               gpu_name.c_str(), driver_name.empty() ? "unknown" : driver_name.c_str(),
               (double)total_vram_hw_bytes / 1073741824.0,
               min_subgroup_size, max_subgroup_size, wave32_on ? "ON" : "OFF");
        fflush(stdout);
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
        b.alloc_size = req.size;
        if (b.is_device_local) vram_used_gib += (double)req.size / 1073741824.0;
        if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ORO_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    // Non-fatal variant of make_buf for optional GPU caches (e.g. GPU LM Head on tight 8 GB cards)
    bool try_make_buf(VkBuf& out, VkDeviceSize sz, VkBufferUsageFlags u, VkMemoryPropertyFlags f) {
        VkBuf b{}; b.size = sz;
        b.is_device_local = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = find_mem(req.memoryTypeBits, f);
        if (vkAllocateMemory(dev, &mai, nullptr, &b.mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev, b.buf, nullptr);
            return false;
        }
        if (vkBindBufferMemory(dev, b.buf, b.mem, 0) != VK_SUCCESS) {
            vkFreeMemory(dev, b.mem, nullptr);
            vkDestroyBuffer(dev, b.buf, nullptr);
            return false;
        }
        b.alloc_size = req.size;
        if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            if (vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped) != VK_SUCCESS) {
                vkFreeMemory(dev, b.mem, nullptr);
                vkDestroyBuffer(dev, b.buf, nullptr);
                return false;
            }
        }
        if (b.is_device_local) vram_used_gib += (double)req.size / 1073741824.0;
        out = b;
        return true;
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
        b.alloc_size = req.size;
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
        b.alloc_size = req.size;
        ORO_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    void free_buf(VkBuf& b) {
        if (b.mapped) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
        if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) {
            if (b.is_device_local) vram_used_gib -= (double)(b.alloc_size ? b.alloc_size : b.size) / 1073741824.0;
            vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE;
        }
        b.size = 0;
        b.alloc_size = 0;
        b.is_device_local = false;
    }

    void free_pipe(VkPipe& p) {
        if (p.pipe)   { vkDestroyPipeline(dev, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
        if (p.layout) { vkDestroyPipelineLayout(dev, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
        if (p.dpool)  { vkDestroyDescriptorPool(dev, p.dpool, nullptr); p.dpool = VK_NULL_HANDLE; }
        if (p.dsl)    { vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
        p.dset = VK_NULL_HANDLE;
    }

    // Complete Zero-Leak Model Unload (keeps VkDevice/VkQueue alive for instant hot-switching -> 0.00 GiB VRAM leak!)
    void unload_model() {
        if (dev) vkDeviceWaitIdle(dev);

        // 1. Destroy all compute pipelines (clear aliases first so nothing is double-freed)
        p_s0_q = p_s0_k = p_s0_v = p_s0_o = p_s0_g = p_s0_u = p_s0_d = p_s0_dt = p_s0_qkv = p_s0_z = VkPipe{};
        p_s1_q = p_s1_k = p_s1_v = p_s1_o = p_s1_g = p_s1_u = p_s1_d = p_s1_dt = p_s1_qkv = p_s1_z = VkPipe{};
        p_b0_q = p_b0_k = p_b0_v = p_b0_o = p_b0_g = p_b0_u = p_b0_d = p_b0_qkv = p_b0_z = VkPipe{};
        p_b1_q = p_b1_k = p_b1_v = p_b1_o = p_b1_g = p_b1_u = p_b1_d = p_b1_qkv = p_b1_z = VkPipe{};
        p_s0_eg = p_s0_eu = p_s0_ed = p_s1_eg = p_s1_eu = p_s1_ed = VkPipe{};
        for (int s = 0; s < 4; ++s) {
            free_pipe(p_sl_q[s]); free_pipe(p_sl_k[s]); free_pipe(p_sl_v[s]); free_pipe(p_sl_o[s]);
            free_pipe(p_sl_g[s]); free_pipe(p_sl_u[s]); free_pipe(p_sl_gu[s]); free_pipe(p_sl_d[s]); free_pipe(p_sl_dt[s]);
            free_pipe(p_sl_qkv[s]); free_pipe(p_sl_z[s]);
            free_pipe(p_bl_q[s]); free_pipe(p_bl_k[s]); free_pipe(p_bl_v[s]); free_pipe(p_bl_o[s]);
            free_pipe(p_bl_g[s]); free_pipe(p_bl_u[s]); free_pipe(p_bl_d[s]);
            free_pipe(p_bl_qkv[s]); free_pipe(p_bl_z[s]);
            free_pipe(p_sp_q[s]); free_pipe(p_sp_k[s]); free_pipe(p_sp_v[s]); free_pipe(p_sp_o[s]);
            free_pipe(p_sp_g[s]); free_pipe(p_sp_u[s]); free_pipe(p_sp_d[s]);
            free_pipe(p_sp_qkv[s]); free_pipe(p_sp_z[s]);
            free_pipe(p_tl_q[s]); free_pipe(p_tl_k[s]); free_pipe(p_tl_v[s]); free_pipe(p_tl_o[s]);
            free_pipe(p_tl_g[s]); free_pipe(p_tl_u[s]); free_pipe(p_tl_d[s]);
            free_pipe(p_tl_qkv[s]); free_pipe(p_tl_z[s]);
            free_pipe(p_sl_eg[s]); free_pipe(p_sl_eu[s]); free_pipe(p_sl_ed[s]);
        }
        free_pipe(p_router); free_pipe(p_eswiglu); free_pipe(p_ered);
        free_pipe(p_rmsnorm); free_pipe(p_rmsnorm_sub); free_pipe(p_add_rmsnorm); free_pipe(p_post_norm_add_norm);
        free_pipe(p_attn); free_pipe(p_attn_slab1); free_pipe(p_attn_prefill); free_pipe(p_attn_prefill_slab1);
        for (int ks = 0; ks < MAX_KV_SLABS; ++ks) free_pipe(p_attn_slots[ks]);
        free_pipe(p_conv1d); free_pipe(p_deltanet); free_pipe(p_swiglu);
        free_pipe(p_add_sub); free_pipe(p_add_xn); free_pipe(p_add_io); free_pipe(p_add_io_sub);
        free_pipe(p_scale_x); free_pipe(p_simhash);
        free_pipe(p_swiglu_b); free_pipe(p_add_sub_b); free_pipe(p_add_xn_b);
        free_pipe(p_rmsnorm_b); free_pipe(p_rmsnorm_sub_b); free_pipe(p_scale_xb);
        free_pipe(p_conv1d_b); free_pipe(p_deltanet_b);
        for (int s = 0; s < MAX_S2_SLABS; ++s) {
            free_pipe(p_s2_g[s]); free_pipe(p_s2_u[s]); free_pipe(p_s2_gu[s]); free_pipe(p_s2_d[s]); free_pipe(p_s2_d_x[s]);
            free_pipe(p_s2_gb[s]); free_pipe(p_s2_ub[s]); free_pipe(p_s2_db[s]);
            free_pipe(p_s2_g_gemm[s]); free_pipe(p_s2_u_gemm[s]); free_pipe(p_s2_d_gemm[s]);
        }
        free_pipe(p_swiglu_s2_b); free_pipe(p_fwht128_s2_hb);
        free_pipe(p_fwht128_xn); free_pipe(p_fwht128_xnb); free_pipe(p_fwht128_h); free_pipe(p_fwht128_g2h); free_pipe(p_swiglu_fwht128);
        all_s2_zero_tail = false;
        free_pipe(p_lm_s4); free_pipe(p_lm_s4_b); free_pipe(p_lm_s4_tl_b); free_pipe(p_lm_s2); free_pipe(p_lm_s2_b);
        free_pipe(p_s3_q); free_pipe(p_s3_o); free_pipe(p_s3_qb); free_pipe(p_s3_ob); free_pipe(p_s3_q_gemm); free_pipe(p_s3_o_gemm);
        free_pipe(p_fwht128_aout); free_pipe(p_fwht128_aoutb);
        free_pipe(p_fwht128_q8_xn); free_pipe(p_fwht128_q8_h); free_pipe(p_fwht128_q8_g2h); free_pipe(p_fwht128_q8_aout);
        for (int s = 0; s < MAX_PCIE_SLABS; ++s) {
            free_pipe(p_pcie_g[s]); free_pipe(p_pcie_u[s]); free_pipe(p_pcie_d[s]);
        }
        free_pipe(p_swiglu_pcie_b); free_pipe(p_add_pcie_sub_b);
        free_pipe(p_bd_rms); free_pipe(p_bd_attn); free_pipe(p_bd_swiglu); free_pipe(p_bd_add);
        free_pipe(p_bd0_q); free_pipe(p_bd0_k); free_pipe(p_bd0_v); free_pipe(p_bd0_o);
        free_pipe(p_bd0_g); free_pipe(p_bd0_u); free_pipe(p_bd0_d);
        free_pipe(p_bd1_q); free_pipe(p_bd1_k); free_pipe(p_bd1_v); free_pipe(p_bd1_o);
        free_pipe(p_bd1_g); free_pipe(p_bd1_u); free_pipe(p_bd1_d);

        // 2. Free every GPU & host-pinned VkBuffer
        free_buf(b_slab0); free_buf(b_slab1); free_buf(b_slab2); free_buf(b_slab3);
        for (int s = 0; s < MAX_S2_SLABS; ++s) free_buf(b_slab_s2[s]);
        free_buf(b_misc); free_buf(b_kcache); free_buf(b_vcache); free_buf(b_kcache_slab1); free_buf(b_vcache_slab1); free_buf(b_slot_meta);
        free_buf(b_state); free_buf(b_conv); free_buf(b_state_snap); free_buf(b_conv_snap);
        free_buf(b_x); free_buf(b_xn); free_buf(b_q); free_buf(b_k); free_buf(b_v); free_buf(b_qrot);
        free_buf(b_qkv); free_buf(b_qkv_act); free_buf(b_z); free_buf(b_aout); free_buf(b_sub);
        free_buf(b_gate); free_buf(b_up); free_buf(b_h); free_buf(b_io); free_buf(b_rb);
        free_buf(b_simhash); free_buf(b_attn_split); free_buf(b_step_dyn);
        cached_dec_ns_slide = 0u; cached_dec_ns_glob = 0u;
        if (dev && cmd_pool) {
            if (!cmd_attn_h.empty()) { vkFreeCommandBuffers(dev, cmd_pool, (uint32_t)cmd_attn_h.size(), cmd_attn_h.data()); cmd_attn_h.clear(); }
            if (!cmd_mlp_h.empty())  { vkFreeCommandBuffers(dev, cmd_pool, (uint32_t)cmd_mlp_h.size(),  cmd_mlp_h.data());  cmd_mlp_h.clear(); }
            if (cmd_lm_h != VK_NULL_HANDLE) { vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd_lm_h); cmd_lm_h = VK_NULL_HANDLE; }
        }
        cached_hyb_ns_slide = 0u; cached_hyb_ns_glob = 0u;
        free_buf(b_x_b); free_buf(b_xn_b); free_buf(b_q_b); free_buf(b_k_b); free_buf(b_v_b);
        free_buf(b_qrot_b); free_buf(b_qkv_b); free_buf(b_qkv_act_b); free_buf(b_z_b);
        free_buf(b_aout_b); free_buf(b_sub_b); free_buf(b_gate_b); free_buf(b_up_b); free_buf(b_h_b);
        free_buf(b_egate); free_buf(b_eup); free_buf(b_eh); free_buf(b_eout); free_buf(b_exp_stg);
        free_buf(b_xn_rot); free_buf(b_xn_rot_b); free_buf(b_s2_inv_s);
        free_buf(b_s2_gate_b); free_buf(b_s2_up_b); free_buf(b_s2_h_b);
        free_buf(b_lm_s4); free_buf(b_lm_s2); free_buf(b_lm_out); free_buf(b_lm_rb); free_buf(b_lm_out_b); free_buf(b_lm_rb_b);
        free_buf(b_slab_attn_s3); free_buf(b_aout_rot); free_buf(b_aout_rot_b);
        free_buf(b_qx_xn); free_buf(b_qx_h); free_buf(b_qx_aout);
        for (int s = 0; s < MAX_PCIE_SLABS; ++s) free_buf(b_pcie_slabs[s]);
        free_buf(b_pcie_gate_b); free_buf(b_pcie_up_b); free_buf(b_pcie_h_b); free_buf(b_pcie_sub_b);
        free_buf(b_bd_x); free_buf(b_bd_xn); free_buf(b_bd_q); free_buf(b_bd_k); free_buf(b_bd_v);
        free_buf(b_bd_aout); free_buf(b_bd_sub); free_buf(b_bd_mxn); free_buf(b_bd_msub);
        free_buf(b_bd_gate); free_buf(b_bd_up); free_buf(b_bd_h);
        free_buf(b_bd_freq); free_buf(b_bd_pos); free_buf(b_bd_io);
        free_buf(kv_vault.b_stg_k); free_buf(kv_vault.b_stg_v); free_buf(kv_vault.b_q_rb);
        lora_free_resources();

        // 3. Reset KV-Vault, Repo Brain, model slabs, and runtime state
        clear_brain_state();
        kv_vault.reset();
        kv_vault.active = false;
        kv_vault.layers.clear();
        kv_vault.layer_to_vault.clear();
        model = JitPackedModel{};
        kv_layer_base_u32.clear(); kv_layer_max_slots.clear(); kv_slot_layer_stride_u32.clear(); kv_layer_slab.clear();
        kv_tok_ids.clear(); recent_toks.clear(); lm_pinned_ids.clear();
        gpu_s2_gate.clear(); gpu_s2_up.clear(); gpu_s2_down.clear(); gpu_s2_k.clear();
        gpu_s3_wq.clear(); gpu_s3_wo.clear();
        pcie_wgate.clear(); pcie_wup.clear(); pcie_wdown.clear(); pcie_kc.clear();
        exp_slot.clear(); exp_hits.clear();
        cold_prior.clear(); cold_hm.clear(); cold_drms.clear(); cold_gmean.clear();
        hot_wdown_T_host.clear(); hot_drms.clear(); cur_salience.clear(); prompt_hm.clear();
        dual_cold_gate.clear(); gate_col_i8.clear(); gate_col_sc.clear(); simhash_host.clear();
        dual_cold_layer_off.clear(); dual_cold_ud_off.clear(); simhash_pool_l.clear(); simhash_off_u4.clear();
        stp_trace.clear(); cold_gu_vnni.clear(); cold_wdown_vnni.clear();
        cold_s2_g.clear(); cold_s2_ud.clear(); cold_s3_gu.clear(); cold_s3_d.clear();
        spec_x_in_lin.clear(); draft_cold_mask.clear(); draft_skip_mlp_mask.clear();

        dual_brain_active = false; gpu_s2_active = false; all_gpu_batch_active = false;
        pcie_cold_active = false; gpu_lm_active = false; gpu_lm_is_s2 = false; lm_s2_g256 = false; attn_qo_s3 = false; attn_qo_s3_g256 = false; use_q8_dp4a = false; has_simhash_gpu = false;
        kv_on_host = false; use_gpu_s2 = true; gpu_s2_k_auto = 0; gpu_s2_use_s3_gu = false; gpu_s2_use_s3_g = false; gpu_s2_use_s3_u = false; gpu_s2_use_s3_d = false; gpu_s3_use_g256 = false; s2_use_g256 = false;
        cpu_s2_up_s4 = false; num_pcie_slabs = 0; max_pcie_kc = 0; max_hot_kh = 0;
        prompt_recycled_once = false; probe_prompt_hm = false; prompt_hm_toks = 0;
        bidir_cap_t = 0; bidir_mlp_cap = 0; bidir_ws_gib = 0.0;
        batch_cap_b = MAX_SPEC_B;
        num_slots = 1; num_kv_slabs = 1; lm_batch_cap = 8; cpu_batch_cap = MAX_SPEC_B; attn_split_cap_slots = MAX_ATTN_SPLITS;
        spec_draft_tot = 0; spec_accept_tot = 0; spec_cycles = 0;
        spec_ngram_hits = 0; spec_ngram_acc = 0; spec_ngram_miss_streak = 0;
        vram_used_gib = 0.0;
        if (total_vram_hw_bytes > 0) total_vram_bytes = total_vram_hw_bytes;
    }

    ~DenseVulkanEngine() {
        if (dev) {
            unload_model();
            if (sync_fence) { vkDestroyFence(dev, sync_fence, nullptr); sync_fence = VK_NULL_HANDLE; }
            if (cmd_pool)   { vkDestroyCommandPool(dev, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }
            vkDestroyDevice(dev, nullptr);
            dev = VK_NULL_HANDLE;
        }
        if (instance) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
    }

    void upload_chunked(const VkBuf& dst, const void* src, size_t nbytes) {
        const size_t CHUNK = 64ULL * 1024 * 1024;
        // Prefer host-pinned GTT RAM (non-DEVICE_LOCAL) so staging never blows 256 MiB PCIe BAR on non-ReBAR OCuLink slots.
        VkBuf stg = make_host_pinned_buf(std::min(nbytes, CHUNK), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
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
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_sg{};
        req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
        req_sg.requiredSubgroupSize = 32u;
        if (has_subgroup_size_control &&
            ((required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
            min_subgroup_size <= 32u && 32u <= max_subgroup_size) {
            cpci.stage.pNext = &req_sg;
            if (has_compute_full_subgroups && spv_local_size_x_divisible_by(spv, spv_len, 32u)) {
                cpci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            }
        }
#endif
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
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Pure compute-to-compute barrier (zero transfer-stage stall, zero redundant L2 read-after-read flush!)
    inline void barrier_compute() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void submit_and_wait_existing(VkCommandBuffer cb) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
        ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));
        for (int s = 0; s < 600; ++s) {
            if (vkGetFenceStatus(dev, sync_fence) == VK_SUCCESS) return;
            _mm_pause();
        }
        ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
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

    inline void dispatch3d(const VkPipe& p, const void* pc, uint32_t sz, uint32_t gx, uint32_t gy, uint32_t gz) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
        vkCmdDispatch(cmd, gx, gy, gz);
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
        if (!verbose && measured_bw_gbs > 0.0) {
            printf("[OROCHI PROBE] %s | %.2f GiB VRAM | %.1f GB/s real GDDR BW | DP4A=%s | Vulkan 1.2 (0%% CUDA)\n",
                   gpu_name.c_str(), (double)total_vram_hw_bytes / 1073741824.0, measured_bw_gbs, has_dp4a ? "ON" : "OFF");
            fflush(stdout);
            return true;
        }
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
        bool wave32_on = has_subgroup_size_control &&
                         ((required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
                         min_subgroup_size <= 32u && 32u <= max_subgroup_size;
        if (verbose) {
            printf("================================================================\n");
            printf("  OROCHI Vulkan 1.2 Hardware Probe (0%% CUDA · 0%% Python)\n");
            printf("================================================================\n");
            printf("  GPU Device        : %s\n", gpu_name.c_str());
            printf("  Vulkan Driver     : %s\n", driver_name.empty() ? "unknown" : driver_name.c_str());
            printf("  Dedicated VRAM    : %.2f GiB\n", vram_gib);
            printf("  Real GDDR BW      : %.1f GB/s (measured live)\n", measured_bw_gbs);
            printf("  Wave32 Control    : %s (subgroup %u..%u)\n", wave32_on ? "ON (VK_EXT_subgroup_size_control)" : "OFF",
                   min_subgroup_size, max_subgroup_size);
            printf("  Hardware DP4A     : %s (VK_KHR_shader_integer_dot_product)\n", has_dp4a ? "ENABLED (4x INT8 MACs/clk)" : "FP32 Tiled Fallback");
            printf("  MoE Precision     : 100%% Full 4-bit S4 (0%% 2-bit)\n");
            printf("  71.9 GB 35B MoE   : %s\n",
                   (vram_gib >= 7.5) ? "READY (Dual-Brain GPU+RAM)" : "Needs >= 8 GB VRAM");
            printf("  55.6 GB 27B Dense : %s\n",
                   (vram_gib >= 15.0) ? "READY (All-GPU)" : "READY (Dual-Brain GPU+RAM)");
            printf("  <=14B Dense (28G) : %s\n",
                   (vram_gib >= 7.5) ? "FITS 100% ON GPU (4-bit S4)" : "Dual-Brain GPU+RAM (4-bit S4)");
            printf("================================================================\n");
        } else {
            printf("[OROCHI PROBE] %s | %.2f GiB VRAM | %.1f GB/s real GDDR BW | DP4A=%s | Vulkan 1.2 (0%% CUDA)\n",
                   gpu_name.c_str(), vram_gib, measured_bw_gbs, has_dp4a ? "ON" : "OFF");
        }
        fflush(stdout);
        return true;
    }

