UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)

CXX := clang++
BUILD := build
OBJ := $(BUILD)/obj_metal
METAL_CXXFLAGS := -O3 -std=c++17 -fno-rtti -DOROCHI_METAL -Isrc -pthread -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-function
METAL_OBJCXXFLAGS := $(METAL_CXXFLAGS) -ObjC++ -fobjc-arc
METAL_LDFLAGS := -framework Metal -framework Foundation -lpthread
METAL_HDRS := $(wildcard src/metal/*.hpp) $(wildcard src/metal/shaders/*.hpp) $(wildcard src/server/*.hpp) src/engine/slot_kv_pool.hpp src/engine/batch_scheduler.hpp src/cli_dispatch.hpp src/bpe_tokenizer.hpp src/model_config.hpp src/gguf_jit.hpp src/safetensors_jit.hpp
CPU_HDRS := src/engine/cpu_arch_profile.hpp src/engine/cpu_hardware_probe.hpp src/engine/cpu_model_bridge.hpp src/engine/cpu_qwen4_layers.hpp src/engine/cpu_moe_kernels.hpp src/engine/cpu_kv_kernels.hpp src/engine/cpu_runtime_config.hpp src/engine/cpu_trunk_tap.hpp src/engine/cpu_memory_preflight.hpp src/engine/cpu_auto_tuner.hpp src/engine/cpu_numa_weights.hpp src/engine/cpu_chat_template.hpp src/engine/cpu_spec_slot_state.hpp src/engine/cpu_spec_drafter.hpp src/engine/cpu_spec_head_drafter.hpp src/engine/cpu_dflash_drafter.hpp src/engine/cpu_ngram_drafter.hpp src/engine/cpu_external_drafter.hpp src/engine/cpu_spec_drafter_factory.hpp src/engine/cpu_moe_engine.hpp src/engine/cpu_moe_speculative.hpp src/engine/cpu_weight_packer.hpp src/engine/cpu_vocab_shortlist.hpp src/engine/cpu_kv_tier.hpp src/engine/cpu_session_actor.hpp src/engine/cpu_slot_pool.hpp src/engine/cpu_pool.hpp src/engine/iq_quant.hpp src/engine/iq_tables.hpp src/engine/os_io_compat.hpp src/server/compiler_sandbox.hpp src/server/patch_loop.hpp src/server/cpu_code_verifier.hpp src/server/cpu_moe_server.hpp src/server/orochi_cpu_ui.hpp src/server/http_common.hpp

all: $(BUILD)/orochi

$(BUILD) $(OBJ):
	mkdir -p $@

$(OBJ)/main.o: src/main.cpp src/cli_dispatch.hpp | $(OBJ)
	$(CXX) $(METAL_CXXFLAGS) -c $< -o $@

$(OBJ)/run_metal.o: src/run_metal.mm $(METAL_HDRS) | $(OBJ)
	$(CXX) $(METAL_OBJCXXFLAGS) -c $< -o $@

$(OBJ)/run_cpu_moe.o: src/run_cpu_moe.cpp $(CPU_HDRS) src/cli_dispatch.hpp | $(OBJ)
	$(CXX) $(METAL_CXXFLAGS) -c $< -o $@

$(BUILD)/orochi: $(OBJ)/main.o $(OBJ)/run_metal.o $(OBJ)/run_cpu_moe.o | $(BUILD)
	$(CXX) $(OBJ)/main.o $(OBJ)/run_metal.o $(OBJ)/run_cpu_moe.o -o $@ $(METAL_LDFLAGS)

# Zero-Vulkan / Zero-Metal Pure-CPU Sparse-MoE binary (compiles in ~2s with clang++!)
CPU_TEST_NAMES := test_cpu_auto_tuner test_cpu_model_bridge test_cpu_numa_weights test_cpu_vocab_shortlist test_cpu_kv_tier test_cpu_speculative test_cpu_weight_packer test_cpu_session_actor test_cpu_spec_drafter test_cpu_code_verifier test_cpu_moe_kernels test_cpu_slots test_cpu_moe test_cpu_glm4moe test_cpu_qwen4_universal
CPU_TEST_CXXFLAGS := -O2 -std=c++17 -fno-rtti -Isrc -pthread -Wall -Wextra -Werror -Wno-unused-function
CPU_ASAN_CXXFLAGS := -O1 -g -fno-omit-frame-pointer -std=c++17 -fno-rtti -Isrc -pthread -Wall -Wextra -Werror -Wno-unused-function -fsanitize=address,undefined

$(BUILD)/orochi-cpu: src/run_cpu_moe.cpp $(CPU_HDRS) src/cli_dispatch.hpp | $(BUILD)
	$(CXX) -O3 -std=c++17 -fno-rtti -DOROCHI_CPU_STANDALONE -Isrc -pthread -Wall -Wextra -Werror -Wno-unused-function src/run_cpu_moe.cpp -o $@ -lpthread

orochi-cpu: $(BUILD)/orochi-cpu

check-arch:
	@echo "=== [check-arch] Verifying OROCHI-CPU ARCHITECTURE.md rules ==="
	@! grep -rn "std::getenv\|setenv(" src/engine/cpu_*.hpp src/server/cpu_moe_server.hpp src/server/cpu_code_verifier.hpp src/run_cpu_moe.cpp | grep -v "src/engine/cpu_runtime_config.hpp" | grep -v "^\([^:]*:[0-9]*:\s*//\)" || (echo "[ARCH FAIL] Forbidden getenv/setenv outside cpu_runtime_config.hpp!" && exit 1)
	@! grep -rn "CpuArchKind::" src/engine/cpu_slot_pool.hpp src/engine/cpu_session_actor.hpp src/engine/cpu_moe_speculative.hpp src/engine/cpu_spec_head_drafter.hpp src/engine/cpu_external_drafter.hpp src/engine/cpu_ngram_drafter.hpp src/engine/cpu_spec_drafter_factory.hpp src/server/cpu_moe_server.hpp src/server/cpu_code_verifier.hpp src/run_cpu_moe.cpp || (echo "[ARCH FAIL] Forbidden CpuArchKind:: branch outside loader!" && exit 1)
	@! grep -rn "is_mtp_loaded\|is_draft_loaded\|is_mtp_artifact_path" src/engine/cpu_*.hpp src/server/cpu_moe_server.hpp src/server/cpu_code_verifier.hpp src/run_cpu_moe.cpp || (echo "[ARCH FAIL] Forbidden legacy concrete drafter check found!" && exit 1)
	@! grep -inE "mtp|eagle|forward_self_draft" src/engine/cpu_moe_engine.hpp || (echo "[ARCH FAIL] Forbidden speculative reference inside trunk cpu_moe_engine.hpp!" && exit 1)
	@python3 -c 'import glob, os, re, sys; lv = {}; cur = None; exec("for l in open(\"ARCHITECTURE.md\"):\n m = re.match(r\"^Level\\s+(\\d+)\\b\", l)\n if m: cur = int(m.group(1)); continue\n m2 = re.match(r\"^\\s+(src/\\S+)\", l)\n if cur is not None and m2: lv[m2.group(1)] = cur\n"); errs = [f"Unlisted in ARCHITECTURE.md DAG: {p}" for p in sorted(glob.glob("src/engine/cpu_*.hpp")) if p not in lv]; [errs.append(f"DAG violation: {f} (L{lv[f]}) includes {res} (L{lv[res]})") for f in lv if os.path.exists(f) for inc in re.findall(r"^\s*#include\s+\"([^\"]+)\"", open(f).read(), re.M) for res in ([os.path.normpath(os.path.join(os.path.dirname(f), inc))] if os.path.exists(os.path.normpath(os.path.join(os.path.dirname(f), inc))) else [os.path.normpath(os.path.join("src", inc))]) if res in lv and lv[f] <= lv[res]]; (print("\n".join("[ARCH FAIL] " + e for e in errs)) or sys.exit(1)) if errs else print(f"[check-arch] DAG OK ({len(lv)} nodes verified, 0 violations)")'
	@echo "[check-arch] PASS: All architectural invariants verified!"

test-cpu: | $(BUILD)
	@for t in $(CPU_TEST_NAMES); do \
		echo "=== [test-cpu] $$t ==="; \
		$(CXX) $(CPU_TEST_CXXFLAGS) tests/$$t.cpp -o $(BUILD)/$$t -lpthread || exit 1; \
		$(BUILD)/$$t || exit 1; \
	done

test-cpu-asan: | $(BUILD)
	@for t in $(CPU_TEST_NAMES); do \
		echo "=== [test-cpu-asan] $$t ==="; \
		$(CXX) $(CPU_ASAN_CXXFLAGS) tests/$$t.cpp -o $(BUILD)/$${t}_asan -lpthread || exit 1; \
		$(BUILD)/$${t}_asan || exit 1; \
	done

clean:
	rm -rf $(BUILD)

.PHONY: all orochi-cpu check-arch test-cpu test-cpu-asan clean

else

CXX ?= g++
CXXFLAGS ?= -O2 -ftree-vectorize -fno-rtti -std=c++17 -march=native -ffunction-sections -fdata-sections -pthread -Wall -Wextra -Wno-missing-field-initializers
LDFLAGS ?= -Wl,--gc-sections -lvulkan -lpthread -lm

BUILD := build
OBJ   := $(BUILD)/obj
SPVS  := $(BUILD)/gemv_s4_off.spv $(BUILD)/gemv_s4_swiglu.spv $(BUILD)/gemv_s2_off.spv $(BUILD)/gemv_s2_dp4a.spv $(BUILD)/gemv_s2_q8_dp4a.spv $(BUILD)/gemv_s2_swiglu.spv $(BUILD)/gemv_s2_swiglu_dp4a.spv $(BUILD)/gemv_s2_swiglu_q8_dp4a.spv $(BUILD)/gemm_s2_batch.spv $(BUILD)/gemm_s3_batch.spv $(BUILD)/gemv_s3_off.spv $(BUILD)/gemv_s3_dp4a.spv $(BUILD)/gemv_s3_q8_dp4a.spv $(BUILD)/gemv_s3_swiglu_q8_dp4a.spv $(BUILD)/fwht128_vec.spv $(BUILD)/fwht128_q8.spv $(BUILD)/swiglu_fwht128.spv $(BUILD)/gemm_s4_batch.spv $(BUILD)/gemm_s4_spec8.spv $(BUILD)/gemm_s4_tiled.spv $(BUILD)/gemm_s4_dp4a.spv $(BUILD)/gemv_s4_trans_off.spv \
         $(BUILD)/bw_probe.spv $(BUILD)/router_fp32.spv \
         $(BUILD)/rmsnorm.spv $(BUILD)/add_rmsnorm.spv $(BUILD)/post_norm_add_norm.spv $(BUILD)/attn_gqa_step.spv $(BUILD)/attn_gqa_prefill.spv $(BUILD)/attn_gqa_batch_slots.spv $(BUILD)/attn_bidir.spv $(BUILD)/vec_ops.spv \
         $(BUILD)/deltanet_off.spv $(BUILD)/deltanet_batch.spv $(BUILD)/conv1d_batch.spv $(BUILD)/conv1d_silu.spv $(BUILD)/simhash_1b_gate.spv \
         $(BUILD)/iq_gemv_q5k.spv $(BUILD)/iq_gemv_dense.spv $(BUILD)/iq_gemv_q1_0.spv $(BUILD)/iq_gemv_iq1_s.spv $(BUILD)/iq_elem.spv $(BUILD)/iq_mla_attn.spv $(BUILD)/iq_gemv_q4.spv $(BUILD)/iq_gemv_iq_ext.spv $(BUILD)/iq_mhc.spv $(BUILD)/iq_gemm_q4.spv $(BUILD)/iq_gemm_dense.spv $(BUILD)/iq_gemm_iq.spv $(BUILD)/iq_qwen35_ops.spv \
         $(BUILD)/iq_gemv_q2k.spv $(BUILD)/iq_gemv_q3k.spv $(BUILD)/iq_gemm_q2k.spv $(BUILD)/iq_gemm_q3k.spv \
         $(BUILD)/mgpu_gemv_k23.spv $(BUILD)/mgpu_gemv_k24_dp4a.spv $(BUILD)/mgpu_gemm_k23.spv $(BUILD)/mgpu_ops.spv $(BUILD)/mgpu_attn_gqa.spv \
         $(BUILD)/ouro_ops.spv $(BUILD)/iq_ling3_ops.spv $(BUILD)/iq_glm5_ops.spv $(BUILD)/iq_glm53_ops.spv $(BUILD)/iq_muse816_ops.spv $(BUILD)/iq_kimi1t_ops.spv $(BUILD)/train_matmul.spv $(BUILD)/train_adamw.spv $(BUILD)/train_s4_bwd.spv $(BUILD)/train_ops_bwd.spv $(BUILD)/train_lora_gemv.spv $(BUILD)/train_adamw_off.spv $(BUILD)/train_lora_proj.spv $(BUILD)/train_attn_bwd.spv $(BUILD)/gemm_s4_coopmat.spv $(BUILD)/gemm_s3_coopmat.spv \
         $(BUILD)/gemv_s3_q8_dp4a_fast.spv $(BUILD)/gemv_s3_swiglu_q8_dp4a_fast.spv $(BUILD)/fwht128_q8_fast.spv $(BUILD)/post_norm_add_norm_q8.spv $(BUILD)/add_rmsnorm_q8.spv $(BUILD)/attn_gqa_step_q8.spv \
         $(BUILD)/qwen4_gemv_bf16.spv $(BUILD)/qwen4_gemv_s4.spv $(BUILD)/qwen4_gemm_s4.spv $(BUILD)/qwen4_ops.spv $(BUILD)/qwen4_qsa_splitk.spv $(BUILD)/qwen4_qsa_s4_splitk.spv

SRCS := src/main.cpp src/server/tiered_http.cpp src/run_dsv41.cpp src/run_glm5.cpp src/run_glm53.cpp src/run_muse816.cpp src/run_kimi1t.cpp src/run_qwen35.cpp src/run_qwen4_exp.cpp src/run_dense.cpp src/run_drift.cpp src/run_ouro_ling.cpp src/run_mgpu.cpp src/run_cpu_moe.cpp
OBJS := $(patsubst src/%.cpp,$(OBJ)/%.o,$(SRCS)) $(OBJ)/embedded_spv.o
DEPS := $(patsubst src/%.cpp,$(OBJ)/%.d,$(SRCS))

all: $(BUILD)/orochi

$(BUILD) $(OBJ) $(OBJ)/server:
	mkdir -p $@

$(BUILD)/gemm_s4_coopmat.spv: shaders/gemm_s4_coopmat.comp $(BUILD)/gemm_s4_tiled.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks GL_NV_cooperative_matrix — using FP32 tiled fallback" && cp $(BUILD)/gemm_s4_tiled.spv $@)

$(BUILD)/gemm_s3_coopmat.spv: shaders/gemm_s3_coopmat.comp $(BUILD)/gemm_s3_batch.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks GL_NV_cooperative_matrix — using FP32 S3 batch fallback" && cp $(BUILD)/gemm_s3_batch.spv $@)

$(BUILD)/gemm_s4_dp4a.spv: shaders/gemm_s4_dp4a.comp $(BUILD)/gemm_s4_tiled.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks GL_EXT_integer_dot_product — using FP32 tiled fallback" && cp $(BUILD)/gemm_s4_tiled.spv $@)

$(BUILD)/gemm_s4_spec8.spv: shaders/gemm_s4_spec8.comp $(BUILD)/gemm_s4_batch.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks GL_EXT_integer_dot_product — using FP32 batch fallback" && cp $(BUILD)/gemm_s4_batch.spv $@)

$(BUILD)/gemv_s2_dp4a.spv: shaders/gemv_s2_dp4a.comp $(BUILD)/gemv_s2_off.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — using FP32 S2 fallback" && cp $(BUILD)/gemv_s2_off.spv $@)

$(BUILD)/gemv_s2_swiglu_dp4a.spv: shaders/gemv_s2_swiglu_dp4a.comp $(BUILD)/gemv_s2_swiglu.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — using FP32 S2 SwiGLU fallback" && cp $(BUILD)/gemv_s2_swiglu.spv $@)

$(BUILD)/gemv_s3_dp4a.spv: shaders/gemv_s3_dp4a.comp $(BUILD)/gemv_s3_off.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — using FP32 S3 fallback" && cp $(BUILD)/gemv_s3_off.spv $@)

$(BUILD)/gemv_s2_q8_dp4a.spv: shaders/gemv_s2_q8_dp4a.comp $(BUILD)/gemv_s2_off.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — using FP32 S2 Q8 fallback" && cp $(BUILD)/gemv_s2_off.spv $@)

$(BUILD)/gemv_s2_swiglu_q8_dp4a.spv: shaders/gemv_s2_swiglu_q8_dp4a.comp $(BUILD)/gemv_s2_swiglu.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — using FP32 S2 SwiGLU Q8 fallback" && cp $(BUILD)/gemv_s2_swiglu.spv $@)

$(BUILD)/gemv_s3_q8_dp4a.spv: shaders/gemv_s3_q8_dp4a.comp $(BUILD)/gemv_s3_off.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — using FP32 S3 Q8 fallback" && cp $(BUILD)/gemv_s3_off.spv $@)

$(BUILD)/gemv_s3_swiglu_q8_dp4a.spv: shaders/gemv_s3_swiglu_q8_dp4a.comp $(BUILD)/gemv_s3_off.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — using FP32 S3 SwiGLU fallback" && cp $(BUILD)/gemv_s3_off.spv $@)

$(BUILD)/gemv_s3_q8_dp4a_fast.spv: shaders/gemv_s3_q8_dp4a_fast.comp $(BUILD)/gemv_s3_off.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — using FP32 S3 Q8 fallback" && cp $(BUILD)/gemv_s3_off.spv $@)

$(BUILD)/gemv_s3_swiglu_q8_dp4a_fast.spv: shaders/gemv_s3_swiglu_q8_dp4a_fast.comp $(BUILD)/gemv_s3_off.spv | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — using FP32 S3 SwiGLU fallback" && cp $(BUILD)/gemv_s3_off.spv $@)

$(BUILD)/mgpu_gemv_k24_dp4a.spv: shaders/mgpu_gemv_k24_dp4a.comp | $(BUILD)
	@glslangValidator -V --target-env vulkan1.2 $< -o $@ 2>/dev/null || (echo "[OROCHI BUILD] glslangValidator lacks DP4A — disabling MGPU K24 DP4A (FP32 fallback)" && printf '\0\0\0\0' > $@)

$(BUILD)/%.spv: shaders/%.comp | $(BUILD)
	glslangValidator -V --target-env vulkan1.2 $< -o $@
	@command -v spirv-opt >/dev/null 2>&1 && spirv-opt -Os $@ -o $@ || true

# Emit tiny extern-decl header (build/embedded_spv.hpp) + single-copy definitions (build/embedded_spv.cpp).
# Only touch embedded_spv.hpp when its declarations actually change so shader-only edits skip engine rebuilds.
$(BUILD)/embedded_spv.cpp: $(SPVS) | $(BUILD)
	@if command -v spirv-opt >/dev/null 2>&1; then for f in $(SPVS); do spirv-opt -Os "$$f" -o "$$f" 2>/dev/null || true; done; fi
	@python3 -c 'import hashlib, os, sys; exec("hpp_p, cpp_p = sys.argv[1], sys.argv[2]\nhpp=[\"#pragma once\"]\ncpp=[\"#include \\\"embedded_spv.hpp\\\"\"]\nseen={}\nfor f in sys.argv[3:]:\n name=os.path.basename(f)[:-4]+\"_spv\"\n d=open(f,\"rb\").read()\n h=hashlib.sha256(d).hexdigest()\n if h in seen:\n  hpp.append(f\"#define {name} {seen[h]}\")\n  hpp.append(f\"extern const unsigned int {name}_len;\")\n  cpp.append(f\"extern const unsigned int {name}_len = {len(d)};\")\n else:\n  seen[h]=name\n  hpp.append(f\"extern const unsigned char {name}[];\")\n  hpp.append(f\"extern const unsigned int {name}_len;\")\n  cpp.append(f\"extern const unsigned char {name}[] = {{{chr(44).join(map(str,d))}}};\")\n  cpp.append(f\"extern const unsigned int {name}_len = {len(d)};\")\nh_txt=\"\\n\".join(hpp)+\"\\n\"\nc_txt=\"\\n\".join(cpp)+\"\\n\"\nif not os.path.exists(hpp_p) or open(hpp_p).read() != h_txt:\n open(hpp_p+\".tmp\",\"w\").write(h_txt); os.replace(hpp_p+\".tmp\", hpp_p)\nopen(cpp_p+\".tmp\",\"w\").write(c_txt); os.replace(cpp_p+\".tmp\", cpp_p)")' $(BUILD)/embedded_spv.hpp $@ $(SPVS)

$(BUILD)/embedded_spv.hpp: $(BUILD)/embedded_spv.cpp
	@test -f $@

$(OBJ)/main.o: src/main.cpp | $(OBJ)
	$(CXX) $(CXXFLAGS) -Os -MMD -MP -MF $(@:.o=.d) -I$(BUILD) -Isrc -c $< -o $@

$(OBJ)/server/tiered_http.o: src/server/tiered_http.cpp | $(OBJ)/server
	$(CXX) $(CXXFLAGS) -Os -MMD -MP -MF $(@:.o=.d) -I$(BUILD) -Isrc -c $< -o $@

$(OBJ)/%.o: src/%.cpp | $(OBJ) $(OBJ)/server
	$(CXX) $(CXXFLAGS) -MMD -MP -MF $(@:.o=.d) -I$(BUILD) -Isrc -c $< -o $@

$(OBJ)/run_dsv41.o $(OBJ)/run_glm5.o $(OBJ)/run_glm53.o $(OBJ)/run_muse816.o $(OBJ)/run_kimi1t.o $(OBJ)/run_qwen35.o $(OBJ)/run_qwen4_exp.o $(OBJ)/run_dense.o $(OBJ)/run_drift.o $(OBJ)/run_ouro_ling.o $(OBJ)/run_mgpu.o: $(BUILD)/embedded_spv.hpp

$(OBJ)/embedded_spv.o: $(BUILD)/embedded_spv.cpp $(BUILD)/embedded_spv.hpp | $(OBJ)
	$(CXX) $(CXXFLAGS) -I$(BUILD) -c $< -o $@

$(BUILD)/orochi: $(OBJS)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)
	strip --strip-all -R .comment -R .note.gnu.build-id -R .note.ABI-tag $@

-include $(DEPS)

MINGW_CXX ?= x86_64-w64-mingw32-g++-posix
MINGW_DLLTOOL ?= x86_64-w64-mingw32-dlltool
MINGW_STRIP ?= x86_64-w64-mingw32-strip
WIN_CXXFLAGS ?= -O3 -fno-rtti -std=c++17 -march=x86-64-v3 -mavx2 -mfma -mf16c -ffunction-sections -fdata-sections -pthread -Wall -Wextra -Wno-missing-field-initializers
WIN_LDFLAGS ?= -Wl,--gc-sections -static -static-libgcc -static-libstdc++ -L$(BUILD) -lvulkan-1 -lws2_32 -lpsapi -lpthread
WIN_OBJ := $(BUILD)/obj_win
WIN_OBJS := $(patsubst src/%.cpp,$(WIN_OBJ)/%.o,$(SRCS)) $(WIN_OBJ)/embedded_spv.o

$(WIN_OBJ) $(WIN_OBJ)/server:
	mkdir -p $@

$(BUILD)/libvulkan-1.a: src/vulkan-1.def | $(BUILD)
	$(MINGW_DLLTOOL) -d $< -l $@

$(BUILD)/vk_inc/.stamp: | $(BUILD)
	mkdir -p $(BUILD)/vk_inc && cp -r /usr/include/vulkan $(BUILD)/vk_inc/ && ([ -d /usr/include/vk_video ] && cp -r /usr/include/vk_video $(BUILD)/vk_inc/ || true) && touch $@

$(WIN_OBJ)/%.o: src/%.cpp $(BUILD)/embedded_spv.hpp $(BUILD)/vk_inc/.stamp | $(WIN_OBJ) $(WIN_OBJ)/server
	$(MINGW_CXX) $(WIN_CXXFLAGS) -I$(BUILD) -I$(BUILD)/vk_inc -Isrc -c $< -o $@

$(WIN_OBJ)/embedded_spv.o: $(BUILD)/embedded_spv.cpp $(BUILD)/embedded_spv.hpp | $(WIN_OBJ)
	$(MINGW_CXX) $(WIN_CXXFLAGS) -I$(BUILD) -c $< -o $@

$(BUILD)/orochi.exe: $(WIN_OBJS) $(BUILD)/libvulkan-1.a
	$(MINGW_CXX) $(WIN_OBJS) -o $@ $(WIN_LDFLAGS)
	$(MINGW_STRIP) --strip-unneeded $@

windows: $(BUILD)/orochi.exe

# Zero-Vulkan Pure-CPU Sparse-MoE binary (compiles in ~3s with NO Vulkan SDK installed!)
CPU_CXXFLAGS ?= -O3 -std=c++17 -fno-rtti -mavx2 -mfma -mf16c -DOROCHI_CPU_STANDALONE -ffunction-sections -fdata-sections -pthread -Wall -Wextra -Werror -Wno-unused-function
CPU_HDRS := src/engine/cpu_arch_profile.hpp src/engine/cpu_hardware_probe.hpp src/engine/cpu_model_bridge.hpp src/engine/cpu_qwen4_layers.hpp src/engine/cpu_moe_kernels.hpp src/engine/cpu_kv_kernels.hpp src/engine/cpu_runtime_config.hpp src/engine/cpu_trunk_tap.hpp src/engine/cpu_memory_preflight.hpp src/engine/cpu_auto_tuner.hpp src/engine/cpu_numa_weights.hpp src/engine/cpu_chat_template.hpp src/engine/cpu_spec_slot_state.hpp src/engine/cpu_spec_drafter.hpp src/engine/cpu_spec_head_drafter.hpp src/engine/cpu_dflash_drafter.hpp src/engine/cpu_ngram_drafter.hpp src/engine/cpu_external_drafter.hpp src/engine/cpu_spec_drafter_factory.hpp src/engine/cpu_moe_engine.hpp src/engine/cpu_moe_speculative.hpp src/engine/cpu_weight_packer.hpp src/engine/cpu_vocab_shortlist.hpp src/engine/cpu_kv_tier.hpp src/engine/cpu_session_actor.hpp src/engine/cpu_slot_pool.hpp src/engine/cpu_pool.hpp src/engine/iq_quant.hpp src/engine/iq_tables.hpp src/engine/os_io_compat.hpp src/server/compiler_sandbox.hpp src/server/patch_loop.hpp src/server/cpu_code_verifier.hpp src/server/cpu_moe_server.hpp src/server/orochi_cpu_ui.hpp src/server/http_common.hpp
CPU_TEST_NAMES := test_cpu_auto_tuner test_cpu_model_bridge test_cpu_numa_weights test_cpu_vocab_shortlist test_cpu_kv_tier test_cpu_speculative test_cpu_weight_packer test_cpu_session_actor test_cpu_spec_drafter test_cpu_code_verifier test_cpu_moe_kernels test_cpu_slots test_cpu_moe test_cpu_glm4moe test_cpu_qwen4_universal
CPU_TEST_CXXFLAGS ?= -O2 -std=c++17 -fno-rtti -mavx2 -mfma -mf16c -Isrc -pthread -Wall -Wextra -Werror -Wno-unused-function
CPU_ASAN_CXXFLAGS ?= -O1 -g -fno-omit-frame-pointer -std=c++17 -fno-rtti -mavx2 -mfma -mf16c -Isrc -pthread -Wall -Wextra -Werror -Wno-unused-function -fsanitize=address,undefined

$(BUILD)/orochi-cpu: src/run_cpu_moe.cpp $(CPU_HDRS) src/cli_dispatch.hpp | $(BUILD)
	$(CXX) $(CPU_CXXFLAGS) -Isrc src/run_cpu_moe.cpp -o $@ -Wl,--gc-sections -lpthread -lm

orochi-cpu: $(BUILD)/orochi-cpu

check-arch:
	@echo "=== [check-arch] Verifying OROCHI-CPU ARCHITECTURE.md rules ==="
	@! grep -rn "std::getenv\|setenv(" src/engine/cpu_*.hpp src/server/cpu_moe_server.hpp src/server/cpu_code_verifier.hpp src/run_cpu_moe.cpp | grep -v "src/engine/cpu_runtime_config.hpp" | grep -v "^\([^:]*:[0-9]*:\s*//\)" || (echo "[ARCH FAIL] Forbidden getenv/setenv outside cpu_runtime_config.hpp!" && exit 1)
	@! grep -rn "CpuArchKind::" src/engine/cpu_slot_pool.hpp src/engine/cpu_session_actor.hpp src/engine/cpu_moe_speculative.hpp src/engine/cpu_spec_head_drafter.hpp src/engine/cpu_external_drafter.hpp src/engine/cpu_ngram_drafter.hpp src/engine/cpu_spec_drafter_factory.hpp src/server/cpu_moe_server.hpp src/server/cpu_code_verifier.hpp src/run_cpu_moe.cpp || (echo "[ARCH FAIL] Forbidden CpuArchKind:: branch outside loader!" && exit 1)
	@! grep -rn "is_mtp_loaded\|is_draft_loaded\|is_mtp_artifact_path" src/engine/cpu_*.hpp src/server/cpu_moe_server.hpp src/server/cpu_code_verifier.hpp src/run_cpu_moe.cpp || (echo "[ARCH FAIL] Forbidden legacy concrete drafter check found!" && exit 1)
	@! grep -inE "mtp|eagle|forward_self_draft" src/engine/cpu_moe_engine.hpp || (echo "[ARCH FAIL] Forbidden speculative reference inside trunk cpu_moe_engine.hpp!" && exit 1)
	@python3 -c 'import glob, os, re, sys; lv = {}; cur = None; exec("for l in open(\"ARCHITECTURE.md\"):\n m = re.match(r\"^Level\\s+(\\d+)\\b\", l)\n if m: cur = int(m.group(1)); continue\n m2 = re.match(r\"^\\s+(src/\\S+)\", l)\n if cur is not None and m2: lv[m2.group(1)] = cur\n"); errs = [f"Unlisted in ARCHITECTURE.md DAG: {p}" for p in sorted(glob.glob("src/engine/cpu_*.hpp")) if p not in lv]; [errs.append(f"DAG violation: {f} (L{lv[f]}) includes {res} (L{lv[res]})") for f in lv if os.path.exists(f) for inc in re.findall(r"^\s*#include\s+\"([^\"]+)\"", open(f).read(), re.M) for res in ([os.path.normpath(os.path.join(os.path.dirname(f), inc))] if os.path.exists(os.path.normpath(os.path.join(os.path.dirname(f), inc))) else [os.path.normpath(os.path.join("src", inc))]) if res in lv and lv[f] <= lv[res]]; (print("\n".join("[ARCH FAIL] " + e for e in errs)) or sys.exit(1)) if errs else print(f"[check-arch] DAG OK ({len(lv)} nodes verified, 0 violations)")'
	@echo "[check-arch] PASS: All architectural invariants verified!"

test-cpu: | $(BUILD)
	@for t in $(CPU_TEST_NAMES); do \
		echo "=== [test-cpu] $$t ==="; \
		$(CXX) $(CPU_TEST_CXXFLAGS) tests/$$t.cpp -o $(BUILD)/$$t -lpthread -lm || exit 1; \
		$(BUILD)/$$t || exit 1; \
	done

test-cpu-asan: | $(BUILD)
	@for t in $(CPU_TEST_NAMES); do \
		echo "=== [test-cpu-asan] $$t ==="; \
		$(CXX) $(CPU_ASAN_CXXFLAGS) tests/$$t.cpp -o $(BUILD)/$${t}_asan -lpthread -lm || exit 1; \
		$(BUILD)/$${t}_asan || exit 1; \
	done

verify:
	python3 -u scripts/regression_gate.py http://127.0.0.1:8080

clean:
	rm -rf $(BUILD)

.PHONY: all orochi-cpu check-arch test-cpu test-cpu-asan windows verify clean

endif
