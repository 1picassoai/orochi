UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)

CXX := clang++
BUILD := build
OBJ := $(BUILD)/obj_metal
METAL_CXXFLAGS := -O3 -std=c++17 -fno-rtti -DOROCHI_METAL -Isrc -pthread -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-function
METAL_OBJCXXFLAGS := $(METAL_CXXFLAGS) -ObjC++ -fobjc-arc
METAL_LDFLAGS := -framework Metal -framework Foundation -lpthread
METAL_HDRS := $(wildcard src/metal/*.hpp) $(wildcard src/metal/shaders/*.hpp) $(wildcard src/server/*.hpp) src/engine/slot_kv_pool.hpp src/engine/batch_scheduler.hpp src/cli_dispatch.hpp src/bpe_tokenizer.hpp src/model_config.hpp src/gguf_jit.hpp src/safetensors_jit.hpp

all: $(BUILD)/orochi

$(BUILD) $(OBJ):
	mkdir -p $@

$(OBJ)/main.o: src/main.cpp src/cli_dispatch.hpp | $(OBJ)
	$(CXX) $(METAL_CXXFLAGS) -c $< -o $@

$(OBJ)/run_metal.o: src/run_metal.mm $(METAL_HDRS) | $(OBJ)
	$(CXX) $(METAL_OBJCXXFLAGS) -c $< -o $@

$(BUILD)/orochi: $(OBJ)/main.o $(OBJ)/run_metal.o | $(BUILD)
	$(CXX) $(OBJ)/main.o $(OBJ)/run_metal.o -o $@ $(METAL_LDFLAGS)

clean:
	rm -rf $(BUILD)

.PHONY: all clean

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

SRCS := src/main.cpp src/server/tiered_http.cpp src/run_dsv41.cpp src/run_glm5.cpp src/run_glm53.cpp src/run_muse816.cpp src/run_kimi1t.cpp src/run_qwen35.cpp src/run_qwen4_exp.cpp src/run_dense.cpp src/run_drift.cpp src/run_ouro_ling.cpp src/run_mgpu.cpp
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
WIN_LDFLAGS ?= -Wl,--gc-sections -static -static-libgcc -static-libstdc++ -L$(BUILD) -lvulkan-1 -lws2_32 -lpthread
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

verify:
	python3 -u scripts/regression_gate.py http://127.0.0.1:8080

clean:
	rm -rf $(BUILD)

.PHONY: all windows verify clean

endif
