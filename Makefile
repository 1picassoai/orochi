CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=x86-64-v3 -mavx2 -mfma -mf16c -pthread -Wall -Wextra -Wno-missing-field-initializers
LDFLAGS ?= -lvulkan -lpthread

BUILD := build
SPVS := $(BUILD)/gemv_s4_off.spv $(BUILD)/gemv_s4_swiglu.spv $(BUILD)/gemv_s2_off.spv $(BUILD)/gemv_s2_dp4a.spv $(BUILD)/gemv_s2_q8_dp4a.spv $(BUILD)/gemv_s2_swiglu.spv $(BUILD)/gemv_s2_swiglu_dp4a.spv $(BUILD)/gemv_s2_swiglu_q8_dp4a.spv $(BUILD)/gemm_s2_batch.spv $(BUILD)/gemv_s3_off.spv $(BUILD)/gemv_s3_dp4a.spv $(BUILD)/gemv_s3_q8_dp4a.spv $(BUILD)/gemv_s3_swiglu_q8_dp4a.spv $(BUILD)/fwht128_vec.spv $(BUILD)/fwht128_q8.spv $(BUILD)/swiglu_fwht128.spv $(BUILD)/gemm_s4_batch.spv $(BUILD)/gemm_s4_spec8.spv $(BUILD)/gemm_s4_tiled.spv $(BUILD)/gemm_s4_dp4a.spv $(BUILD)/gemv_s4_trans_off.spv \
        $(BUILD)/bw_probe.spv $(BUILD)/router_fp32.spv \
        $(BUILD)/rmsnorm.spv $(BUILD)/add_rmsnorm.spv $(BUILD)/post_norm_add_norm.spv $(BUILD)/attn_gqa_step.spv $(BUILD)/attn_gqa_prefill.spv $(BUILD)/attn_bidir.spv $(BUILD)/vec_ops.spv \
        $(BUILD)/deltanet_off.spv $(BUILD)/deltanet_batch.spv $(BUILD)/conv1d_batch.spv $(BUILD)/conv1d_silu.spv $(BUILD)/simhash_1b_gate.spv

all: $(BUILD)/orochi

$(BUILD):
	mkdir -p $(BUILD)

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

$(BUILD)/%.spv: shaders/%.comp | $(BUILD)
	glslangValidator -V --target-env vulkan1.2 $< -o $@

$(BUILD)/embedded_spv.hpp: $(SPVS)
	@echo "#pragma once" > $@
	@for f in $(SPVS); do \
	  name=$$(basename $$f .spv)_spv; \
	  python3 -c "import sys; d=open('$$f','rb').read(); print('static const unsigned char $$name[] = {' + ','.join(str(b) for b in d) + '};'); print('static const unsigned int $$name' + '_len = ' + str(len(d)) + ';')" >> $@; \
	done

ENGINE_HDRS := $(wildcard src/engine/*.hpp src/engine/*.inc)
SERVER_HDRS := $(wildcard src/server/*.hpp)
CORE_HDRS   := src/chat_ui.hpp src/model_config.hpp src/safetensors_jit.hpp src/gguf_jit.hpp src/bpe_tokenizer.hpp src/decision.hpp src/gemma4_draft.hpp src/vq4_lut.hpp src/vk_dense_engine.hpp $(ENGINE_HDRS) $(SERVER_HDRS)

$(BUILD)/orochi: src/main.cpp $(CORE_HDRS) $(BUILD)/embedded_spv.hpp
	$(CXX) $(CXXFLAGS) -I$(BUILD) -Isrc src/main.cpp -o $@ $(LDFLAGS)
	strip --strip-unneeded $@

MINGW_CXX ?= x86_64-w64-mingw32-g++-posix
MINGW_DLLTOOL ?= x86_64-w64-mingw32-dlltool
MINGW_STRIP ?= x86_64-w64-mingw32-strip
WIN_CXXFLAGS ?= -O3 -std=c++17 -march=x86-64-v3 -mavx2 -mfma -mf16c -pthread -Wall -Wextra -Wno-missing-field-initializers
WIN_LDFLAGS ?= -static -static-libgcc -static-libstdc++ -L$(BUILD) -lvulkan-1 -lws2_32 -lpthread

$(BUILD)/libvulkan-1.a: src/vulkan-1.def | $(BUILD)
	$(MINGW_DLLTOOL) -d $< -l $@

$(BUILD)/orochi.exe: src/main.cpp $(CORE_HDRS) $(BUILD)/embedded_spv.hpp $(BUILD)/libvulkan-1.a
	mkdir -p $(BUILD)/vk_inc && cp -r /usr/include/vulkan $(BUILD)/vk_inc/ && ([ -d /usr/include/vk_video ] && cp -r /usr/include/vk_video $(BUILD)/vk_inc/ || true)
	$(MINGW_CXX) $(WIN_CXXFLAGS) -I$(BUILD) -I$(BUILD)/vk_inc -Isrc src/main.cpp -o $@ $(WIN_LDFLAGS)
	$(MINGW_STRIP) --strip-unneeded $@

windows: $(BUILD)/orochi.exe

verify:
	python3 -u scripts/regression_gate.py http://127.0.0.1:8080

clean:
	rm -rf $(BUILD)

.PHONY: all windows verify clean
