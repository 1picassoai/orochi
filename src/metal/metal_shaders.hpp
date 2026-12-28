#pragma once
// metal_shaders.hpp — Facade header assembling OROCHI's modular Apple Silicon MSL shader domains.
// Domain modules (SOLID Single-Responsibility split):
//   - shaders/metal_abi.hpp          : Host C++ ABI mirrors + shared MSL prelude, constants, helpers & structs
//   - shaders/metal_norm_shaders.hpp : RMSNorm, FWHT-128, activations, elementwise, tap-concat, Top-K & EMA
//   - shaders/metal_gemm_shaders.hpp : Q4/S3/S2 GEMV & GEMM (B=1..16, PF64), Split-K Down^T & LM Head
//   - shaders/metal_attn_shaders.hpp : RoPE, KV-write/compact, Flash-GQA (B=1/B=2..16/Shared-KV) & DraftTree

#include "shaders/metal_abi.hpp"
#include "shaders/metal_norm_shaders.hpp"
#include "shaders/metal_gemm_shaders.hpp"
#include "shaders/metal_attn_shaders.hpp"

#include <string>

namespace orochi_metal {

inline const std::string& get_orochi_metal_shader_source() {
    static const std::string kSource = []() {
        std::string s;
        s.reserve(300000);
        s.append(OROCHI_MSL_PRELUDE);
        s.push_back('\n');
        s.append(OROCHI_MSL_NORM);
        s.push_back('\n');
        s.append(OROCHI_MSL_GEMM);
        s.push_back('\n');
        s.append(OROCHI_MSL_ATTN);
        return s;
    }();
    return kSource;
}

static const char* const OROCHI_MSL_SOURCE = get_orochi_metal_shader_source().c_str();

} // namespace orochi_metal
