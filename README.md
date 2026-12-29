# OROCHI 大蛇

**Pure C++17 LLM inference engine for consumer 8 GB / 16 GB GPUs and Apple Silicon.**

[![License](https://img.shields.io/badge/License-Apache%202.0-215440.svg)](./LICENSE)
[![Release](https://img.shields.io/badge/Release-v0.3.5-FF6B00.svg)](https://github.com/1picassoai/orochi/releases/tag/v0.3.5)
[![Better Engines](https://img.shields.io/badge/Listed%20on-Better%20Engines-10B981.svg)](https://better-engines.online/engines/orochi)
[![Wiki](https://img.shields.io/badge/Wiki-Architecture-1B1916.svg)](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)
[![Stars](https://img.shields.io/github/stars/1picassoai/orochi?style=flat&color=FF6B00)](https://github.com/1picassoai/orochi/stargazers)

<p align="center">
  <a href="https://x.com/_Vinnj">
    <img src="https://img.shields.io/badge/FOLLOW_ME_ON_X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow me on X" />
  </a>
</p>

---

## Choose Your Platform (`v0.3.5`)

| Platform Family | Status | Headline Performance | Download | Full Guide |
| :--- | :---: | :--- | :--- | :--- |
| **Linux & Windows** *(NVIDIA / AMD · Pure Vulkan 1.2)* | **Stable** | **180B Raw BF16 (`Qwen3.8-Flash-Next`) on 16 GB RTX 5080:** **152/164 (92.68%) HumanEval** · **30–34 tok/s** decode · **542 tok/s** warm prefill · `14.42 GiB` VRAM · 30B Dense: **27–29 tok/s** on 8 GB · **60.9 tok/s** on 16 GB | [`Linux x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.5/orochi-v0.3.5-linux-x86_64) · [`Windows x64`](https://github.com/1picassoai/orochi/releases/download/v0.3.5/orochi-v0.3.5-windows-x86_64.exe) | [Linux & Windows Guide ->](./docs/VULKAN.md) |
| **macOS Apple Silicon** *(M1–M5 · Native Metal 4.0)* | **Stable** | 30B Dense on base 16 GB M5: **156/164 (95.12%) HumanEval** · **22–32 tok/s** (1K–3K, 44–61 multi-turn) · **15–22 tok/s** (7K–10K) · dynamic 262K KV | [`macOS .dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.5/OROCHI-v0.3.5-macos-arm64.dmg) · [`1.0 MB Binary`](https://github.com/1picassoai/orochi/releases/download/v0.3.5/orochi-v0.3.5-macos-arm64) | [Apple Silicon Guide ->](./docs/APPLE_SILICON.md) |

---

## 180B LLM on Single 16 GB RTX 5080 (`Qwen3.8-Flash-Next` · Pure Vulkan 1.2)

Measured on official raw BF16 `Qwen/Qwen3.8-Flash-Next` (`14.42 GiB` active VRAM / `14,843 MiB` `nvidia-smi`, `0% CUDA`, `0% Python`, Native JIT S4 + Wave32 Subgroup Split-K FlashAttention-2 QSA + 32K context):

| Metric | Measured Result | Notes |
| :--- | :---: | :--- |
| **Official HumanEval (164/164, pass@1)** | **152 / 164 (92.68%)** | Zero-shot, `temp=0.0`, Think OFF, 0 retries ([JSON](./docs/benchmarks/qwen38_flash_next_180b_rtx5080_vulkan_humaneval_164.json) · [CSV](./docs/benchmarks/qwen38_flash_next_180b_rtx5080_vulkan_humaneval_164.csv)) |
| **Decode Speed (164-task avg / peak)** | **30.70 / 34.35 tok/s** | Across 40,240 generated tokens (`33.13 tok/s` sustained over 6,187-tok Rust crate) |
| **Prefill Speed (cold / warm KV hit)** | **48.8–55.1 / 542.5 tok/s** | Zero-barrier Split-K QSA + prefix cache reuse |
| **Active VRAM (`nvidia-smi`)** | **14.42 GiB** (`14,843 / 16,303 MiB`) | 3,833 hot S4 GPU expert slots · 100% consumer 16 GB card |

---

## Apple Silicon Context vs. Speed (Base 16 GB M5 · 30B Dense)

Measured on `Muse-Glimmer-1.5 30B Dense` (`11.17 GiB` unified memory, strict Q3+/Q4, bit-exact dense output). On 16 GB Macs, close heavy background apps (VMs, large IDEs, dozens of browser tabs) for smooth 30B runs; 24 GB+ Macs multitask freely.

| Context Length | Measured Speed | Notes |
| :--- | :---: | :--- |
| **1K – 3K tokens** (fresh) | **22 – 32 tok/s** | Single-file coding & generation |
| **1K – 3K tokens** (multi-turn) | **44 – 61 tok/s** | Cached KV prefix (`< 1s` TTFT) |
| **7K – 10K tokens** | **15 – 22 tok/s** | Large specs & coding agents (`83–89 tok/s` prefill) |
| **18K – 31K tokens** | **12 – 15 tok/s** | Deep sessions (`14.87 tok/s` sustained to `23.6K` ctx) |
| **HumanEval (164/164, pass@1)** | **156/164 (95.12%)** | Zero-shot, `temp=0`, Think OFF, Compiler OFF ([JSON](./docs/benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.json) · [CSV](./docs/benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.csv)) |

---

## Quick Start

**Linux / Windows — 180B `Qwen3.8-Flash-Next` (16 GB VRAM · Pure Vulkan 1.2):**
```bash
./orochi-v0.3.5-linux-x86_64 serve ./qwen38_flash_next --ctx 32768 --threads 16 --port 8080
```

**Linux / Windows — 30B Dense (8 GB / 16 GB VRAM · Pure Vulkan 1.2):**
```bash
./orochi-v0.3.5-linux-x86_64 run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

**macOS (Apple Silicon · Metal 4.0):** Download [`OROCHI-v0.3.5-macos-arm64.dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.5/OROCHI-v0.3.5-macos-arm64.dmg), open the `.pkg`, then run:
```bash
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --draft ./Muse-Glimmer-1.5-30B-assistant --hot 0 --warm 3 --cascade 100 --port 8085
```

Built-in **Web Chat UI**, **OpenAI (`/v1/chat/completions`)**, and **Anthropic (`/v1/messages`, Claude Code / OpenCode)** APIs are included in the single binary.

---

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
