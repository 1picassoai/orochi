# OROCHI 大蛇

**Pure C++17 LLM inference engine for consumer 8 GB / 16 GB GPUs and Apple Silicon.**

[![License](https://img.shields.io/badge/License-Apache%202.0-215440.svg)](./LICENSE)
[![Release](https://img.shields.io/badge/Release-v0.3.3-FF6B00.svg)](https://github.com/1picassoai/orochi/releases/tag/v0.3.3)
[![Better Engines](https://img.shields.io/badge/Listed%20on-Better%20Engines-10B981.svg)](https://better-engines.online/engines/orochi)
[![Wiki](https://img.shields.io/badge/Wiki-Architecture-1B1916.svg)](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)
[![Stars](https://img.shields.io/github/stars/1picassoai/orochi?style=flat&color=FF6B00)](https://github.com/1picassoai/orochi/stargazers)

<p align="center">
  <a href="https://x.com/_Vinnj">
    <img src="https://img.shields.io/badge/FOLLOW_ME_ON_X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow me on X" />
  </a>
</p>

---

## Choose Your Platform (`v0.3.3`)

| Platform Family | Status | Headline Performance | Download | Full Guide |
| :--- | :---: | :--- | :--- | :--- |
| **Linux & Windows** *(NVIDIA / AMD · Pure Vulkan 1.2)* | **Stable** | 30B Dense: **27–29 tok/s** on 8 GB · **60.9 tok/s** on 16 GB (262K VRAM KV) · 35B MoE: **38.1 tok/s** on 8 GB | [`Linux x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/orochi-v0.3.3-linux-x86_64) · [`Windows x64`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/orochi-v0.3.3-windows-x86_64.exe) | [Linux & Windows Guide ->](./docs/VULKAN.md) |
| **macOS Apple Silicon** *(M1–M5 · Native Metal 4.0)* | **Stable** | 30B Dense on base 16 GB M5: **156/164 (95.12%) HumanEval** · **22–32 tok/s** (1K–3K, 44–61 multi-turn) · **15–22 tok/s** (7K–10K) · dynamic 262K KV | [`macOS .dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/OROCHI-v0.3.3-macos-arm64.dmg) · [`1.0 MB Binary`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/orochi-v0.3.3-macos-arm64) | [Apple Silicon Guide ->](./docs/APPLE_SILICON.md) |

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

**macOS (Apple Silicon · Metal 4.0):** Download [`OROCHI-v0.3.3-macos-arm64.dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/OROCHI-v0.3.3-macos-arm64.dmg), open the `.pkg`, then run:
```bash
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --draft ./Muse-Glimmer-1.5-30B-assistant --hot 0 --warm 3 --cascade 100 --port 8085
```

**Linux / Windows (Pure Vulkan 1.2 · Stable):**
```bash
./orochi-v0.3.3-linux-x86_64 run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

Built-in **Web Chat UI**, **OpenAI (`/v1/chat/completions`)**, and **Anthropic (`/v1/messages`, Claude Code / OpenCode)** APIs are included in the single binary.

---

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
