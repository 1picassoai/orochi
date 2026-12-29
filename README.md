# OROCHI 大蛇

**Pure C++17 LLM inference engine for consumer 8 GB / 16 GB GPUs and Apple Silicon.**

[![License](https://img.shields.io/badge/License-Apache%202.0-215440.svg)](./LICENSE)
[![Release](https://img.shields.io/badge/Release-v0.3.6-FF6B00.svg)](https://github.com/1picassoai/orochi/releases/tag/v0.3.6)
[![Better Engines](https://img.shields.io/badge/Listed%20on-Better%20Engines-10B981.svg)](https://better-engines.online/engines/orochi)
[![Wiki](https://img.shields.io/badge/Wiki-Architecture-1B1916.svg)](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)
[![Stars](https://img.shields.io/github/stars/1picassoai/orochi?style=flat&color=FF6B00)](https://github.com/1picassoai/orochi/stargazers)

<p align="center">
  <a href="https://x.com/_Vinnj">
    <img src="https://img.shields.io/badge/FOLLOW_ME_ON_X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow me on X" />
  </a>
</p>

> **Powered by OROX:** OROCHI is built on **[OROX](https://github.com/1picassoai/orox)** — our open Apache-2.0 zero-CUDA micro-SDK (`~119 KB`) for Vulkan 1.2 & Apple Metal 4 (`4.5-bit S4 Quant`, `1M KV-Vault`, `LFU Tiered Cache`, `Live GPU Telemetry`). Building your own inference engine? Drop OROX straight in!

---

## Choose Your Platform (`v0.3.6`)

| Platform Family | Status | Headline Performance | Download | Full Guide |
| :--- | :---: | :--- | :--- | :--- |
| **Linux & Windows** *(NVIDIA / AMD · Pure Vulkan 1.2)* | **Stable** | **180B `Qwen3.8-Flash-Next` (JIT 4-bit S4) on 16 GB RTX 5080:** **1M Context (`998,695` tok · `1.107s` cold SSD `.orokv` restore · `14.53 GiB` VRAM · `0% CUDA`)** · **152/164 (92.68%) HumanEval** · **30–34 tok/s** decode (32K) / **18.6–23.8 tok/s** up to 997K · 30B Dense: **27–29 tok/s** on 8 GB · **60.9 tok/s** on 16 GB | [`Linux x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/orochi-v0.3.6-linux-x86_64) · [`Windows x64`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/orochi-v0.3.6-windows-x86_64.exe) | [Linux & Windows Guide ->](./docs/VULKAN.md) |
| **macOS Apple Silicon** *(M1–M5 · Native Metal 4.0)* | **Stable** | 30B Dense on base 16 GB M5: **156/164 (95.12%) HumanEval** · **22–32 tok/s** (1K–3K, 44–61 multi-turn) · **15–22 tok/s** (7K–10K) · dynamic 262K KV | [`macOS .dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/OROCHI-v0.3.6-macos-arm64.dmg) · [`1.0 MB Binary`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/orochi-v0.3.6-macos-arm64) | [Apple Silicon Guide ->](./docs/APPLE_SILICON.md) |

---

## 180B LLM on Single 16 GB RTX 5080 (`Qwen3.8-Flash-Next` · JIT 4-bit S4 · Pure Vulkan 1.2)

Measured on official raw BF16 `Qwen/Qwen3.8-Flash-Next` quantized on-the-fly via Native JIT 4-bit S4 (`0% CUDA`, `0% Python`, Wave32 Subgroup Split-K FlashAttention-2 QSA, Split 4.5-bit Group-64 S4 KV + AVX2 INT8 Sparse QSA Indexer):

| Metric | Measured Result | Notes |
| :--- | :---: | :--- |
| **1M Context Live Run (33 turns)** | **`998,695` tok · `18.6–23.8 tok/s`** | **`19.01 tok/s`** decode @ `997K` · **`70.3–116.1 tok/s`** delta prefill · **`14.53 GiB`** (`14,877 / 16,303 MiB`) flat VRAM · `0% CUDA` · 100% prefix reuse ([1M Live Receipts](./docs/benchmarks/1m_proof/1m_github_receipts.md)) |
| **Cold NVMe `.orokv` Vault Restore** | **`1.107s`** (`998,631` tok / `6.910 GiB`) | Saves in **`3.689s`** (`65K` / `568 MiB`: `0.35s` save, `0.18s` restore) · 100% prefix-cache hit & verbatim `~5K` + `~900K` needle recall after full GPU wipe |
| **Official HumanEval (164/164, pass@1)** | **152 / 164 (92.68%)** | Zero-shot, `temp=0.0`, Think OFF, 0 retries ([JSON](./docs/benchmarks/qwen38_flash_next_180b_rtx5080_vulkan_humaneval_164.json) · [CSV](./docs/benchmarks/qwen38_flash_next_180b_rtx5080_vulkan_humaneval_164.csv)) |
| **Decode Speed (32K · 164-task avg / peak)** | **30.70 / 34.35 tok/s** | Across 40,240 generated tokens (`33.13 tok/s` sustained over 6,187-tok Rust crate) |
| **Prefill Speed (B=128 delta / warm KV hit)** | **70.3–116.1 / 542.5 tok/s** | Coalesced 128B warp-load GEMM + AVX2 4-token CPU experts + prefix cache reuse |
| **Active VRAM (`nvidia-smi`)** | **14.53 GiB** (`14,877 / 16,303 MiB`) | Dead-flat across 1M context (`6.75 GiB` Split S4 KV + hot S4 GPU experts) · 100% consumer 16 GB card |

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

**Linux / Windows — 180B `Qwen3.8-Flash-Next` (1M Context + `.orokv` Vault on 16 GB VRAM · Pure Vulkan 1.2):**
```bash
./orochi-v0.3.6-linux-x86_64 serve ./qwen38_flash_next --ctx 1048576 --kv-vault session.orokv --threads 16 --port 8080
```

**Linux / Windows — 30B Dense (8 GB / 16 GB VRAM · Pure Vulkan 1.2):**
```bash
./orochi-v0.3.6-linux-x86_64 run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

**macOS (Apple Silicon · Metal 4.0):** Download [`OROCHI-v0.3.6-macos-arm64.dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/OROCHI-v0.3.6-macos-arm64.dmg), open the `.pkg`, then run:
```bash
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --draft ./Muse-Glimmer-1.5-30B-assistant --hot 0 --warm 3 --cascade 100 --port 8085
```

Built-in **Web Chat UI**, **OpenAI (`/v1/chat/completions`)**, and **Anthropic (`/v1/messages`, Claude Code / OpenCode)** APIs are included in the single binary.

---

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
