# OROCHI 大蛇 — Run 30B Dense & 35B MoE LLMs on Consumer 8 GB & 16 GB GPUs

> **One pure C++17 + Vulkan 1.2 binary (~2.3 MB). Zero CUDA. Zero Python. Zero speculative-decoding tricks.** Point OROCHI at your existing `.gguf` and run 30B dense models at **27–29 tok/s on 8 GB GPUs** (`7.53 / 8.00 GiB`) and **61 tok/s on 16 GB GPUs** (`10.78 / 16.0 GiB` with **262K GPU-resident KV**).

[![License](https://img.shields.io/badge/License-Apache%202.0-215440.svg)](./LICENSE)
[![Release](https://img.shields.io/badge/Release-v0.3.0-FF6B00.svg)](https://github.com/1picassoai/orochi/releases/tag/v0.3.0)
[![Wiki](https://img.shields.io/badge/Engineering%20Deep%20Dive-GitHub%20Wiki-1B1916.svg)](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)
[![Stars](https://img.shields.io/github/stars/1picassoai/orochi?style=flat&color=FF6B00)](https://github.com/1picassoai/orochi/stargazers)

---

## Choose Your Platform (`v0.3.0`)

| Platform | Hardware | Verified Headline *(plain decode, 0% SD)* | Direct Download | Deep Dive |
| :--- | :--- | :--- | :--- | :--- |
| **Linux (`x86_64`)** | 8–16 GB Vulkan 1.2 GPU (NVIDIA / AMD) | **Muse-Glimmer-1.5 30B** (`15.7 GB` GGUF): **27–29 tok/s** on 8 GB RTX 3070 (`7.53 GiB`) · **60.9 tok/s** sustained (4.7K code) on 16 GB RTX 5070 Ti (**262K GPU KV**, `10.78 GiB`) | [`orochi-v0.3.0-linux-x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-linux-x86_64) *(~2.3 MB)* | [How 30B Fits in 8 GB →](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2) |
| **Windows (`x64`)** | 8–16 GB Vulkan 1.2 GPU (Zero CUDA Toolkit) | **Qwen3.5-35B-A3B** (MoE GGUF) on 8 GB RTX 3070: **38.1 tok/s**, **262K KV-Vault**, **0% Python** | [`orochi-v0.3.0-windows-x86_64.exe`](https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-windows-x86_64.exe) *(~3.3 MB)* | [Wiki Home →](https://github.com/1picassoai/orochi/wiki) |

---

## Run in 30 Seconds

**Linux (`x86_64`):**
```bash
chmod +x orochi-v0.3.0-linux-x86_64
./orochi-v0.3.0-linux-x86_64 run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

**Windows (PowerShell):**
```powershell
.\orochi-v0.3.0-windows-x86_64.exe run .\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

Opens the built-in **Web Chat UI** (`http://127.0.0.1:8080`) plus **OpenAI (`/v1/*`)** and **Ollama (`/api/*`)** compatible APIs for **Cline, Cursor, Aider & Open WebUI**.

---

## Verified Benchmarks (Pure Vulkan 1.2 · Zero CUDA · Zero Speculative Decode)

| Model | GPU | Active VRAM | Plain Decode | Context | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Meta `Muse-Glimmer-1.5-30B`** *(Dense · Q4_K)* | **16 GB RTX 5070 Ti** | **10.78 / 15.92 GiB** | **60.9 tok/s** *(4.7K real code)* | **262K 100% GPU VRAM KV** | **52/52 layers 100% GPU 3.125-bit DP4A** (`0` CPU tail, `0` 2-bit weights, 4-bit LM Head, `0` VUID errors) |
| **Meta `Muse-Glimmer-1.5-30B`** *(Dense · Q4_K)* | **8 GB RTX 3070** | **7.53 / 8.00 GiB** | **27.0–29.1 tok/s** *(26.6 @ 8.8K)* | **32K VRAM** *(262K KV-Vault)* | **100% 3.125-bit GPU weights** + L2-hot 4-row AVX2 tail · `7.0–7.5 / 8` multi-file TS+Jest |
| **`Qwen3.5-35B-A3B`** *(MoE · Q4_K)* | **8 GB RTX 3070** | **7.4 / 8.00 GiB** | **38.1 tok/s** | **262K KV-Vault** | 0% CUDA, 0% Python, 0 Vulkan VUID errors |
| **`Qwen3.8-27B`** *(Dense)* | **8 GB RTX 3070** | **7.5 / 8.00 GiB** | **16.8 tok/s** | **100K+** | Full Dense Dual-Brain |

> **Full Technical Breakdown (Read the Math):** [Running 30B Dense Models in 8 GB VRAM at 27 tok/s in Pure Vulkan 1.2 (GitHub Wiki)](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)

---

## Build From Source (Vanilla Ubuntu 22.04 / 24.04 / 26.04 · Zero ROCm / Zero CUDA)

> **Experimental Open-Source Build:** Links only against stock `libvulkan.so.1` (AMD Mesa RADV with native `VK_EXT_subgroup_size_control` Wave32, NVIDIA Vulkan, or Intel ANV). Zero extra apt repos, zero DKMS, zero Python. Please report hardware quirks via [GitHub Issues](https://github.com/1picassoai/orochi/issues).

```bash
# Stock Ubuntu packages only
sudo apt-get update && sudo apt-get install -y g++ make glslang-tools libvulkan-dev vulkan-tools

git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)

# Enumerate all Vulkan 1.2 GPUs, drivers (RADV / NVIDIA), VRAM & Wave32 support
./build/orochi probe --all
```

---

## Multi-GPU Pure Vulkan 1.2 (`--tp` / `--pp`) & Zero Host-RAM Mirror (`O_DIRECT`)

OROCHI streams multi-shard GGUF weights directly from NVMe into each GPU's `DEVICE_LOCAL` VRAM through a single reusable staging slab — **never mirroring the model in host RAM** (ideal for `VRAM > Host RAM` rigs such as `4× 48 GiB AMD W7900` on a `96 GiB RAM` miniPC).

```bash
# 1. Single-GPU smoke test (works on AMD Mesa RADV / Ryzen AI Max+ 395 / NVIDIA)
./build/orochi run /path/to/model.gguf --gpus 0 --ctx 4096 --max-tokens 128 --temp 0.0 \
  --prompt "Explain why direct NVMe-to-VRAM streaming avoids host RAM OOM crashes."

# 2. Multi-GPU 4-Card Tensor Parallelism (--tp: all 4 GPUs compute simultaneously, DP4A Q2_K/Q4_K)
./build/orochi run /path/to/sharded-gguf-dir --gpus 0,1,2,3 --tp --ctx 4096 --max-tokens 128 --temp 0.0 \
  --prompt "Summarize private local genomic inference across 4x 48 GB GPUs."

# 3. OpenAI-compatible HTTP server across all 4 GPUs (--tp or --pp)
./build/orochi serve /path/to/sharded-gguf-dir --gpus all --tp --host 127.0.0.1 --port 8080 --ctx 4096

# 4. Large Tiered MoE models (DeepSeek-V4.1-Flash-1214 763B / Qwen3.5-397B-A17B)
./build/orochi run /path/to/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S/ --port 8080
./build/orochi run /path/to/Qwen3.5-397B-A17B-UD-IQ2_XXS/ --port 8080
```

### Verified Multi-GPU Pure Vulkan 1.2 Benchmarks (`--tp`, `DP4A=ON`, Zero Speculative Decoding)

| Model | Hardware | Active VRAM | Decode (`--tp`) | Prefill | Peak Host RAM (`VmRSS` / `VmHWM`) | AllReduce |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.3-70B-Instruct` (`Q4_K_M`, 39.1 GiB)** | `4× RTX 3090` (96 GiB) | `40.88 GiB` | **`22.24 tok/s`** | `40.6 tok/s` | **`0.22 GiB` / `0.35 GiB`** | `3.20 ms/tok` |
| **`Llama-3.1-405B-Instruct` (`Q2_K`, 143.3 GiB)** | `4× RTX 4090 48 GB` (192 GiB) | `148.22 GiB` | **`10.32 tok/s`** | `31.9 tok/s` | **`0.32 GiB` / `0.54 GiB`** | `2.66 ms/tok` |

*(For safe multi-GPU VRAM walls and live AMD DRM / NVIDIA per-card power, temp & VRAM telemetry, install **[ONI](https://github.com/1picassoai/oni)** first and run `oni host`.)*

- **OpenAI / Coding Agents:** Point Cline, Roo Code, Cursor, or Aider at `http://127.0.0.1:8080/v1` (any API key).
- **Ollama Drop-In:** Supports `/api/tags`, `/api/chat`, `/api/generate`, and zero-leak live model hot-switching (`/api/switch`).
- **Source & Shaders:** Pure C++17 in [`src/`](./src/) + 60+ GLSL Vulkan 1.2 compute shaders in [`shaders/`](./shaders/).
- **Translations:** [中文](./README_zh.md) · [日本語](./README_ja.md) · [Security](./SECURITY.md)

---

## License

Licensed under the **[Apache License, Version 2.0](./LICENSE)**.
