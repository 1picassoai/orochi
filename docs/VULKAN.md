**English** | [Deutsch](./VULKAN_de.md) | [日本語](./VULKAN_ja.md)

# OROCHI for Linux & Windows (Pure Vulkan 1.2 · Stable)

Pure **C++17 + Vulkan 1.2** inference engine for NVIDIA, AMD, and Intel GPUs (`~2.3 MB` Linux binary / `~3.3 MB` Windows `.exe`) with OpenAI and Ollama-compatible APIs plus a built-in Web Chat UI.

For Apple Silicon Macs (Beta), see the [Apple Silicon Guide](./APPLE_SILICON.md).

---

## Downloads (`v0.3.1`)

- **Linux (`x86_64` · `~2.3 MB`):** [`orochi-v0.3.1-linux-x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.1/orochi-v0.3.1-linux-x86_64)
- **Windows (`x64` · `~3.3 MB`):** [`orochi-v0.3.1-windows-x86_64.exe`](https://github.com/1picassoai/orochi/releases/download/v0.3.1/orochi-v0.3.1-windows-x86_64.exe)

---

## Quick Start

**Linux (`x86_64`):**
```bash
chmod +x orochi-v0.3.1-linux-x86_64
./orochi-v0.3.1-linux-x86_64 run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

**Windows (PowerShell):**
```powershell
.\orochi-v0.3.1-windows-x86_64.exe run .\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

---

## Verified Benchmarks (Pure Vulkan 1.2 · Plain Decode)

| Model | GPU | Active VRAM | Plain Decode | Context | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Meta `Muse-Glimmer-1.5-30B`** *(Dense · Q4_K)* | **16 GB RTX 5070 Ti** | **10.78 / 15.92 GiB** | **60.9 tok/s** *(4.7K real code)* | **262K 100% GPU VRAM KV** | 52/52 layers 100% GPU 3.125-bit DP4A (`0` CPU tail, 4-bit LM Head) |
| **Meta `Muse-Glimmer-1.5-30B`** *(Dense · Q4_K)* | **8 GB RTX 3070** | **7.53 / 8.00 GiB** | **27.0–29.1 tok/s** *(26.6 @ 8.8K)* | **32K VRAM** *(262K KV-Vault)* | 100% 3.125-bit GPU weights + L2-hot 4-row AVX2 tail |
| **`Qwen3.5-35B-A3B`** *(MoE · Q4_K)* | **8 GB RTX 3070** | **7.40 / 8.00 GiB** | **38.1 tok/s** | **262K KV-Vault** | Pure Vulkan 1.2, 0 Vulkan validation errors |
| **`Qwen3.8-27B`** *(Dense)* | **8 GB RTX 3070** | **7.50 / 8.00 GiB** | **16.8 tok/s** | **100K+** | Full Dense Dual-Brain |

> **Full Technical Deep Dive:** [Running 30B Dense Models in 8 GB VRAM at 27 tok/s in Pure Vulkan 1.2 (GitHub Wiki)](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)

---

## Build From Source (Vanilla Ubuntu 22.04 / 24.04 / 26.04)

Links only against stock `libvulkan.so.1` (AMD Mesa RADV with native `VK_EXT_subgroup_size_control` Wave32, NVIDIA Vulkan, or Intel ANV):
```bash
sudo apt-get update && sudo apt-get install -y g++ make glslang-tools libvulkan-dev vulkan-tools
git clone https://github.com/1picassoai/orochi.git && cd orochi
make -j4
./build/orochi probe
```

---

## Multi-GPU (`--tp` / `--pp`) & Direct NVMe-to-VRAM Streaming (`O_DIRECT`)

```bash
# Single-GPU smoke test (AMD Mesa RADV / Ryzen AI Max+ 395 / NVIDIA)
./build/orochi run /path/to/model.gguf --prompt "Write a C++17 ring buffer." --max-tokens 128

# Multi-GPU 4-Card Tensor Parallelism (--tp)
./build/orochi run /path/to/model.gguf --tp --dp4a --prompt "Explain Vulkan subgroups." --max-tokens 128

# OpenAI-compatible HTTP server across 4 GPUs
./build/orochi serve /path/to/model.gguf --tp --dp4a --port 8080

# Large Tiered MoE models (DeepSeek-V4.1-Flash-1214 763B / Qwen3.5-397B-A17B)
./build/orochi serve /path/to/763B-MoE-Q4.gguf --tp --port 8080
```

### Verified Multi-GPU Pure Vulkan 1.2 Benchmarks (`--tp`, `DP4A=ON`, Plain Decode)

| Hardware | Model | Mode | Verified Speed | Peak Host RAM |
| :--- | :--- | :---: | :---: | :---: |
| **4x RTX 4090 (96 GB VRAM)** | **`Qwen3.5-35B-A3B` (`Q4_K_M`, 20.6 GiB)** | `--tp` (All-GPU) | **206.5 tok/s** *(4x DP4A, 0.25x host copy)* | `< 0.5 GiB` (`O_DIRECT`) |
| **4x RTX 4090 (96 GB VRAM)** | **`Qwen3.5-397B-A17B` (`IQ4_XS`, 214 GiB)** | `--tp` Tiered MoE | **10.7–11.7 tok/s** | `< 0.6 GiB` (`O_DIRECT`) |
| **4x RTX 5090 (128 GB VRAM)** | **`DeepSeek-V4.1-Flash-1214` (`Q4_K_M`, 425 GiB)** | `--tp` Tiered MoE | **6.1–6.5 tok/s** | `< 0.6 GiB` (`O_DIRECT`) |

[<- Back to Main README](../README.md)
