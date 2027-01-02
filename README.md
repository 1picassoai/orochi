<div align="center">
  <p>
    <strong>English</strong> &middot;
    <a href="./README_de.md">Deutsch</a> &middot;
    <a href="./README_ja.md">日本語</a> &middot;
    <a href="./README_zh.md">中文</a>
  </p>

  <h1>OROCHI 大蛇</h1>

  <h2><strong>AI FOR EVERYONE.</strong></h2>

  <p>
    <strong>Pure CPU (0 GB VRAM): Qwen4-35B-A3B at 35-40 tok/s on a 12-core consumer desktop CPU (22 GiB RAM) and 106B GLM-4.5-Air at 25-30 tok/s, zero GPU required.</strong><br />
    Pure C++17 single binary &middot; Pure CPU (AVX-512 / AVX2 / NEON) &middot; Vulkan 1.2 (Linux / Windows) &middot; Metal 4 (Apple Silicon)
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="License" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.4.3"><img src="https://img.shields.io/badge/Release-v0.4.3-FF6B00.svg" alt="Release v0.4.3" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM"><img src="https://img.shields.io/badge/Wiki-CPU%20Architecture-1B1916.svg" alt="CPU Wiki" /></a>
  </p>
</div>

---

OROCHI is a standalone Pure C++17 inference engine and server with zero Python runtime dependencies. It ships with OpenAI (`/v1/chat/completions`), Anthropic (`/v1/messages`, Claude Code drop-in), Ollama (`/api/*`), and a built-in Web UI in one binary.

**Architecture Walkthrough (78s):** [How We Run 106B GLM-4.5-Air on Pure CPU (0 GB VRAM)](https://youtu.be/BZdxq26chaM)

## Quick Start

### 1. Pure CPU (`orochi-cpu`, 0 GB VRAM)

**Prebuilt `v0.4.3` Binaries (zero compile required):**
- **Linux (`x86_64`, AVX2 + runtime AVX-512 VNNI · `3.8 MB`):** [`orochi-cpu-linux-x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.4.3/orochi-cpu-linux-x86_64)
- **macOS (`arm64` Apple Silicon NEON+SDOT):** [`orochi-cpu-macos-arm64`](https://github.com/1picassoai/orochi/releases/download/v0.4.3/orochi-cpu-macos-arm64)

Or build from source (requires only a C++17 compiler `g++` or `clang++` and `make`):

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make orochi-cpu && make test-cpu

# Check if your hardware clears the >= 20 tok/s floor for any GGUF (<1s probe, zero weights loaded)
./build/orochi-cpu probe ./Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Qwen4-35B-A3B on Pure CPU (0 GB VRAM, auto-attaches sibling dflash*.gguf, 0 B RAM Engram)
./build/orochi-cpu serve ./Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --auto-tune --slots 4 --port 8080

# 106B GLM-4.5-Air (uses embedded MTP head automatically)
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080

# Drop-in GGUF support (Qwen2/3/3.5/3.6/4, GLM-4/4.5, Gemma 2/3/4, Llama, Mistral/Mixtral, Phi)
./build/orochi-cpu serve ./any-model.gguf --auto-tune --slots 4 --port 8080
```

### 2. GPU Backends (Vulkan 1.2 / Metal 4)

```bash
make -j$(nproc)
./build/orochi serve ./model.gguf --port 8080
```

### 3. Connect Claude Code (or any OpenAI client)

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=orochi
claude --model orochi
```

### 4. Need Help Installing?

Stuck with building, hardware setup, or running a model? [Open a GitHub issue](https://github.com/1picassoai/orochi/issues/new) and our team is happy to help straight away. We normally respond within 24 hours.

---

## Verified Speed Benchmarks

Every row below is measured end-to-end on real hardware with greedy (`temp = 0.0`) quality receipts:

| Model | Backend & Hardware | Memory | Verified Decode Speed | Quality & Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Qwen4-35B-A3B (35B)** | Pure CPU (`0 GB VRAM`, retail 12-core Ryzen 9 7900X, DDR5, AVX-512 VNNI) | `20.8 - 22.1 GiB` (`UD-Q4_K_M`)<br />`27.5 GiB` peak @ `1M` ctx (`0 B` swap) | **45.5 tok/s** (`Fable-5` Bank-CSV `8/8`)<br />**35.1 - 39.6 tok/s** (`UD-Q4_K_M`)<br />**28.3 -> 9.6 tok/s** (`256K -> 1M` ctx) | Auto DFlash2 (`3.2 - 5.4` tok/pass) · `246 - 260 tok/s` cold prefill · `288 ms` delta-cache Turn-2 · `10/10` needles across 5 stages (`2/2` at `1M`) · tight on 32 GB desktop at `1M` |
| **GLM-4.5-Air (106B)** | Pure CPU (`0 GB VRAM`, 48-core Zen 5 EPYC) | `63.1 GiB` RAM | **25 - 30 tok/s** solo<br />**22 tok/s x2** (`42.4` total) | 144/164 (87.8%) HumanEval · embedded MTP (`1.24x`) · 3 users: `14.8 tok/s` each (`43.0` total) |
| **Qwen3.6-35B-A3B (35B)** | Pure CPU (`0 GB VRAM`, Ryzen 9950X, 32 GB) | `~21 GB` RAM | **32 - 36 tok/s** | `32 tok/s` sustained at 10K ctx · native MTP + Cruise Control |
| **Qwen3.8-Flash-Next (180B)** | Vulkan 1.2 (`16 GB` RTX 5080) | `14.53 GiB` VRAM | **30 - 34 tok/s** | 152/164 (92.7%) HumanEval · `19 tok/s` at 1M ctx (`1.1s` SSD `.orokv` restore) |
| **Muse-Glimmer-1.5 (30B)** | Metal 4 (`16 GB` Apple M5) | `11.17 GiB` | **22 - 32 tok/s** | 156/164 (95.1%) HumanEval · `168.8 tok/s` batched (`--slots 1..32`) |

Also supported across the CPU and Vulkan 1.2 backends via capability-driven GGUF auto-detection: Llama 3/4, Mistral/Mixtral, Phi 3/4, DeepSeek-R1/V3 (671B), DeepSeek-V4.1-Flash (763B), Kimi-K2 (1T), Muse-Spark-Open (816B), GLM-5 (744B), GLM-5.3-Flash (321B), Qwen3.5 (397B), and Gemma 4 (26B/E2B/E4B). Full breakdown in the [Models Support Wiki](https://github.com/1picassoai/orochi/wiki/Models-Support).

---

## Deep Dives & Documentation

- **[Usable AI for Everyone: 8/8 Bank-CSV at 45.5 tok/s & 1,000,049 Tokens on Pure CPU](./docs/USABLE_AI_1M_PURE_CPU.md)** ([Deutsch](./docs/USABLE_AI_1M_PURE_CPU_de.md) · [日本語](./docs/USABLE_AI_1M_PURE_CPU_ja.md)): full measured receipts, honest cold-1M TTFT & RAM tradeoffs, and `v0.4.3` kernel breakdown.
- **[Pure CPU Architecture & Multi-User Benchmarks (Wiki)](https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM)** (`docs/CPU_WIKI.md`): full solo, 2-user, 3-user, 4-user, Cruise Control, MTP parity, and opt-in `--compile` safety notes.
- **[Community Field Reports](https://github.com/1picassoai/orochi/wiki/Community-Field-Reports)**: independent user benchmarks, bug reports, and fix receipts across consumer 8 GB laptops and desktops.
- **[Linux & Windows Vulkan 1.2 Guide](./docs/VULKAN.md)**: 180B 1M-context `.orokv` vault, 30B dense on 8 GB VRAM, and prebuilt binaries.
- **[macOS Apple Silicon Guide](./docs/APPLE_SILICON.md)**: Metal 4 native engine and continuous batching.
- **[Engine Architecture Contract](./ARCHITECTURE.md)**: 38-node acyclic DAG, Hardware-Model Bridge Probe, universal drafter interface (`ISpecDrafter`), and `make check-arch` rules.

---

## Support Hardware & Testing

OROCHI is free and Apache-2.0. If it saves you GPU or cloud spend and you would like to help fund real CPU and GPU test servers for benchmarking new open-weight models: [Support on Ko-fi](https://ko-fi.com/picassoai).

## License

Apache License 2.0. See [LICENSE](./LICENSE).
