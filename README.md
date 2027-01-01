<div align="center">
  <p>
    <strong>English</strong> &middot;
    <a href="./README_zh.md">中文</a> &middot;
    <a href="./README_ja.md">日本語</a>
  </p>

  <h1>OROCHI 大蛇</h1>

  <h2><strong>AI FOR EVERYONE.</strong></h2>

  <p>
    <strong>Now supporting CPU-only configs (0 GB VRAM): 106B models at 25-30 tok/s solo and 22 tok/s x2 users, zero GPU required.</strong><br />
    Pure C++17 single binary &middot; Pure CPU (AVX-512 / AVX2 / NEON) &middot; Vulkan 1.2 (Linux / Windows) &middot; Metal 4 (Apple Silicon)
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="License" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.4.2"><img src="https://img.shields.io/badge/Release-v0.4.2-FF6B00.svg" alt="Release v0.4.2" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM"><img src="https://img.shields.io/badge/Wiki-CPU%20Architecture-1B1916.svg" alt="CPU Wiki" /></a>
  </p>
</div>

---

OROCHI is a standalone Pure C++17 inference engine and server with zero Python runtime dependencies. It ships with OpenAI (`/v1/chat/completions`), Anthropic (`/v1/messages`, Claude Code drop-in), Ollama (`/api/*`), and a built-in Web UI in one binary.

**Architecture Walkthrough (78s):** [How We Run 106B GLM-4.5-Air on Pure CPU (0 GB VRAM)](https://youtu.be/BZdxq26chaM)

## Quick Start

### 1. Pure CPU (`orochi-cpu`, 0 GB VRAM)

Requires only a C++17 compiler (`g++` or `clang++`) and `make`:

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make orochi-cpu && make test-cpu

# 106B GLM-4.5-Air (uses embedded MTP head automatically)
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080

# 35B Qwen3.6-35B-A3B on a 32 GB desktop CPU
./build/orochi-cpu serve ./Qwen3.6-35B-A3B.gguf --draft ./qwen36_mtp.gguf --auto-tune --cruise --slots 4 --port 8080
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
| **GLM-4.5-Air (106B)** | Pure CPU (`0 GB VRAM`, 48-core Zen 5 EPYC) | `63.1 GiB` RAM | **25 - 30 tok/s** solo<br />**22 tok/s x2** (`42.4` total) | 144/164 (87.8%) HumanEval · embedded MTP (`1.24x`) · 3 users: `14.8 tok/s` each (`43.0` total) |
| **Qwen3.6-35B-A3B (35B)** | Pure CPU (`0 GB VRAM`, Ryzen 9950X, 32 GB) | `~21 GB` RAM | **32 - 36 tok/s** | `32 tok/s` sustained at 10K ctx · native MTP + Cruise Control |
| **Qwen3.8-Flash-Next (180B)** | Vulkan 1.2 (`16 GB` RTX 5080) | `14.53 GiB` VRAM | **30 - 34 tok/s** | 152/164 (92.7%) HumanEval · `19 tok/s` at 1M ctx (`1.1s` SSD `.orokv` restore) |
| **Muse-Glimmer-1.5 (30B)** | Metal 4 (`16 GB` Apple M5) | `11.17 GiB` | **22 - 32 tok/s** | 156/164 (95.1%) HumanEval · `168.8 tok/s` batched (`--slots 1..32`) |

Also supported across the Vulkan 1.2 and CPU backends: DeepSeek-R1/V3 (671B), DeepSeek-V4.1-Flash (763B), Kimi-K2 (1T), Muse-Spark-Open (816B), GLM-5 (744B), GLM-5.3-Flash (321B), Qwen3.5 (397B), and Gemma 4 (26B/E2B/E4B). Full breakdown in the [Models Support Wiki](https://github.com/1picassoai/orochi/wiki/Models-Support).

---

## Deep Dives & Documentation

- **[Pure CPU Architecture & Multi-User Benchmarks (Wiki)](https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM)** (`docs/CPU_WIKI.md`): full solo, 2-user, 3-user, 4-user, Cruise Control, MTP parity, and opt-in `--compile` safety notes.
- **[Community Field Reports](https://github.com/1picassoai/orochi/wiki/Community-Field-Reports)**: independent user benchmarks, bug reports, and fix receipts across consumer 8 GB laptops and desktops.
- **[Linux & Windows Vulkan 1.2 Guide](./docs/VULKAN.md)**: 180B 1M-context `.orokv` vault, 30B dense on 8 GB VRAM, and prebuilt binaries.
- **[macOS Apple Silicon Guide](./docs/APPLE_SILICON.md)**: Metal 4 native engine and continuous batching.
- **[Engine Architecture Contract](./ARCHITECTURE.md)**: 33-node acyclic DAG, universal drafter interface, and `make check-arch` rules.

---

## Support Hardware & Testing

OROCHI is free and Apache-2.0. If it saves you GPU or cloud spend and you would like to help fund real CPU and GPU test servers for benchmarking new open-weight models: [Support on Ko-fi](https://ko-fi.com/picassoai).

## License

Apache License 2.0. See [LICENSE](./LICENSE).
