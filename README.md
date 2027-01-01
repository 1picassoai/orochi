<div align="center">
  <p>
    <strong>English</strong> &middot;
    <a href="./README_zh.md">中文</a> &middot;
    <a href="./README_ja.md">日本語</a>
  </p>

  <h1>OROCHI 大蛇</h1>

  <p>
    <strong>Pure C++17 · Vulkan 1.2 + Metal 4 + Pure CPU Sparse-MoE · Single Binary Inference Engine</strong>
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="License" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.4.2"><img src="https://img.shields.io/badge/Release-v0.4.2-FF6B00.svg" alt="Release v0.4.2" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2"><img src="https://img.shields.io/badge/Wiki-Architecture-1B1916.svg" alt="Wiki" /></a>
  </p>
</div>

---

## Native Anthropic `/v1/messages` API (Claude Code Drop-In)

Connect **Claude Code** directly to local or private-endpoint OROCHI models via native `POST /v1/messages`, `POST /v1/messages/count_tokens`, tool calling, and streaming SSE across **Metal 4**, **Vulkan 1.2**, and **Pure CPU Sparse-MoE**:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=orochi
claude --model orochi
```

---

## Frontier Model Matrix (`v0.4.2` · Verified Architectures)

| Model Family | Parameters | Native Backend & Architecture | Verified Footprint & Capabilities |
| :--- | :---: | :--- | :--- |
| **Kimi-K2 / K2.5** | **`1,026B` (`1T`)** | Pure C++17 · Vulkan 1.2 + AVX-512 (`deepseek2`) | **`6.7 GiB`** dense weights + 4K KV on 1 GPU · tiered MoE expert routing |
| **Muse-Spark-Open** | **`816B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`muse-spark`) | **Latent-MoE** (256E top-8, 8192->4096) · **1M ctx** Hybrid SWA/NoPE (`1.37 GiB` hybrid KV) |
| **DeepSeek-V4.1-Flash** | **`763B`** | Pure C++17 · Vulkan 1.2 + AVX-512 + DSpark | Native tiered MoE + DSpark speculative drafter + hardened quant pipeline |
| **GLM-5** | **`744B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`glm-dsa`) | Native Lightning Indexer (`glm-dsa`) + fused Vulkan IQ compute shaders |
| **DeepSeek-R1 / V3** | **`671B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`deepseek2`) | Native MLA + shared/routed MoE inference across `IQ3_XXS`/`IQ3_S`/`IQ4_XS` & K-quants |
| **Qwen3.5-397B-A17B** | **`397B`** | Pure C++17 · Vulkan 1.2 + AVX-512 | Native tiered MoE with OpenAI & Anthropic `/v1/messages` APIs |
| **GLM-5.3-Flash** | **`321B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`glm5-next`) | **mHC-4 + KDA + NoPE-MLA** (34 KDA + 11 NoPE-MLA/DSA layers, 288E top-8 + shared) |
| **Qwen3.8-Flash-Next** | **`180B`** | Pure C++17 · Vulkan 1.2 (JIT 4-bit S4) | **`998,695` tok (1M ctx)** on 16 GB RTX 5080 · **`14.53 GiB`** VRAM · **152/164 (92.68%)** HumanEval |
| **GLM-4.5-Air** | **`106B` (`A12.8B`)** | Pure C++17 · **Pure CPU (`orochi-cpu`)** + AVX-512 (`glm4moe`) | **`0 GB VRAM`** (48-core Zen 5 EPYC) · `63.1 GiB` `UD-Q4_K_XL` + embedded Native MTP (`blk.46.nextn`) · **`25-30 tok/s`** |
| **Qwen3.6-35B-A3B** | **`35B` (`A3B`)** | Pure C++17 · **Pure CPU (`orochi-cpu`)** + AVX-512 (`qwen35moe`) | **`0 GB VRAM`** (consumer 32 GB desktop, `~21 GB` RAM) · Native MTP + Cruise Control · **`32-36 tok/s`** (**`32 tok/s`** @ 10K ctx) |

### Continuous Batching (`--slots 1..32`)

- **Apple M5 (Native Metal 4.0):** Multi-user continuous batching (`--slots 1..32`), **`6.35x`** throughput scaling / **`168.77 tok/s`** verified.
- **Pure CPU (`orochi-cpu`):** Lazy-allocated multi-slot continuous batching (`--slots 1..16`) with batched multi-user speculative drafting and per-session KV cache reuse (`22.2 tok/s` per user for 2 users = `42.4 tok/s` combined; `14.8 tok/s` per user for 3 users = `43.0 tok/s` combined on 106B `GLM-4.5-Air`, `0 GB VRAM`).

> **Built on OROX:** GPU backends share **[OROX](https://github.com/1picassoai/orox)**, an Apache-2.0 Pure C++17 micro-SDK (`~119 KB`) for Vulkan 1.2 & Apple Metal 4.

---

## Choose Your Platform

| Platform Family | Status | Headline Performance | Download | Full Guide |
| :--- | :---: | :--- | :--- | :--- |
| **Pure CPU (`orochi-cpu`)** *(x86_64 AVX2/AVX-512 & ARM64 · 0 GB VRAM)* | **Stable (`v0.4.2`)** | **106B `GLM-4.5-Air` (48-core Zen 5 EPYC, 0 GB VRAM):** **`25-30 tok/s`** (`63.1 GiB` `UD-Q4_K_XL`, `1.24x` embedded Native MTP `blk.46.nextn`, **144/164 (87.80%)** HumanEval) · **35B `Qwen3.6-35B-A3B` (Consumer 32 GB Desktop, `~21 GB` RAM, 0 GB VRAM):** **`32-36 tok/s`** (**`32 tok/s`** @ 10,000 tok) · Cruise Control (`--cruise`) · Opt-in Verifier (`--compile true|false`, `Compile: Off` by default) · Auto-Tuner (`--auto-tune`) | `make orochi-cpu` | [`CPU Architecture Wiki ->`](./docs/CPU_WIKI.md) · [`ARCHITECTURE.md ->`](./ARCHITECTURE.md) |
| **Linux & Windows** *(NVIDIA / AMD · Pure Vulkan 1.2)* | **Stable** | **180B `Qwen3.8-Flash-Next` (JIT 4-bit S4) on 16 GB RTX 5080:** **1M Context (`998,695` tok · `1.107s` cold SSD `.orokv` restore · `14.53 GiB` VRAM)** · **152/164 (92.68%) HumanEval** · **30-34 tok/s** decode (32K) / **18.6-23.8 tok/s** up to 997K · 30B Dense: **27-29 tok/s** on 8 GB · **60.9 tok/s** on 16 GB | [`Linux x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.7/orochi-v0.3.7-linux-x86_64) · [`Windows x64`](https://github.com/1picassoai/orochi/releases/download/v0.3.7/orochi-v0.3.7-windows-x64.exe) | [Linux & Windows Guide ->](./docs/VULKAN.md) |
| **macOS Apple Silicon** *(M1-M5 · Native Metal 4.0)* | **Stable** | 30B Dense on base 16 GB M5: **156/164 (95.12%) HumanEval** · **22-32 tok/s** (1K-3K, 44-61 multi-turn) · **15-22 tok/s** (7K-10K) · **`168.77 tok/s`** batched (`6.35x`, `--slots 1..32`) · dynamic 262K KV | [`macOS .dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.7/OROCHI-v0.3.7-macos-arm64.dmg) · [`Single Binary`](https://github.com/1picassoai/orochi/releases/download/v0.3.7/orochi-v0.3.7-macos-arm64) | [Apple Silicon Guide ->](./docs/APPLE_SILICON.md) |

---

## OROCHI-CPU (`v0.4.2` · Pure CPU Sparse-MoE · `0 GB VRAM`)

Zero-Vulkan, zero-Metal, pure C++17 (`-Wall -Wextra -Werror -fno-rtti`) Sparse-MoE inference engine and continuous-batching server built around a strict **33-node acyclic DAG** ([`ARCHITECTURE.md`](./ARCHITECTURE.md)), gated by `make check-arch` and unit tests:

- **Universal Speculative Head (`UniversalSpecHeadDrafter`):** Single 1-layer Transformer `ISpecDrafter` unifying **embedded Native MTP** (`GLM-4.5-Air 106B` `blk.46.nextn`, **`1.24x`** net speedup with bit-exact greedy parity), **1-tap Native MTP** (`Qwen3.6-35B-A3B`), and **3-tap EAGLE-3** (`Gemma-4-26B-A4B`) driven purely by GGUF metadata (zero model-name branches).
- **Cruise Control O(1) Bounded KV Attention (`--cruise`, default ON > 8,192 tokens):** Keeps Attention Sinks + exact recent 4,096 tokens + **Top-24** relevant older pages (using per-dimension min/max key bounds) so decode speed stays flat at long contexts. This is approximate long-context attention (on 35K needle recall, 3/4 fields matched verbatim and 6/8 checksum chars matched); pass `--no-cruise` when you need exact attention over every older token.
- **Opt-In Local Code Verifier (`--compile true|false` / `--verify true|false`, Web UI `Compile: Off` by default):** Disabled by default so the engine never executes generated code unless you explicitly opt in. Runs in a temporary directory with a timeout (not a full OS container or seccomp sandbox). See [`docs/CPU_WIKI.md`](./docs/CPU_WIKI.md) for trade-offs and safety notes.
- **Startup Hardware Auto-Tuner & Cgroup Profiler (`--auto-tune`):** Measures DDR5 memory bandwidth, barrier overhead, and container cgroup CPU quotas at startup to select worker threads automatically.
- **Cross-Platform `MemoryPreflightGuard`:** Checks available RAM before mapping model weights and warns upfront if headroom is tight.

### Two Verified CPU Setups (`0 GB VRAM`)

| Setup | Model & Speculative Head | Verified Hardware | Memory Footprint | Measured Decode Speed |
| :--- | :--- | :--- | :---: | :---: |
| **106B Pure CPU** | **`GLM-4.5-Air 106B-A12.8B`** + embedded Native MTP (`blk.46.nextn`, `UD-Q4_K_XL`) | **48-core Zen 5 AMD EPYC 9655** (`0 GB VRAM`) | **`63.1 GiB`** RAM | **`25-30 tok/s`** |
| **Consumer 32 GB Desktop** | **`Qwen3.6-35B-A3B`** + 1-tap Native MTP (`--cruise` ON) | **Retail ASRock X870 · AMD Ryzen 9 9950X** (pinned to **12 cores**, dual-channel **DDR5-6000**, `0 GB VRAM`) | **`~21 GB`** RAM | **`32-36 tok/s`** (**`32 tok/s`** sustained at **10,000 tokens**) |

---

## 180B LLM on Single 16 GB RTX 5080 (`Qwen3.8-Flash-Next` · JIT 4-bit S4 · Pure Vulkan 1.2)

Measured on official raw BF16 `Qwen/Qwen3.8-Flash-Next` quantized on-the-fly via Native JIT 4-bit S4 (Pure C++17, Vulkan 1.2 Wave32 Subgroup Split-K FlashAttention-2 QSA, Split 4.5-bit Group-64 S4 KV + AVX2 INT8 Sparse QSA Indexer):

| Metric | Measured Result | Notes |
| :--- | :---: | :--- |
| **1M Context Live Run (33 turns)** | **`998,695` tok · `18.6-23.8 tok/s`** | **`19.01 tok/s`** decode @ `997K` · **`70.3-116.1 tok/s`** delta prefill · **`14.53 GiB`** (`14,877 / 16,303 MiB`) flat VRAM · 100% prefix reuse ([1M Live Receipts](./docs/benchmarks/1m_proof/1m_github_receipts.md)) |
| **Cold NVMe `.orokv` Vault Restore** | **`1.107s`** (`998,631` tok / `6.910 GiB`) | Saves in **`3.689s`** (`65K` / `568 MiB`: `0.35s` save, `0.18s` restore) · 100% prefix-cache hit & verbatim `~5K` + `~900K` needle recall after full GPU wipe |
| **Official HumanEval (164/164, pass@1)** | **152 / 164 (92.68%)** | Pass@1, `temp=0.0`, Think OFF, single attempt ([JSON](./docs/benchmarks/qwen38_flash_next_180b_rtx5080_vulkan_humaneval_164.json) · [CSV](./docs/benchmarks/qwen38_flash_next_180b_rtx5080_vulkan_humaneval_164.csv)) |
| **Decode Speed (32K · 164-task avg / peak)** | **30.70 / 34.35 tok/s** | Across 40,240 generated tokens (`33.13 tok/s` sustained over 6,187-tok Rust crate) |
| **Prefill Speed (B=128 delta / warm KV hit)** | **70.3-116.1 / 542.5 tok/s** | Coalesced 128B warp-load GEMM + AVX2 4-token CPU experts + prefix cache reuse |
| **Active VRAM (`nvidia-smi`)** | **14.53 GiB** (`14,877 / 16,303 MiB`) | Flat across 1M context (`6.75 GiB` Split S4 KV + hot S4 GPU experts) on consumer 16 GB GPU |

---

## Apple Silicon Context vs. Speed (Base 16 GB M5 · 30B Dense)

Measured on `Muse-Glimmer-1.5 30B Dense` (`11.17 GiB` unified memory, strict Q3+/Q4, bit-exact dense output). On 16 GB Macs, close heavy background apps (VMs, large IDEs, dozens of browser tabs) for smooth 30B runs; 24 GB+ Macs multitask freely.

| Context Length | Measured Speed | Notes |
| :--- | :---: | :--- |
| **1K - 3K tokens** (fresh) | **22 - 32 tok/s** | Single-file coding & generation |
| **1K - 3K tokens** (multi-turn) | **44 - 61 tok/s** | Cached KV prefix (`< 1s` TTFT) |
| **7K - 10K tokens** | **15 - 22 tok/s** | Large specs & coding agents (`83-89 tok/s` prefill) |
| **18K - 31K tokens** | **12 - 15 tok/s** | Deep sessions (`14.87 tok/s` sustained to `23.6K` ctx) |
| **Multi-User Batched (`--slots 1..32`)** | **`168.77 tok/s` (`6.35x`)** | True continuous batching on Apple M5 Metal 4 |
| **HumanEval (164/164, pass@1)** | **156/164 (95.12%)** | Pass@1, `temp=0`, Think OFF, Compiler OFF ([JSON](./docs/benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.json) · [CSV](./docs/benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.csv)) |

---

## Quick Start

**Build from Source (Pure C++17 · Vulkan 1.2 on Linux / Native Metal 4 on macOS):**
```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi --version
```

**Pure CPU Sparse-MoE (`orochi-cpu` · 0 GB VRAM · Auto-Tuner + Cruise Control):**
```bash
make orochi-cpu && make check-arch && make test-cpu
# 106B Pure CPU (embedded Native MTP blk.46.nextn, auto-tuned workers; add --compile true to opt into local code checks):
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080
# Consumer 32 GB Desktop (Qwen3.6-35B-A3B + Native MTP head):
./build/orochi-cpu serve ./Qwen3.6-35B-A3B.gguf --draft ./qwen36_mtp.gguf --auto-tune --cruise --slots 4 --port 8080
```

**Linux / Windows: 180B `Qwen3.8-Flash-Next` (1M Context + `.orokv` Vault on 16 GB VRAM · Pure Vulkan 1.2):**
```bash
./build/orochi serve ./qwen38_flash_next --ctx 1048576 --kv-vault session.orokv --threads 16 --port 8080
```

**Linux / Windows: Frontier Tiered MoE (`Muse-Spark-Open 816B` / `GLM-5.3-Flash 321B` / `Kimi-K2 1T`):**
```bash
./build/orochi serve ./Muse-Spark-Open-816B-A42B-GGUF --ctx 16384 --port 8080
./build/orochi serve ./GLM-5.3-Flash-GGUF --ctx 32768 --port 8080
```

**macOS (Apple Silicon · Native Metal 4.0):**
```bash
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --draft ./Muse-Glimmer-1.5-30B-assistant --hot 0 --warm 3 --cascade 100 --port 8085
```

Built-in **Web Chat UI**, **OpenAI (`/v1/chat/completions`)**, **Ollama (`/api/*`)**, and **Anthropic (`/v1/messages`, `/v1/messages/count_tokens`, Claude Code / OpenCode)** APIs are included in the single binary.

---

## License

Apache License 2.0. See [LICENSE](./LICENSE).
