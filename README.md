<div align="center">
  <p>
    <strong>English</strong> &middot;
    <a href="./README_zh.md">中文</a> &middot;
    <a href="./README_ja.md">日本語</a>
  </p>

  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-icon.png" alt="OROCHI" width="112" height="112" />
  </a>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p>
    <a href="https://github.com/1picassoai/orochi#top"><img src="https://img.shields.io/badge/%E2%98%85%20IF%20YOU%20USE%20OROCHI%2C%20SHOW%20US%20SOME%20LOVE%20BY%20DROPPING%20A%20STAR%20ON%20GITHUB%20%E2%86%97-FF6B00?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Star OROCHI on GitHub" height="46" /></a>
  </p>

  <p><strong>Run Meta Muse-Glimmer-1.5 (30B, Apache-2.0) at 19.1 tok/s and Qwen3.5-35B-A3B at 38 tok/s on a single 8 GB GPU — 262K context via KV-Vault, Windows &amp; Linux, 0% CUDA, 0% Python.</strong></p>

  <p>
    Open-source (<strong>AGPL-3.0 + Commercial</strong>) single <strong>&lt;1 MB</strong> Pure C++17 + Vulkan 1.2 engine for NVIDIA, AMD, and Intel GPUs. Point it at any existing quantized <code>.gguf</code> (<code>Q4_K_M</code>, <code>Q5_K</code>, <code>Q6_K</code>, <code>Q8_0</code>, etc.) or Hugging Face <code>.safetensors</code> repo and connect Cursor, Cline, Roo Code, Aider, or Open WebUI directly via <code>/v1/chat/completions</code>.
  </p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases/latest"><img src="https://img.shields.io/badge/Download%20v0.2.3-Windows%20%26%20Linux%20x86__64-FF6B00?style=for-the-badge&amp;labelColor=1B1916" alt="Download v0.2.3" /></a>
    <a href="#build-from-source-in-10-seconds"><img src="https://img.shields.io/badge/Open%20Source-AGPL--3.0%20%2B%20Commercial-215440?style=for-the-badge&amp;labelColor=1B1916" alt="Open Source AGPL-3.0" /></a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Meta%20Muse--Glimmer--1.5%2030B-19.1%20tok%2Fs%20on%208GB%20%7C%20262K%20ctx-B8351A?style=flat-square" alt="Muse-Glimmer-1.5 30B on 8GB" />
    <img src="https://img.shields.io/badge/Qwen3.5%2035B%20MoE%208GB-38.1%20tok%2Fs%20%7C%20262K%20ctx-215440?style=flat-square" alt="35B MoE GGUF 8GB" />
    <img src="https://img.shields.io/badge/KV--Vault-25--38%20MB%20Hot%20VRAM%20%7C%2099.5%25%20Hit-215440?style=flat-square" alt="KV-Vault" />
    <a href="./SECURITY.md"><img src="https://img.shields.io/badge/VirusTotal-Verified%20Clean-215440?style=flat-square" alt="VirusTotal Clean" /></a>
  </p>

  <p>
    <a href="#quick-start-bring-your-own-gguf"><strong>Quick Start (.gguf)</strong></a> &middot;
    <a href="#build-from-source-in-10-seconds"><strong>Build from Source</strong></a> &middot;
    <a href="#plug-into-cursor-cline-aider--open-webui-in-30-seconds"><strong>IDE Setup</strong></a> &middot;
    <a href="#autonomous-dev--qa-coding-studio-open-source"><strong>DEV ↔ QA Studio</strong></a> &middot;
    <a href="#verified-benchmarks-everyday-8-gb16-gb-gpus"><strong>Benchmarks</strong></a> &middot;
    <a href="./SECURITY.md"><strong>Security &amp; SHA256</strong></a> &middot;
    <a href="https://orochi.juvina.ai">Website</a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi_muse_glimmer_poster.jpg" alt="OROCHI v0.2.3 — Run Meta Muse-Glimmer-1.5 (30B) at 19.1 tok/s on an 8 GB RTX 3070 with 262K Context (Windows &amp; Linux)" width="100%" />
  </a>
</div>

---

## Why Developers Switch to OROCHI

Running a real 30B–35B coding agent on an everyday **8 GB GPU** usually means either hitting "No Windows support / 24 GB VRAM + CUDA 13.2 required" or watching PCIe spill crawl at 2–4 tok/s as context grows. **OROCHI fixes all three bottlenecks in one open-source C++17 + Vulkan 1.2 binary:**

- **Day-0 Meta `Muse-Glimmer-1.5-30B` Support (NEW in v0.2.3):** Meta's official `muse-inference` runtime has no Windows support and wants 18–24 GB VRAM + CUDA 13.2. OROCHI loads Meta's official Apache-2.0 **`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.69 GB)** straight off disk on a single **8 GB GPU (Windows & Linux)** at **`19.08 tok/s`** in **`7.49 GiB` VRAM** with **`262K` context** (`38.4 MiB` hot VRAM).
- **Native Quantized `.gguf` Support (Zero Redownloads):** Point `orochi run ./model.gguf` straight at your existing Ollama / LM Studio `.gguf` (`Qwen3.5-35B-A3B-Q4_K_M.gguf`, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, etc.) — auto-probes config + embedded tokenizer directly from the file, JIT-repacks into Vulkan 4-bit S4 slabs, and caches locally for fast restarts.
- **Dual-Brain GPU + AVX2 RAM Engine (`ByteSlab` Low-RAM Repack):** Dynamically packs maximum hot layers/experts onto your exact VRAM (`7.49–7.57 GiB` on an 8 GB RTX 3070) while overlapping cold weights across AVX2 CPU cores inside 32 GB RAM.
- **262K Context via Tiered KV-Vault + 99.5% Prefix Caching:** Holds **262,144 tokens** using only **`25–38 MB`** of hot VRAM + lossless 4-bit CPU vault with exact AVX2 recall (`1.08–1.2s` warm TTFT).
- **100% Open Source & Auditable:** Full C++17 + GLSL Vulkan 1.2 compute shaders right in [`src/`](./src/) and [`shaders/`](./shaders/) — **0% CUDA, 0% Python, 0% PyTorch**. Always free for indie devs, researchers, and open-source under **AGPL-3.0** ([Commercial licensing](./COMMERCIAL_LICENSE.md) available for closed-source teams).

---

## Quick Start (Bring Your Own `.gguf`)

### Option 1: Prebuilt Binaries (Windows & Linux `x86_64`)
- **Releases:** [Download `v0.2.3` Windows `.zip` & Linux `.tar.gz`](https://github.com/1picassoai/orochi/releases/latest)
- **Checksums & VirusTotal:** [SECURITY.md](./SECURITY.md)

### Option 2: Build from Source in 10 Seconds
Only standard `g++` (C++17), `libvulkan-dev`, and `glslangValidator` required:
```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi probe
```

### Run Meta `Muse-Glimmer-1.5-30B` or `Qwen3.5-35B-A3B` on an 8 GB GPU
```bash
# Meta Muse-Glimmer-1.5-30B (Apache-2.0 · 76.0% SWE-bench Verified · 19.1 tok/s on 8 GB RTX 3070):
./build/orochi run /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ctx 262144 --port 8080

# Qwen3.5-35B-A3B (38 tok/s on 8 GB RTX 3070 · 262K ctx):
./build/orochi run /path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf --ctx 262144 --port 8080

# Or stream straight from Hugging Face safetensors (Day-0, no GGUF wait):
./build/orochi run Qwen/Qwen3.5-35B-A3B --ctx 262144 --port 8080
```

---

## Verified Benchmarks (Everyday 8 GB–16 GB GPUs)

Every number below is measured live on single consumer GPUs (**0% CUDA, 0% Python, 0% speculative drafts**):

| Model & Format | GPU | Memory Footprint | Context & KV | Verified Real Speed | Quality / Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Meta `Muse-Glimmer-1.5-30B` (`INT4-Q4_K.gguf`, 15.69 GB)**<br />*(30B Full Dense · Apache-2.0 · Day-0 `v0.2.3`)* | **RTX 3070 8 GB**<br />*(32 GB RAM)* | **`7.49 / 8.00 GiB` VRAM**<br />52/52 GPU layers | **`262,144` ctx (KV-Vault)**<br />`38.4 MiB` hot VRAM · `1.08s` warm | **`19.08 tok/s`**<br />*(`52.4 ms/tok` · `13.7s` cache load)* | **76.0% SWE-bench Verified** · 4.8K flushed needle &amp; live code PASS |
| **Qwen3.5-35B-A3B (`Q4_K_M.gguf`, 22 GB)**<br />*(35B MoE · 3B Active · Native GGUF JIT)* | **RTX 3070 8 GB**<br />*(Ryzen 5 5600X)* | **`7.57 / 8.00 GiB` VRAM**<br />`8.76 GiB` RAM | **`262,144` ctx (KV-Vault)**<br />`25.4 MB` hot VRAM · `99.5%` hit | **`37.7–38.1 tok/s`**<br />*(`36.1 tok/s` post-flush · `1.2s` warm TTFT)* | Full 4-bit S4 (`0%` 2-bit) · **9/9** regression &amp; KV-Vault PASS |
| **Qwen/Qwen3.5-35B-A3B (BF16 `.safetensors`)**<br />*(35B MoE · 3B Active)* | **RTX 3070 8 GB** | **`7.38 / 8.00 GiB` VRAM** | `65,536` ctx | **`21.35 tok/s` avg**<br />*(`31.15 tok/s` peak)* | **`90.85%`** (`149/164` HumanEval) · [CSV](./docs/benchmarks/moe_humaneval_164.csv) |
| **Qwen/Qwen3.8-27B (BF16 `.safetensors`)**<br />*(27.8B Full Dense + KV-Vault v5)* | **RTX 3070 8 GB** | **`7.59 / 8.00 GiB` VRAM** | **`100K` ctx** via **KV-Vault**<br />*(81 MiB hot VRAM + CPU vault)* | **`15.1–16.8 tok/s`**<br />*(flat across 5 KV flushes)* | **`78.05%`** (`128/164` HumanEval) · [CSV](./docs/benchmarks/qwen38_27b_humaneval_164.csv) |
| **google/gemma-4-31B-it (BF16 `.safetensors`)**<br />*(31B Full Dense)* | **RTX A4000 16 GB** | **`15.15 / 16 GB` VRAM**<br />*(`0.00 GiB` RAM)* | `32,768` ctx | **`18.37 tok/s` avg**<br />*(`19.31` peak)* | **`96.34%`** (`158/164` HumanEval) · [CSV](./docs/benchmarks/gemma4_31b_humaneval_164.csv) |

> Full raw CSV/JSON benchmark ledgers live in [`/docs/benchmarks`](./docs/benchmarks/) and at **[orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)**.

---

## Plug Into Cursor, Cline, Aider & Open WebUI in 30 Seconds

Once `orochi run ... --port 8080` is running, connect any OpenAI-compatible coding tool directly:

| Tool | Settings |
| :--- | :--- |
| **Cline / Roo Code (VS Code)** | API Provider: `OpenAI Compatible` · Base URL: `http://127.0.0.1:8080/v1` · API Key: `orochi` · Model: `orochi` |
| **Aider** | `OPENAI_API_BASE=http://127.0.0.1:8080/v1 OPENAI_API_KEY=orochi aider --model openai/orochi` |
| **Open WebUI** | Connections → OpenAI API URL: `http://127.0.0.1:8080/v1` · Key: `orochi` |
| **Cursor / Continue.dev** | Custom OpenAI Base URL: `http://127.0.0.1:8080/v1` · Model ID: `orochi` |

---

## Autonomous DEV ↔ QA Coding Studio (Open Source)

Included under **[`examples/agent-loop/`](./examples/agent-loop/)** — a zero-dependency local web UI where a **DEV** agent writes code, a **QA** agent compiles & runs real tests (`tsc && jest` / `unittest`), and failures automatically bounce back to DEV with **98–99% KV prefix caching**:

```bash
python3 examples/agent-loop/orochi_studio.py --orochi-url http://127.0.0.1:8080 --port 8081
# Open http://127.0.0.1:8081 — live tok/s, TTFT, prefix cache %, test runner, and 1-click Copy Code
```

---

## Modular Architecture

```text
src/
├── main.cpp                    # Single-binary CLI entrypoint (probe / run / decide)
├── gguf_jit.hpp                # Native quantized GGUF v2/v3 parser, embedded BPE & S4 JIT repacker
├── safetensors_jit.hpp         # 1-shard streaming BF16 safetensors JIT + local .cache
├── model_config.hpp            # Auto-probing architecture config (Dense, MoE, DeltaNet hybrid)
├── bpe_tokenizer.hpp           # Zero-dependency C++17 BPE tokenizer
├── vk_dense_engine.hpp         # Modular Vulkan 1.2 + Dual-Brain inference engine
├── engine/
│   ├── vk_context.inc          # Vulkan 1.2 init, hardware bandwidth probe, VRAM allocators
│   ├── engine_loader.inc       # Auto VRAM/RAM split planner, hot-expert & KV-Vault setup
│   ├── kv_vault.hpp / ops.inc  # 3-tier KV-Vault (Hot VRAM + lossless 4-bit CPU vault + AVX2 recall)
│   ├── forward_step.inc        # Single-token decode + overlapped GPU/CPU MoE
│   ├── forward_batch.inc       # Batched prefill (B=16) with AVX2 multi-core MoE router
│   ├── cpu_mlp_runners.inc     # AVX2 / AVX-512 cold expert & split-neuron kernels
│   ├── adaptive_recycle.inc    # Dynamic hot-expert GPU promotion
│   └── lm_sampler.inc          # Two-stage LM head & sampler
└── server/
    ├── http_server.hpp         # OpenAI SSE /v1/chat/completions, prefix cache, web UI
    └── chat_format.hpp         # Multi-architecture chat templates
shaders/                        # 20 Pure GLSL Vulkan 1.2 compute shaders (compiled into binary)
```

---

## License & Support

- **Open Source:** [GNU AGPL-3.0](./LICENSE) — **100% free forever** for indie developers, researchers, and open-source projects.
- **Commercial & Enterprise:** [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) — for closed-source commercial embedding, OEM bundling, or managed SaaS hosting.
- **Issues & Community:** Drop your `orochi probe` output or feedback in **[GitHub Issues](https://github.com/1picassoai/orochi/issues)**.
- **Contact:** [vinn.joseph@Juvina.onmicrosoft.com](mailto:vinn.joseph@Juvina.onmicrosoft.com)
