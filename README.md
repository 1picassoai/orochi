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

  <p><strong>Run 55 GB+ Full Dense &amp; 72 GB MoE frontier models on a single 8 GB GPU — Pure C++17 + Vulkan 1.2 (0% CUDA, 0% Python, 0% PyTorch).</strong></p>

  <p>
    A single <strong>958 KB</strong> native binary (<code>393 KB</code> <code>.tar.gz</code>) with built-in GPU probing, on-the-fly streaming packing from standard Hugging Face <code>.safetensors</code>, Dual-Brain GPU + Host RAM execution, OpenAI-compatible <code>/v1/chat/completions</code>, and native calibrated agentic decision routing (<code>POST /v1/decisions</code>).
  </p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases"><img src="https://img.shields.io/badge/release-v0.2.1%20Windows%20%26%20Linux%20x86__64-215440?style=flat-square" alt="Release v0.2.1" /></a>
    <a href="https://www.virustotal.com/gui/file/18a5091128dd28cb81f423f7460b5cd204daa07fa258857a08c57f5fef82248b"><img src="https://img.shields.io/badge/VirusTotal%20Linux-0%2F61%20Clean-215440?style=flat-square" alt="VirusTotal Linux 0/61 Clean" /></a>
    <a href="https://www.virustotal.com/gui/file/b46bb75d48c8de085f10fadc464e90da1846783c4f58cb2db87ebdec8ccc8d45"><img src="https://img.shields.io/badge/VirusTotal%20Win%20ZIP-0%2F67%20Clean-215440?style=flat-square" alt="VirusTotal Windows ZIP 0/67 Clean" /></a>
    <img src="https://img.shields.io/badge/runtime-Pure%20Vulkan%201.2%20(0%25%20CUDA)-B8351A?style=flat-square" alt="Pure Vulkan 1.2" />
    <img src="https://img.shields.io/badge/27B%20Dense%208GB-16.77%20tok%2Fs%20%7C%2078.05%25%20HE-215440?style=flat-square" alt="27B Dense" />
    <img src="https://img.shields.io/badge/35B%20MoE%208GB-21.35%20tok%2Fs%20%7C%2090.85%25%20HE-B8351A?style=flat-square" alt="35B MoE" />
    <img src="https://img.shields.io/badge/Nemotron%20Decision%208B-3.92%20GB%20VRAM%20%7C%20397ms-215440?style=flat-square" alt="Nemotron 3.5 Decision 8B" />
  </p>

  <p>
    <a href="https://github.com/1picassoai/orochi/wiki/Models-Support"><img src="https://img.shields.io/badge/SUPPORTED%20MODELS%20WIKI-4B%E2%80%9332B%20Full%20Dense%20%26%20MoE%20Catalog%20%E2%86%92-FF6B00?style=for-the-badge&amp;labelColor=1B1916" alt="Supported Models Wiki" /></a>
  </p>

  <p>
    <a href="https://github.com/1picassoai/orochi/wiki/Models-Support"><strong>Models Support Wiki</strong></a> &middot;
    <a href="https://orochi.juvina.ai/models.html"><strong>Models Catalog</strong></a> &middot;
    <a href="./INSTALL.md"><strong>Install &amp; Quickstart</strong></a> &middot;
    <a href="https://orochi.juvina.ai/proof.html"><strong>Real Work Proof (&lt;think&gt; + Code)</strong></a> &middot;
    <a href="https://orochi.juvina.ai/benchmarks.html">164-Task HumanEval Audit</a> &middot;
    <a href="https://orochi.juvina.ai">Website</a> &middot;
    <a href="https://github.com/1picassoai/orochi/issues">Issues</a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-architecture.gif" alt="OROCHI — Bare-Metal Pure Vulkan 1.2 Engine" width="100%" />
  </a>
</div>

---

## Install & Run in 2 Commands (Windows & Linux `x86_64` · NVIDIA, AMD & Intel Vulkan 1.2)

OROCHI is **model-agnostic** — no custom model uploads required. Point it at any standard Hugging Face repo or local `.safetensors` folder:

**Windows (`x86_64` PowerShell — zero DLLs, zero CUDA, zero Python):**
```powershell
# 1. Install orochi.exe (764 KB zip · native Vulkan 1.2 via vulkan-1.dll)
irm https://orochi.juvina.ai/install.ps1 | iex

# 2. Probe your GPU & run 55.6 GB Full Dense, 71.9 GB MoE, or Day-0 Nemotron Decision 8B:
orochi probe
orochi run Qwen/Qwen3.8-27B --port 8080
```

**Linux (`x86_64`):**
```bash
# 1. Install the single 958 KB OROCHI binary (393 KB .tar.gz · 0% CUDA · 0% Python)
curl -fsSL https://orochi.juvina.ai/install.sh | sh

# 2. Run 55.6 GB Full Dense, 71.9 GB MoE, or Day-0 NVIDIA Nemotron 3.5 Decision 8B on an 8 GB GPU:
orochi run Qwen/Qwen3.8-27B --port 8080
# or
orochi run Qwen/Qwen3.5-35B-A3B --port 8080
# or Day-0 NVIDIA Nemotron 3.5 Decision 8B (3.92 GB VRAM, 397 ms/decision, POST /v1/decisions):
orochi run nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --port 8080
```

**What happens automatically on the first run:**
1. **Hardware Probe (`orochi probe`)** — measures your GPU VRAM and real memory bandwidth in `0.2s`.
2. **Model Inspection (`config.json`)** — detects Dense vs. MoE architecture and fits the model to your hardware automatically.
3. **One-Time Streaming Pack** — streams 1 `.safetensors` shard at a time, saves a local `.oro` cache, and deletes the temporary shard.
4. **Starts Serving Immediately** — launches both the local **Web Chat UI** (`http://127.0.0.1:8080`) and **OpenAI-compatible API** (`/v1/chat/completions`).

Full setup instructions live in **[INSTALL.md](./INSTALL.md)**.

---

## Verify Safety Yourself (Zero Blind Trust)

Never run an unknown binary blindly. OROCHI's core runtime is distributed as a compiled binary to protect the underlying inference IP while keeping it **free for indie developers**. Every release is built to be verified independently before you run it:

- **100% Air-Gapped / Offline Testable:** `orochi probe` makes **zero network calls**. Run `orochi probe` or point `orochi run ./local-model-dir` inside **Windows Sandbox** or **`docker run --network=none`** with your internet completely unplugged.
- **Minimal 4-DLL Windows Import Table (`objdump -p orochi.exe`):** Imports **only** `KERNEL32.dll`, `msvcrt.dll`, `WS2_32.dll`, and `vulkan-1.dll` — zero admin elevation, zero registry writes, zero installer services, zero telemetry, zero background daemons.
- **Live Public VirusTotal Reports (`v0.2.1`):**
  - Linux binary `orochi`: **[0 / 61 Clean](https://www.virustotal.com/gui/file/18a5091128dd28cb81f423f7460b5cd204daa07fa258857a08c57f5fef82248b)** · Archive `.tar.gz`: **[0 / 60 Clean](https://www.virustotal.com/gui/file/22cfa5734496e072a897fa2002ddfcaa7a53f60fe00bd7aeab9035e074b29b24)**
  - Windows archive `.zip`: **[0 / 67 Clean](https://www.virustotal.com/gui/file/b46bb75d48c8de085f10fadc464e90da1846783c4f58cb2db87ebdec8ccc8d45)** · Unpacked `orochi.exe`: **[68 / 69 Clean](https://www.virustotal.com/gui/file/f6059f41e10bf2b72397f94d8a1cb5b7f879bb7be840b972385a065ef45f160c)** *(1/69 generic Microsoft `!ml` heuristic `Wacatac.B!ml` common on unsigned static MinGW-w64 binaries with embedded SPIR-V shaders — code-signing via Microsoft Azure Trusted Signing in progress)*.
- **Reproducible Checksums (`v0.2.1`):**
  - `orochi.exe` (`SHA256`): `f6059f41e10bf2b72397f94d8a1cb5b7f879bb7be840b972385a065ef45f160c`
  - `orochi-v0.2.1-windows-x86_64.zip` (`SHA256`): `b46bb75d48c8de085f10fadc464e90da1846783c4f58cb2db87ebdec8ccc8d45`
  - `orochi-v0.2.1-linux-x86_64.tar.gz` (`SHA256`): `22cfa5734496e072a897fa2002ddfcaa7a53f60fe00bd7aeab9035e074b29b24`
  - Verify hashes directly in **[SHA256SUMS.txt](https://github.com/1picassoai/orochi/releases/download/v0.2.1/SHA256SUMS.txt)** or inspect the open-source C++17 benchmark harness in **[`bench/orochi_bench.cpp`](./bench/orochi_bench.cpp)**.

---

## Verified Benchmarks (`v0.2.1`–`v0.2.2` · Everyday 8 GB–16 GB GPUs)

Every number below is measured live on single consumer GPUs (`B=1` single-user, zero speculative drafts, **0% CUDA, 0% Python, 0% PyTorch**):

| Model | Native BF16 | Mode | Active VRAM | Real Speed | Verified Quality |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **google/gemma-4-31B-it**<br />*(31B Full Dense · RTX A4000 16 GB)* | `62.55 GB` | **100% All-GPU Full 4-bit S4**<br />*(0% 2-bit · `0.00 GiB` RAM)* | **`15.15 / 16 GB`**<br />*(11.49 GB on 12 GB)* | **`18.37 tok/s` avg**<br />*(`19.31 tok/s` peak · `10.7 tok/s` on 12 GB)* | **`96.34%`** (`158/164` HE) · Raw [CSV](./docs/benchmarks/gemma4_31b_humaneval_164.csv) |
| **Qwen/Qwen3.8-27B**<br />*(27.8B Full Dense · RTX 3070 8 GB)* | `55.6 GB` | Mixed 4-bit / 2-bit · Dual-Brain | **`7.47 / 8 GB`** | **`16.77 tok/s` avg**<br />*(`17.62 tok/s` peak)* | **`78.05%`** (`128/164` HE) · Raw [CSV](./docs/benchmarks/qwen38_27b_humaneval_164.csv) |
| **Qwen/Qwen3.5-35B-A3B**<br />*(35B MoE · 3B Active · RTX 3070 8 GB)* | `71.9 GB` | Full 4-bit · Dual-Brain | **`7.38 / 8 GB`** | **`21.35 tok/s` avg**<br />*(`31.15 tok/s` peak)* | **`90.85%`** (`149/164` HE) · Raw [CSV](./docs/benchmarks/moe_humaneval_164.csv) |
| **nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16**<br />*(Day-0 Agentic Decision & Tool Router · RTX 3070 8 GB)* | `16.98 GB` | 100% GPU Full 4-bit · Bidirectional | **`3.92 / 8 GB`** | **`397 ms / decision`**<br />*(`322 ms` packed 4-Q)* | **`11/11 (100.0%)`** exact match vs PyTorch BF16 (`Mean Δp = 0.53%`) · Raw [JSON](./docs/benchmarks/nemotron_decision_8b_verify.json) |

### Day-0 Agentic Decision & Tool-Routing API (`POST /v1/decisions`)

Run calibrated single-forward-pass tool routing, ticket triage, rubric scoring, and prompt-injection guardrails locally inside **`3.92 GB` VRAM** — drop straight into CrewAI, LangGraph, or any agent loop:

```bash
curl -s http://127.0.0.1:8080/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{
    "state": "Since 09:12 every checkout on our store returns a 500 error. Customers can'\''t pay.",
    "questions": {
      "urgent": {"type": "noul", "instructions": "Is this ticket urgent?"}
    }
  }'
# -> {"answers":{"urgent":{"type":"noul","value":true,"confidence":0.991656,...}},"latency_ms":397.2,"vram_gib":3.919}
```

> Full raw 164-task CSV/JSON ledgers (including every PASS and every FAIL) live in [`/docs/benchmarks`](./docs/benchmarks/) and interactively at **[orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)**.

---

## Upcoming Model Support

OROCHI is built to be **model-agnostic** across standard open-weights releases. Coming next:
- **GLM-4.5 Air** (Zhipu AI)
- **Ling** (InclusionAI)
- **All major latest open-weights releases** (Dense & MoE) as they drop — request a model anytime in [GitHub Issues](https://github.com/1picassoai/orochi/issues).

---

## Real Difficult Prompt Wins — Not Empty `tok/s` Screenshots

- **Hard Systems Spec (`tokenBucketScheduler.ts` + 150-step Jest suite):** Verbatim `<think>` trace + unedited 700+ line output graded line-by-line (**`5.5/8`** Turn 1 @ `25.33 tok/s`, **`7.0/8`** Turn 2 @ `17,488` ctx inside `7.38 / 8.00 GiB` VRAM): **[orochi.juvina.ai/proof.html](https://orochi.juvina.ai/proof.html)**

```bash
# Query your local OROCHI endpoint from Cursor, Cline, Codex, or curl:
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "orochi",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C++."}]
  }'
```

---

## Community & Support

- **Issues / Testing Your Model:** Open an issue in **[GitHub Issues](https://github.com/1picassoai/orochi/issues)** with your `orochi probe` output and model name.
- **Contact:** [vinn.joseph@Juvina.onmicrosoft.com](mailto:vinn.joseph@Juvina.onmicrosoft.com)
