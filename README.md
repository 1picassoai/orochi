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

  <p><strong>Run Gemma-4-31B (96.3% HumanEval) &amp; Qwen-35B/27B locally inside Cursor, Cline, Roo Code, Aider, or Open WebUI on an everyday 8–16 GB GPU — $0/month, 0% CUDA, 0% Python.</strong></p>

  <p>
    A single <strong>&lt;1 MB</strong> Pure C++17 + Vulkan 1.2 binary (NVIDIA, AMD &amp; Intel) that streams standard Hugging Face <code>.safetensors</code> directly into Dual-Brain GPU + RAM execution and exposes an OpenAI-compatible <code>/v1/chat/completions</code> server + native decision router (<code>POST /v1/decisions</code>).
  </p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases/latest"><img src="https://img.shields.io/badge/Download%20v0.2.1-Windows%20%26%20Linux%20x86__64-FF6B00?style=for-the-badge&amp;labelColor=1B1916" alt="Download v0.2.1" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Models-Support"><img src="https://img.shields.io/badge/Models%20Catalog-4B%E2%80%9335B%20Dense%20%26%20MoE-215440?style=for-the-badge&amp;labelColor=1B1916" alt="Supported Models Wiki" /></a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Gemma--4--31B%2016GB-18.37%20tok%2Fs%20%7C%2096.34%25%20HE-215440?style=flat-square" alt="Gemma-4-31B 16GB" />
    <img src="https://img.shields.io/badge/35B%20MoE%208GB-21.35%20tok%2Fs%20%7C%2090.85%25%20HE-B8351A?style=flat-square" alt="35B MoE 8GB" />
    <img src="https://img.shields.io/badge/27B%20Dense%208GB-16.77%20tok%2Fs%20%7C%2078.05%25%20HE-215440?style=flat-square" alt="27B Dense 8GB" />
    <a href="./SECURITY.md"><img src="https://img.shields.io/badge/VirusTotal-Linux%200%2F61%20%7C%20Win%20ZIP%200%2F67-215440?style=flat-square" alt="VirusTotal Clean" /></a>
  </p>

  <p>
    <a href="#plug-into-cursor-cline-aider--open-webui-in-30-seconds"><strong>IDE Setup</strong></a> &middot;
    <a href="#autonomous-dev--qa-coding-studio-open-source"><strong>DEV ↔ QA Studio</strong></a> &middot;
    <a href="#verified-benchmarks-everyday-8-gb16-gb-gpus"><strong>164-Task HumanEval</strong></a> &middot;
    <a href="./INSTALL.md"><strong>Install Guide</strong></a> &middot;
    <a href="./SECURITY.md"><strong>Security &amp; SHA256</strong></a> &middot;
    <a href="https://orochi.juvina.ai/proof.html"><strong>Real Code Proof</strong></a> &middot;
    <a href="https://orochi.juvina.ai">Website</a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-architecture.gif" alt="OROCHI — Bare-Metal Pure Vulkan 1.2 Engine" width="100%" />
  </a>
</div>

---

## Why Developers Switch to OROCHI

Most local runners force an ugly choice on 8–16 GB consumer GPUs: either run a tiny 7B–9B model, or spill a 27B–31B model over PCIe at 1–3 tok/s. **OROCHI runs full 27B–35B frontier models at usable coding speeds on everyday NVIDIA, AMD, and Intel Vulkan GPUs:**

- **Zero dependencies:** No CUDA toolkit, no Python, no PyTorch, no GGUF re-uploads — point directly at standard Hugging Face `.safetensors` repos.
- **Drop-in OpenAI API:** Exposes `http://127.0.0.1:8080/v1` with KV prefix caching so **Cline, Roo Code, Cursor, Aider, and Open WebUI** work immediately with zero config hacks.
- **100% independently verifiable:** Zero network calls on `orochi probe`, 4 standard Windows OS DLLs, public VirusTotal scans + SHA-256 checksums in **[SECURITY.md](./SECURITY.md)**.

---

## Verified Benchmarks (Everyday 8 GB–16 GB GPUs)

Every number below is measured live on single consumer GPUs (`B=1`, zero speculative drafts, **0% CUDA, 0% Python**):

| Model | Native BF16 | Mode | Active VRAM | Real Speed | Verified 164-Task Quality |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **google/gemma-4-31B-it**<br />*(31B Full Dense · RTX A4000 16 GB)* | `62.55 GB` | **100% All-GPU Full 4-bit S4**<br />*(0% 2-bit · `0.00 GiB` RAM)* | **`15.15 / 16 GB`**<br />*(11.49 GB on 12 GB)* | **`18.37 tok/s` avg**<br />*(`19.31` peak · `10.7` on 12 GB)* | **`96.34%`** (`158/164` HE) · [CSV](./docs/benchmarks/gemma4_31b_humaneval_164.csv) |
| **Qwen/Qwen3.5-35B-A3B**<br />*(35B MoE · 3B Active · RTX 3070 8 GB)* | `71.9 GB` | Full 4-bit · Dual-Brain | **`7.38 / 8 GB`** | **`21.35 tok/s` avg**<br />*(`31.15 tok/s` peak)* | **`90.85%`** (`149/164` HE) · [CSV](./docs/benchmarks/moe_humaneval_164.csv) |
| **Qwen/Qwen3.8-27B**<br />*(27.8B Full Dense · RTX 3070 8 GB)* | `55.6 GB` | Mixed 4-bit / 2-bit · Dual-Brain | **`7.47 / 8 GB`** | **`16.77 tok/s` avg**<br />*(`17.62 tok/s` peak)* | **`78.05%`** (`128/164` HE) · [CSV](./docs/benchmarks/qwen38_27b_humaneval_164.csv) |
| **nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16**<br />*(Agentic Decision & Tool Router · 8 GB)* | `16.98 GB` | 100% GPU Full 4-bit · Bidir | **`3.92 / 8 GB`** | **`397 ms / decision`** | **`11/11 (100%)`** vs BF16 (`Δp 0.53%`) · [JSON](./docs/benchmarks/nemotron_decision_8b_verify.json) |

> Full raw CSV/JSON ledgers (every PASS and every FAIL) live in [`/docs/benchmarks`](./docs/benchmarks/) and interactively at **[orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)**.

---

## Install in 30 Seconds (Windows & Linux `x86_64`)

Prefer direct downloads over shell pipes? Grab the verified archive straight from Releases:
- **Windows (`x86_64`):** [Download `orochi-v0.2.1-windows-x86_64.zip` (764 KB)](https://github.com/1picassoai/orochi/releases/download/v0.2.1/orochi-v0.2.1-windows-x86_64.zip)
- **Linux (`x86_64`):** [Download `orochi-v0.2.1-linux-x86_64.tar.gz` (393 KB)](https://github.com/1picassoai/orochi/releases/download/v0.2.1/orochi-v0.2.1-linux-x86_64.tar.gz)
- **Checksums & VirusTotal:** [SECURITY.md](./SECURITY.md) · [`SHA256SUMS.txt`](https://github.com/1picassoai/orochi/releases/download/v0.2.1/SHA256SUMS.txt)

Or install via CLI:
```powershell
# Windows (PowerShell)
irm https://orochi.juvina.ai/install.ps1 | iex
```
```bash
# Linux
curl -fsSL https://orochi.juvina.ai/install.sh | sh
```

### 10-Second Zero-Download GPU Check (Works 100% Offline)
Verify your GPU VRAM and real Vulkan memory bandwidth before downloading any model:
```bash
orochi probe
```

### Start Your Local Server
```bash
# 16 GB GPU (96.34% HumanEval — Gemma-4-31B Full Dense):
orochi run google/gemma-4-31B-it --port 8080

# 8 GB GPU (21.35 tok/s avg, 90.85% HumanEval — Qwen3.5-35B-A3B):
orochi run Qwen/Qwen3.5-35B-A3B --port 8080

# 8 GB GPU (16.77 tok/s — Qwen3.8-27B Full Dense):
orochi run Qwen/Qwen3.8-27B --port 8080
```
*(First run streams 1 `.safetensors` shard at a time into a compact local `.oro` cache and deletes the raw shard automatically. Every restart loads in ~18 seconds.)*

---

## Plug Into Cursor, Cline, Aider & Open WebUI in 30 Seconds

Once `orochi run ... --port 8080` is running, connect any OpenAI-compatible coding tool directly:

| Tool | Settings |
| :--- | :--- |
| **Cline / Roo Code (VS Code)** | API Provider: `OpenAI Compatible` · Base URL: `http://127.0.0.1:8080/v1` · API Key: `orochi` · Model: `orochi` |
| **Aider** | `OPENAI_API_BASE=http://127.0.0.1:8080/v1 OPENAI_API_KEY=orochi aider --model openai/orochi` |
| **Open WebUI** | Connections → OpenAI API URL: `http://127.0.0.1:8080/v1` · Key: `orochi` |
| **Cursor / Continue.dev** | Custom OpenAI Base URL: `http://127.0.0.1:8080/v1` · Model ID: `orochi` |

```bash
# Or query directly with curl:
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"orochi","messages":[{"role":"user","content":"Write a lock-free ring buffer in C++."}]}'
```

---

## Autonomous DEV ↔ QA Coding Studio (Open Source)

Included right in this repo under **[`examples/agent-loop/`](./examples/agent-loop/)** — a zero-dependency local web UI where a **DEV** agent writes code, a **QA** agent compiles & runs real automated tests (`unittest` / `tsc && jest`), and failures automatically bounce back to DEV with **95%+ KV prefix caching**:

```bash
python3 examples/agent-loop/orochi_studio.py --orochi-url http://127.0.0.1:8080 --port 8081
# Open http://127.0.0.1:8081 — live token speed, prefix cache %, test runner, and 1-click Copy Final Code
```

---

## Day-0 Agentic Decision & Tool-Routing API (`POST /v1/decisions`)

Run calibrated single-forward-pass tool routing, ticket triage, rubric scoring, and prompt-injection guardrails locally inside **`3.92 GB` VRAM** (`397 ms/decision`) — drop straight into CrewAI, LangGraph, or any agent loop:

```bash
orochi run nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --port 8080
curl -s http://127.0.0.1:8080/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{"state":"Checkout returns 500 since 09:12.","questions":{"urgent":{"type":"noul","instructions":"Is this urgent?"}}}'
```

---

## Upcoming Support & Community

- **Coming next:** GLM-4.5 Air, Ling, Apple Silicon / macOS builds, and day-0 support for major open-weights releases.
- **Star the repo** to track new releases & model support — and drop your `orochi probe` output or model request anytime in **[GitHub Issues](https://github.com/1picassoai/orochi/issues)**.
- **Full Install & Troubleshooting:** **[INSTALL.md](./INSTALL.md)** · **Security & Verification:** **[SECURITY.md](./SECURITY.md)**
- **Contact:** [vinn.joseph@Juvina.onmicrosoft.com](mailto:vinn.joseph@Juvina.onmicrosoft.com)
