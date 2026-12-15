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
    A single <strong>847 KB</strong> native binary (<code>348 KB</code> <code>.tar.gz</code>) with built-in GPU probing, on-the-fly streaming packing from standard Hugging Face <code>.safetensors</code>, Dual-Brain GPU + Host RAM execution, and a built-in Web UI + OpenAI-compatible API.
  </p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases"><img src="https://img.shields.io/badge/release-v0.2.0%20Linux%20x86__64-215440?style=flat-square" alt="Release v0.2.0" /></a>
    <img src="https://img.shields.io/badge/runtime-Pure%20Vulkan%201.2%20(0%25%20CUDA)-B8351A?style=flat-square" alt="Pure Vulkan 1.2" />
    <img src="https://img.shields.io/badge/27B%20Dense%208GB-16.77%20tok%2Fs%20%7C%2078.05%25%20HE-215440?style=flat-square" alt="27B Dense" />
    <img src="https://img.shields.io/badge/35B%20MoE%208GB-21.35%20tok%2Fs%20%7C%2090.85%25%20HE-B8351A?style=flat-square" alt="35B MoE" />
  </p>

  <p>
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

## Install & Run in 2 Commands (Linux `x86_64` · NVIDIA, AMD & Intel Vulkan 1.2)

OROCHI is **model-agnostic** — no custom model uploads required. Point it at any standard Hugging Face repo or local `.safetensors` folder:

```bash
# 1. Install the single 847 KB OROCHI binary (0% CUDA · 0% Python · 0% PyTorch)
curl -fsSL https://orochi.juvina.ai/install.sh | sh

# 2. Run a 55.6 GB Full Dense 27B model or 71.9 GB 35B MoE model on an 8 GB GPU:
orochi run Qwen/Qwen3.8-27B --port 8080
# or
orochi run Qwen/Qwen3.5-35B-A3B --port 8080
```

**What happens automatically on the first run:**
1. **Hardware Probe (`orochi probe`)** — measures your GPU VRAM and real memory bandwidth in `0.2s`.
2. **Model Inspection (`config.json`)** — detects Dense vs. MoE architecture and fits the model to your hardware automatically.
3. **One-Time Streaming Pack** — streams 1 `.safetensors` shard at a time, saves a local `.oro` cache, and deletes the temporary shard.
4. **Starts Serving Immediately** — launches both the local **Web Chat UI** (`http://127.0.0.1:8080`) and **OpenAI-compatible API** (`/v1/chat/completions`).

Full setup instructions live in **[INSTALL.md](./INSTALL.md)**.

---

## Verified 164/164 HumanEval Benchmarks (`v0.2.0` · Single 8 GB RTX 3070)

Every number below is measured live on a single consumer **8 GB RTX 3070** (`B=1` single-user `pass@1`, zero batching, zero speculative drafts, **0% CUDA, 0% Python, 0% PyTorch**):

| Model | Native BF16 | Mode | Active VRAM | Real `B=1` Speed | Official HumanEval (`pass@1`) |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Qwen/Qwen3.8-27B**<br />*(27.8B Full Dense)* | `55.6 GB` | Mixed 4-bit / 2-bit · Dual-Brain | **`7.47 / 8 GB`** | **`16.77 tok/s` avg**<br />*(`17.62 tok/s` peak)* | **`78.05%`** (`128/164`) · Raw [CSV](./docs/benchmarks/qwen38_27b_humaneval_164.csv) |
| **Qwen/Qwen3.5-35B-A3B**<br />*(35B MoE · 3B Active)* | `71.9 GB` | Full 4-bit · Dual-Brain | **`7.38 / 8 GB`** | **`21.35 tok/s` avg**<br />*(`31.15 tok/s` peak)* | **`90.85%`** (`149/164`) · Raw [CSV](./docs/benchmarks/moe_humaneval_164.csv) |

> Full raw 164-task CSV/JSON ledgers (including every PASS and every FAIL) live in [`/docs/benchmarks`](./docs/benchmarks/) and interactively at **[orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)**.

---

## Upcoming Model Support

OROCHI is built to be **model-agnostic** across standard open-weights releases. Coming next:
- **GLM-4.5 Air** (Zhipu AI)
- **Ling** (InclusionAI)
- **Gemma** (Google)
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
- **Mission:** Proceeds support **Down Syndrome UK** ([downsyndromeuk.co.uk/think-again](https://downsyndromeuk.co.uk/think-again)).
- **Contact:** [vinn.joseph@Juvina.onmicrosoft.com](mailto:vinn.joseph@Juvina.onmicrosoft.com)
