<div align="center">
  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-icon.png" alt="OROCHI" width="112" height="112" />
  </a>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p>
    <a href="https://github.com/1picassoai/orochi">
      <img src="./assets/star-callout.svg" alt="★ ★ If OROCHI earns your respect on your GPU, leave a Star to back independent bare-metal AI ★ ★" width="760" />
    </a>
  </p>

  <p><strong>Everyone else posts synthetic <code>tok/s</code> screenshots on toy prompts. Nobody else publishes real difficult prompt wins. OROCHI proves serious engineering work on a single 8 GB GPU — 0% CUDA, 0% Python, 0% PyTorch, 0% 2-bit.</strong></p>

  <p>
    A single <strong>367 KB Pure C++17 + Vulkan 1.2</strong> binary (<code>149 KB</code> <code>.tar.gz</code>) with built-in GPU hardware probing, on-the-fly <strong>100% Full 4-bit <code>S4</code></strong> streaming compression from official Hugging Face weights, Dual-Brain GPU + Host RAM co-execution, Prefix KV + DeltaNet caching, and a 32K+ 4-bit <code>S4</code> KV cache.
  </p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases"><img src="https://img.shields.io/badge/release-v0.1.0%20Linux%20x86__64-215440?style=flat-square" alt="Release v0.1.0" /></a>
    <img src="https://img.shields.io/badge/runtime-Pure%20Vulkan%201.2%20(0%25%20CUDA)-B8351A?style=flat-square" alt="Pure Vulkan 1.2" />
    <img src="https://img.shields.io/badge/VRAM-7.38%20%2F%208%20GB-215440?style=flat-square" alt="VRAM" />
    <img src="https://img.shields.io/badge/speed-21.35%20avg%20%7C%2031.15%20peak%20tok%2Fs-B8351A?style=flat-square" alt="Speed" />
    <img src="https://img.shields.io/badge/HumanEval-90.85%25%20(149%2F164)-215440?style=flat-square" alt="HumanEval" />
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
    <img src="./assets/orochi-architecture.gif" alt="OROCHI — Bare-Metal Pure Vulkan 1.2 Dual-Brain Engine" width="100%" />
  </a>
</div>

---

## Install & Run in 2 Commands (Linux x86_64 · Any Vulkan 1.2 GPU)

OROCHI is **model-agnostic** — no custom model uploads required. Bring your own standard Hugging Face model (Dense or MoE):

```bash
# 1. Install the single 367 KB OROCHI binary (0% CUDA · 0% Python · 0% PyTorch)
curl -fsSL https://orochi.juvina.ai/install.sh | sh

# 2. Point OROCHI at any official Hugging Face repo or local .safetensors folder
orochi run Qwen/Qwen3.5-35B-A3B --port 8080
```

**What happens automatically on the first run:**
1. **Hardware Probe runs first** (`orochi probe`) — measures your GPU VRAM and real memory bandwidth in `0.2s`.
2. **Model Inspection (`config.json`)** — detects Dense vs. MoE, layer dimensions, and attention/router layout automatically.
3. **One-Time On-The-Fly 4-bit `S4` Compression** — streams 1 `.safetensors` shard at a time, compresses directly into OROCHI's 4-bit `S4` layout (hard precision floor: **zero 2-bit**), deletes the raw temp shard, and saves a local `.oro` cache (`~16s` restarts).
4. **Starts Serving Immediately** — launches both the local **Web Chat UI** (`http://127.0.0.1:8080`) and **OpenAI-compatible API** (`/v1/chat/completions`) with Prefix KV + DeltaNet caching.

Full step-by-step instructions live in **[INSTALL.md](./INSTALL.md)**.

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

## Real Difficult Prompt Wins — Not Empty `tok/s` Screenshots

No other local inference repo dares to show a genuinely hard multi-file systems prompt running end-to-end on an 8 GB card — no verbatim `<think>` trace, no unedited 700+ line output, no honest line-by-line grading deductions, and no raw 164/164 audit ledger. **OROCHI shows all of it:**

- **Hard Systems Spec (`tokenBucketScheduler.ts` + `tokenBucketScheduler.test.ts`):** Monotonic clock, `BigInt` pre-addition safe-integer overflow bounds, zero 32-bit bitwise ops, FIFO lease reclamation, and a 150-step invariant Jest suite — **verbatim 6,922-char `<think>` trace** + unedited Turn 1 (**`5.5/8`** @ `25.33 tok/s`) & Turn 2 (**`7.0/8`** @ `17,488` ctx inside `7.38 / 8.00 GiB` VRAM): **[orochi.juvina.ai/proof.html](https://orochi.juvina.ai/proof.html)**

---

## Verified 164/164 HumanEval Benchmarks (`v0.1.0` · Single 8 GB RTX 3070)

Every number below is measured live on a single consumer **8 GB RTX 3070** (`B=1` single-user greedy decode `temperature = 0.0`, zero batching, zero speculative drafts, **0% CUDA, 0% Python, 0% 2-bit**):

| Model | Native BF16 | Active VRAM | Real `B=1` Speed | Official HumanEval (`pass@1`) | Runtime |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Qwen/Qwen3.5-35B-A3B** *(35B MoE · 3B Active · 100% 4-bit S4 · 32K S4 KV)* | `71.9 GB` | **`7.38 / 8 GB`** | **`21.35 tok/s` avg**<br />*(`31.15 tok/s` peak)* | **`90.85%`** (`149/164`) · Raw [CSV](./docs/benchmarks/moe_humaneval_164.csv) | `367 KB` Vulkan 1.2 |
| **Qwen/Qwen3.5-27B** *(27.8B Full Dense · 100% 4-bit S4 Dual-Brain · 0% 2-bit)* | `55.6 GB` | **`7.53 / 8 GB`** | **`2.0 tok/s`** *(8 GB DDR4)*<br />*(16 GB+ runs all-VRAM)* | **`97.14%`** *(34/35 live · audit running)* | `367 KB` Vulkan 1.2 |

> Full raw 164-task CSV/JSON ledgers (including every PASS and every FAIL) live in [`/docs/benchmarks`](./docs/benchmarks/) and interactively at **[orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)**.

---

## Community & Support

- **Issues / Testing Your Model:** If you run into any issues installing OROCHI or running your model, please open an issue in **[GitHub Issues](https://github.com/1picassoai/orochi/issues)** with your `orochi probe` output and model name.
- **Mission:** Proceeds support **Down Syndrome UK** ([downsyndromeuk.co.uk/think-again](https://downsyndromeuk.co.uk/think-again)).
- **Contact:** [vinn.joseph@Juvina.onmicrosoft.com](mailto:vinn.joseph@Juvina.onmicrosoft.com)
