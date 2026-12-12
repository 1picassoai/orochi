<div align="center">
  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-icon.png" alt="OROCHI" width="112" height="112" />
  </a>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p><strong>Run 27.8B full-dense models (55.6 GB native BF16 &mdash; not MoE) on standard 8 GB GPUs at 26.6 tok/s.</strong></p>

  <p>
    A bare-metal 1.4 MB C++/CUDA + AVX2 runtime combining custom mixed-precision compression with Dual-Brain GPU + CPU RAM co-execution &mdash; zero PyTorch, zero speculative draft models, and a 32K lossless 2-tier KV cache.
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Indie%20Free%20%2F%20Teams-B8351A?style=flat-square" alt="License" /></a>
    <img src="https://img.shields.io/badge/status-Pre--Release-191714?style=flat-square" alt="Pre-Release" />
    <img src="https://img.shields.io/badge/VRAM-7.67%20%2F%208%20GB-215440?style=flat-square" alt="VRAM" />
    <img src="https://img.shields.io/badge/speed-26.6%20tok%2Fs%20B%3D1-B8351A?style=flat-square" alt="Speed" />
    <img src="https://img.shields.io/badge/HumanEval-89.02%25%20(146%2F164)-215440?style=flat-square" alt="HumanEval" />
  </p>

  <p>
    <a href="https://orochi.juvina.ai">Website</a> &middot;
    <a href="https://orochi.juvina.ai/models.html">Models &amp; 16/24 GB Roadmap</a> &middot;
    <a href="https://orochi.juvina.ai/benchmarks.html">164-Task Audit</a> &middot;
    <a href="https://github.com/sponsors/1picassoai">Sponsor</a> &middot;
    <a href="https://orochi.juvina.ai/#teams">Teams Setup</a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-architecture.gif" alt="OROCHI — Why Legacy AI Stacks Stall vs Dual-Brain Machine" width="100%" />
  </a>
</div>

---

## Honest Architecture Disclosure

OROCHI does **not** run uncompressed `55.6 GB` BF16 weights inside `8 GB` VRAM (hardware bandwidth forbids it). Instead, OROCHI combines three bare-metal techniques:

1. **Mixed-Precision Per-Architecture Compression (`55.6 GB` → `7.67 GiB` VRAM):** Hadamard-rotated (`FWHT32`) `4.25-bit` + exact BF16 outliers on attention and sensitive projections, paired with structured `1.1–2.1 bit` vector quantization on dense MLP layers — decoded on-the-fly in fused C++/CUDA kernels (`1.4 MB` binary, zero PyTorch, zero cuBLAS).
2. **Dual-Brain GPU + CPU RAM Co-Execution:** `11` full-attention projections (`409.7 MiB`) stream asynchronously over PCIe DMA overlapped behind GPU compute, while `5` full-attention projections execute in parallel on 6 AVX2 CPU cores directly out of system RAM (`cos = 1.000000` vs GPU).
3. **32K Lossless 2-Tier KV Cache:** `5,120` hot tokens pinned in GPU VRAM + `27,648` lossless overflow tokens in CPU RAM attended in parallel via AVX2 INT8 FlashDecoding (`100%` 3-needle recall verified to `9,806` tokens).

---

## Verified Benchmarks

Every number below is measured live on a single consumer **8 GB RTX 3070** (`7.701 GiB` usable VRAM) + 6-core Ryzen CPU at real single-user (`B=1`) greedy decode (`temperature = 0`, zero batching, zero speculative draft models).

| Model | Native BF16 | Target / Active VRAM | Real `B=1` Speed | Verified Coding Score | Status |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Qwen3.8-27B** *(27.8B Full Dense · Mixed Pack · 32K 2-Tier KV)* | `55.6 GB` | **`7.67 / 8 GB`** | **`26.57 tok/s`** *(peak `27.30`)* | **`89.02%`** Official HumanEval (`146/164`) · 3-Needle Recall `3/3` @ `9.8K` | **Verified Live** |
| **Qwen3.5-35B-A3B** *(35B MoE · 3B Active · Full 4-bit S4 · Pure Vulkan 1.2, 0% CUDA)* | `71.9 GB` | **`7.15 / 8 GB`** | **`30.94 tok/s`** *(peak `41.96`)* | **`92.68%`** Official HumanEval (`152/164`) · `0.0 MiB` PCIe Weight DMA | **Verified Live** |

> Full raw 164-task CSV/JSON ledgers (including all 18 failures) and reproducible harnesses live in [`/benchmarks`](./benchmarks/) and interactively at **[orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)**.

### Measured Throughput Across 32K 2-Tier KV

| Context Length | Active VRAM | Live `B=1` Speed | KV Tier |
| :---: | :---: | :---: | :---: |
| `64` tokens | `7.67 GiB` | **`27.30 tok/s`** | GPU VRAM hot tier |
| `2,048` tokens | `7.67 GiB` | **`24.71 tok/s`** | GPU VRAM hot tier |
| `5,120` tokens | `7.67 GiB` | **`17.71 tok/s`** | GPU + CPU Tier-2 transition |
| `8,192` tokens | `7.67 GiB` | **`15.66 tok/s`** | GPU + CPU Tier-2 lossless |

### Hardware Sizing Envelope (`16 GB` & `24 GB` Testing Coming Next)

- **8 GB GPU:** Up to `~56 GB` native BF16 (`24B–27B` full-dense, mixed `~2.2 bpw` avg)
- **12–16 GB GPU (upcoming):** `60–110 GB` native BF16 (`31B–50B`, or `27B` at higher-precision `~4.25-bit`)
- **24 GB GPU (upcoming):** Up to `~145 GB` native BF16 (`70B–72B` full-dense)

---

## Pre-Release API & Access

This repository hosts the public OpenAI-compatible HTTP wrapper, open benchmark harnesses, and raw 164-task audit CSVs. Compiled native runtime binaries (`.so`) and calibrated model packs are currently pre-release (early access via Sponsors / Teams).

```bash
# Query any local OROCHI endpoint from Cursor, Cline, Codex, or curl:
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "orochi-qwen3.8-27b",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in Rust."}]
  }'
```

---

## Community-First: Indie Developers & Small/Medium Businesses

- **Free for Indie Devs, Students & SMBs:** Run verified frontier AI locally on the 8 GB–24 GB GPUs you already own — zero monthly API tolls, zero upfront paywall.
- **Request Your Model & Hardware:** Submit your Hugging Face model card and GPU specs at **[orochi.juvina.ai/models.html#request-model](https://orochi.juvina.ai/models.html#request-model)** — we prioritize new model packs and GPU targets directly by community demand.
- **Support the Mission:** Back bare-metal multi-GPU Vulkan testing (NVIDIA, AMD, Intel) and new model packs on **[GitHub Sponsors](https://github.com/sponsors/1picassoai)**.
- **Custom Air-Gapped Setup or Partnerships:** Email **[vinn.joseph@Juvina.onmicrosoft.com](mailto:vinn.joseph@Juvina.onmicrosoft.com)**.
