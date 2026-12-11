<div align="center">
  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-icon.png" alt="OROCHI" width="112" height="112" />
  </a>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p><strong>Run 48–55.6 GB full dense frontier AI models (not MoE) on standard 8 GB GPUs at 20–45 tok/s.</strong></p>

  <p>
    A bare-metal 1.3 MB C++/CUDA runtime that unifies your GPU, CPU, and system RAM &mdash; eliminating PyTorch overhead and holding flat single-user speed across completely different dense model architectures.
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Indie%20Free%20%2F%20Teams-B8351A?style=flat-square" alt="License" /></a>
    <a href="https://github.com/1picassoai/orochi/releases"><img src="https://img.shields.io/badge/release-v1.0.0-191714?style=flat-square" alt="Release" /></a>
    <img src="https://img.shields.io/badge/VRAM-7.50--7.67%20%2F%208%20GB-215440?style=flat-square" alt="VRAM" />
    <img src="https://img.shields.io/badge/speed-20--45%20tok%2Fs%20B%3D1-B8351A?style=flat-square" alt="Speed" />
    <img src="https://img.shields.io/badge/HumanEval-87.8%25%20%7C%2070.7%25-215440?style=flat-square" alt="HumanEval" />
  </p>

  <p>
    <a href="https://orochi.juvina.ai">Website</a> &middot;
    <a href="https://orochi.juvina.ai/models.html">Models</a> &middot;
    <a href="https://orochi.juvina.ai/benchmarks.html">164-Task Audit</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="https://github.com/sponsors/1picassoai">Sponsor</a> &middot;
    <a href="https://orochi.juvina.ai/#teams">Teams Setup</a>
  </p>

  <p>
    <a href="https://github.com/sponsors/1picassoai"><img src="https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?style=flat-square&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors" /></a>
    <a href="https://orochi.juvina.ai"><img src="https://img.shields.io/badge/Live-orochi.juvina.ai-191714?style=flat-square" alt="Website" /></a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-architecture.gif" alt="OROCHI — Why Legacy AI Stacks Stall vs Unified Machine" width="100%" />
  </a>
</div>

---

## Why OROCHI Exists

Legacy AI stacks treat the GPU as an isolated island and burn gigabytes of VRAM on framework overhead. The moment a frontier dense model exceeds 8 GB, your system stalls at 1–3 tok/s or crashes with OOM — while your CPU cores and 32 GB of system RAM sit idle.

**OROCHI unifies the entire machine** into a single **1.3 MB** native runtime with zero PyTorch, zero cuBLAS, and a `3.7s` cold boot — keeping an **8 GB RTX 3070** continuously saturated at **20+ tok/s flat** even across long context.

---

## Verified Benchmarks

Every number below is measured live on a single consumer **8 GB RTX 3070** (`7.70 GiB` usable VRAM) at real single-user (`B=1`) decode — zero batching tricks, zero subsets.

| Model | Native Size | Active VRAM | Real `B=1` Speed | Verified Coding Score | Status |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Qwen3.8-27B** *(Alibaba · Hybrid Full Dense · 128K ctx)* | `55.6 GB` | **`7.67 / 8 GB`** | **`20.36 tok/s`** | **`87.80%`** Full HumanEval (`144/164`) · Rust `7/7` · Python `8/8` · C++20 `7/8` | **Verified Live** |
| **Devstral Small 2 (24B)** *(Mistral AI · Pure Full Dense GQA · 3.31s boot)* | `48.0 GB` | **`7.50 / 8 GB`** | **`45.32 tok/s`** | **`70.73%`** Full HumanEval (`116/164`) · 100% HBM-resident | **Verified Live** |
| **Nanbeige4.3-33B** *(Pure Llama Full Dense · 52L · 4.00s boot)* | `66.2 GB` | **`7.63 / 8 GB`** | `DDR5 Tuning` | Booted & verified on 8 GB RTX 3070 | Tuning |
| **Google Gemma 4 31B** *(Full Dense · 256K ctx)* | `62.0 GB` | `8 GB GPU` | `20+ tok/s` *(target)* | Scheduled next | Up Next |

> Full raw 164-task CSV/JSON ledgers and reproducible harnesses live in [`/benchmarks`](./benchmarks/) and interactively at **[orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)**.

### Flat Speed Across Long Context

| Context Length | Active VRAM | Live `B=1` Speed | Spec Recall |
| :---: | :---: | :---: | :---: |
| `100` tokens | `7.67 GiB` | **`20.27 tok/s`** | `100%` |
| `5,092` tokens | `7.67 GiB` | **`19.95 tok/s`** | `100%` |
| `9,668` tokens | `7.67 GiB` | **`20.06 tok/s`** | `100%` |
| `18,820` tokens | `7.67 GiB` | **`20.05 tok/s`** | `100%` |

---

## Quick Start

Drop OROCHI straight into **Cursor, Cline, Codex, Aider**, or any OpenAI-compatible coding agent in 2 commands:

```bash
# 1. Start the local OpenAI-compatible OROCHI server
python3 -m orochi.server --port 8080

# 2. Query any coding agent or script locally
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "orochi-qwen3.8-27b",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in Rust."}]
  }'
```

---

## Indie Developers & Commercial Teams

- **Indie Developers & Researchers:** Free for solo local use. Back independent GPU/multi-architecture builds on **[GitHub Sponsors](https://github.com/sponsors/1picassoai)**.
- **OROCHI for Teams (`£2,500` one-time setup + `£49 / seat / month`):** Private workstation or air-gapped on-prem/cluster deployment, commercial team license, custom GPU architecture builds, and direct engineering support. Visit **[orochi.juvina.ai/#teams](https://orochi.juvina.ai/#teams)** or email `hello@orochi.ai`.
