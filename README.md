# OROCHI

**Run a 55.6 GB frontier coding model inside an 8 GB consumer GPU at 20+ tok/s. Zero PyTorch. Zero cuBLAS. 1.3 MB binary.**

> *Why legacy AI stacks stall — and how OROCHI unifies the machine.*

---

## Verified Headline Specs

| Metric | Verified Measurement |
| :--- | :--- |
| **Model** | `Qwen/Qwen3.8-27B` (Dense) |
| **Original Model Size (BF16)** | **`55.6 GB`** |
| **GPU Hardware** | **NVIDIA RTX 3070 (`8 GB` VRAM / `7.70 GiB` usable)** |
| **Active GPU VRAM** | **`7.67 / 7.70 GiB`** |
| **Runtime Binary Size** | **`1.3 MB`** pure C++/CUDA (`0%` PyTorch · `0%` cuBLAS · `0%` cuDNN) |
| **Cold Boot Time** | **`3.69 s`** |
| **Context Window** | **`128K` (`131,072` tokens)** with O(1) constant-VRAM speed |
| **Single-User (`B=1`) Speed** | **`20.36 tok/s`** avg (`20.05 tok/s` flat at `18,820` tokens) |

---

## Reproducible Benchmarks (Single-User `B=1`)

All benchmarks were executed against OROCHI's standard `/v1/chat/completions` endpoint on a single 8 GB RTX 3070 with zero batching inflation and zero manual edits.

### Coding & Native Compiler Suite

| Benchmark | Verifier | Score | Real `B=1` Speed | Raw Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **OpenAI HumanEval (Full `164/164`)** | Python harness | **`87.80%` (`144/164`)** | **`20.36 tok/s`** | [`benchmarks/humaneval_results.json`](benchmarks/humaneval_results.json) |
| **Rust DMA Staging Ring** | `rustc --test` | **`7 / 7` (`100%`)** | **`20.49 tok/s`** | [`benchmarks/multilang_results.json`](benchmarks/multilang_results.json) |
| **Python O(1) LRU Cache** | `python3` | **`8 / 8` (`100%`)** | **`20.44 tok/s`** | [`benchmarks/multilang_results.json`](benchmarks/multilang_results.json) |
| **C++20 GPU Page Pool** | `g++ -std=c++20 -O2` | **`7 / 8` (`87.5%`)** | **`20.43 tok/s`** | [`benchmarks/multilang_results.json`](benchmarks/multilang_results.json) |

### O(1) Constant-Speed Long-Context Scaling

| Context Length | Real `B=1` Speed | Spec Anchor Recall | Active VRAM |
| :--- | :--- | :--- | :--- |
| `100` tokens | **`20.27 tok/s`** | `100%` | `7.67 GiB` |
| `5,092` tokens | **`19.95 tok/s`** | `100%` | `7.67 GiB` |
| `9,668` tokens | **`20.06 tok/s`** | `100%` | `7.67 GiB` |
| `18,820` tokens | **`20.05 tok/s`** | `100%` | `7.67 GiB` |

---

## Quickstart (OpenAI-Compatible API + Native Tool Calling)

OROCHI exposes a drop-in OpenAI-compatible server (`/v1/chat/completions`, `/v1/models`) with native `tools`/`tool_calls`, multi-turn prefix caching, and a zero-dependency Web UI.

```bash
# 1. Place the precompiled OROCHI native runtime binary (liborochi.so) from Releases
#    and start the server (~3.69s cold boot):
python3 -m orochi.server --port 8080

# 2. Call from curl, Cursor, Cline, Codex, OpenCode, or mini-swe-agent:
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "orochi-qwen3.8-27b",
    "messages": [{"role": "user", "content": "Write a bounded ring buffer in Rust."}]
  }'
```

---

## Repository Layout

- [`docs/`](docs/) — OROCHI launch website & animated pen-and-ink architecture concept sheet (GitHub Pages ready).
- [`orochi/`](orochi/) — Open-shell Python runtime loader, streaming Web UI, and OpenAI-compatible API server.
- [`benchmarks/`](benchmarks/) — Reproducible benchmark scripts and raw verified JSON results.

---

## Licensing & Enterprise

- **Indie / Solo Developers & Research:** Free to use under the OROCHI Community License (`LICENSE`).
- **Back the Project:** Support independent bare-metal GPU engineering via GitHub Sponsors.
- **Teams & Enterprise:** Commercial redistribution rights, custom NVIDIA architecture builds, multi-GPU scaling, and dedicated SLAs — contact **hello@orochi.ai**.
