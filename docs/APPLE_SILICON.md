**English** | [Deutsch](./APPLE_SILICON_de.md) | [日本語](./APPLE_SILICON_ja.md)

# OROCHI for Apple Silicon (macOS · Metal 4.0)

Native **Pure C++17 + Metal 4.0** inference engine for Apple Silicon Macs (M1–M5, with automatic Metal 3 fallback). Ships as a `1.0 MB` standalone binary plus native `.dmg` and `.pkg` installers.

Verified on base 16 GB Apple M5. Hardware reports from M1–M4 Macs are welcome in [GitHub Issues](https://github.com/1picassoai/orochi/issues). For Linux and Windows GPUs, see the [Vulkan 1.2 Guide](./VULKAN.md).

---

## Downloads (`v0.3.6`)

- **macOS Installer (`.dmg`, recommended · `~420 KB`):** [`OROCHI-v0.3.6-macos-arm64.dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/OROCHI-v0.3.6-macos-arm64.dmg)
- **Direct Package Installer (`.pkg` · `~400 KB`):** [`OROCHI-v0.3.6-macos-arm64.pkg`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/OROCHI-v0.3.6-macos-arm64.pkg)
- **Standalone Single Binary (`1.0 MB`):** [`orochi-v0.3.6-macos-arm64`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/orochi-v0.3.6-macos-arm64)

Or build from source in ~3 seconds using stock macOS Command Line Tools:
```bash
git clone https://github.com/1picassoai/orochi.git && cd orochi
make -j4
./build/orochi probe
```

---

## Measured Performance (Base 16 GB Apple M5)

Measured on `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (strict Q3+/Q4 target weights + `DFlash-2` draft model, **11.17 GiB** total GPU memory, bit-exact to full dense output):

| Context Length | Measured Decode Speed | Notes |
| :--- | :---: | :--- |
| **1K – 3K tokens** (fresh) | **22 – 32 tok/s** | Single-file coding, edits, reviews |
| **1K – 3K tokens** (multi-turn) | **44 – 61 tok/s** | Cached KV prefix (`< 1s` follow-up TTFT) |
| **7K – 10K tokens** | **15 – 22 tok/s** | Full specs & agent coding (`83–89 tok/s` prefill) |
| **18K – 31K tokens** | **12 – 15 tok/s** | Deep multi-turn coding (`14.87 tok/s` sustained to `23.6K` ctx; tested to `31K`) |
| **Open-ended prose / reasoning** | **9 – 14 tok/s** | Near raw unified memory bandwidth |
| **OpenAI HumanEval (164/164, pass@1)** | **156/164 (95.12%)** | Zero-shot, `temp=0`, Think OFF, Compiler OFF ([JSON](./benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.json) · [CSV](./benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.csv)) |

- **Context window:** Up to **262K** dynamic growing INT8 KV cache (starts lean at `16K` = `146 MiB` on 16 GB Macs and grows automatically on demand: `16K -> 32K -> 64K -> 128K -> 262K`).
- **Built-in Coding Tools:** Includes the **3-Guard Compiler Patch Loop** (with full `@dataclass` / `pytest` test collection) and opt-in **`Chunk 5K`** (instant `< 2 ms` 20/80 CPU compaction for >5K prompts).

---

## Quick Start

```bash
# 1. Verify Apple Silicon Metal pipelines
orochi probe

# 2. Serve 30B Dense + DFlash-2 (Web Chat UI + OpenAI + Anthropic APIs)
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft ./Muse-Glimmer-1.5-30B-assistant \
  --hot 0 --warm 3 --cascade 100 --port 8085

# 3. Standalone without a draft model (uses built-in SAM speculative decoder)
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --hot 0 --warm 3 --cascade 100 --port 8085
```

Open `http://127.0.0.1:8085` for the built-in Web Chat UI (with live `TTFT`, `Think`, opt-in **`Chunk 5K`** instant 20/80 CPU compaction for >5K prompts, and the **3-Guard Compiler Patch Loop** using your locally installed Rust, Python, C++, Swift, TypeScript, or Go compilers).

Connect **Claude Code** directly to local OROCHI:
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=orochi claude
```

---

## 16 GB Mac Memory Guidance

- **16 GB Macs (30B Dense):** `--hot 0 --warm 3 --cascade 100` uses **11.17 GiB** of unified memory, leaving ~4.8 GB for macOS. Close heavy background apps (VMs, Docker/OrbStack, large IDEs, heavy browser tabs) during long 30B sessions so macOS does not compress background apps.
- **24 GB+ Macs:** Full multitasking alongside Chrome, IDEs, and Docker with `--hot 512` and full 262K context headroom.

[<- Back to Main README](../README.md)
