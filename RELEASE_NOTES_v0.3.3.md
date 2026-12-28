# OROCHI v0.3.3 — Native Apple Silicon Metal 4.0 + 3-Guard Compiler Loop

**OROCHI v0.3.3** ships native **macOS Apple Silicon Metal 4.0** support alongside our production-stable **Vulkan 1.2** engine for Linux and Windows — all inside a single Pure C++17 binary (`1.0 MB` standalone on macOS, plus native `.dmg` and `.pkg` installers).

---

## Highlights

- **Metal 4.0 Shared-KV Prefill + Decode & Streaming Draft Prefill:** Eliminates the 380 MB long-context prefill RAM spike, accelerating 7K+ prefill to `82.9 tok/s` and sustaining `15–22 tok/s` on 7K–10K coding prompts on a base 16 GB Apple M5. Starts lean at `16K` (`146 MiB`) INT8 KV and grows dynamically up to `262K` with 8-layer GPU command slicing for smooth macOS desktop responsiveness.
- **3-Guard Compiler Patch Loop (`@dataclass` + `pytest` Test Collector):** Native Pure C++17 sandboxed loop (`rustc`, `python3`, `clang++`, `swiftc`, `tsc`, `go`) with full `@dataclass` / `pytest` collection and three safety guards: patch-only error diffs, repeat-error hash rollback, and always preserving the best compiling version.
- **Opt-In Instant `> 5K` 20/80 Prompt Chunker (`Chunk 5K` toggle):** `< 2 ms` deterministic CPU compaction available on demand in the Web UI and API (`OFF` by default so full specs remain 100% verbatim).
- **Linux & Windows Vulkan 1.2 (Stable):** Production-stable and untouched — see [docs/VULKAN.md](./docs/VULKAN.md).

---

## Measured Performance (Base 16 GB Apple M5 · `Muse-Glimmer-1.5 30B Dense`)

Measured with strict Q3+/Q4 target weights + `DFlash-2` draft model (**11.17 GiB** total GPU memory, bit-exact to full dense output):

- **OpenAI HumanEval (164/164, pass@1):** **`156/164 (95.12%)`** zero-shot (`temp=0`, Think OFF, Compiler OFF, strict Q3+/Q4) — full logs in `docs/benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.json` & `.csv`
- **Coding (1K–3K context):** **`22–32 tok/s`** fresh · **`44–61 tok/s`** multi-turn (`< 1s` follow-up TTFT)
- **Long-context coding (7K–10K context):** **`15–22 tok/s`** sustained (`83–89 tok/s` prefill)
- **Deep multi-turn coding (18K–31K context):** **`12–15 tok/s`** sustained (`14.87 tok/s` sustained across 16,384 generated tokens to `23.6K` context)
- **Open-ended prose / reasoning:** **`~9–14 tok/s`**

---

## Downloads

- **macOS (Apple Silicon · Metal 4.0):** [`OROCHI-v0.3.3-macos-arm64.dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/OROCHI-v0.3.3-macos-arm64.dmg) (`416 KB`) · [`OROCHI-v0.3.3-macos-arm64.pkg`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/OROCHI-v0.3.3-macos-arm64.pkg) (`394 KB`) · [`orochi-v0.3.3-macos-arm64`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/orochi-v0.3.3-macos-arm64) (`1.0 MB`)
- **Linux (`x86_64` · Stable):** [`orochi-v0.3.3-linux-x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/orochi-v0.3.3-linux-x86_64)
- **Windows (`x64` · Stable):** [`orochi-v0.3.3-windows-x86_64.exe`](https://github.com/1picassoai/orochi/releases/download/v0.3.3/orochi-v0.3.3-windows-x86_64.exe)
