**English** | [Deutsch](./CPU_WIKI_de.md) | [日本語](./CPU_WIKI_ja.md)

# OROCHI-CPU: Pure-CPU Sparse-MoE Architecture (`0 GB VRAM`)

**AI FOR EVERYONE.** One standalone C++17 binary running 35B to 106B Sparse-MoE models directly on CPU RAM with zero GPUs and zero Python dependencies.

---

## Quick Start

```bash
# 1. Build & verify (only needs g++/clang++ and make)
make orochi-cpu && make check-arch && make test-cpu

# 2. Serve 106B GLM-4.5-Air on pure CPU (embedded MTP auto-detected)
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080

# 3. Connect Claude Code
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=orochi
claude --model orochi
```

---

## System Architecture

```mermaid
flowchart LR
    A["Claude Code / OpenAI / Web UI"] --> B["Continuous Batching Scheduler (--slots 1..16)"]
    B --> C["Batched Native MTP Drafter (1 pass for all users)"]
    C --> D["Sparse-MoE Trunk (AVX-512 VNNI / AVX2 / NEON)"]
    D --> E["3-Tier Cruise Control KV Cache (Hot FP16 / Warm Q8 / Cold Q4)"]
    E --> B
```

- **Zero GPU dependency:** Pure C++17 (`-fno-rtti`, `-Wall -Wextra -Werror`) enforced by a 38-node acyclic include DAG (`make check-arch`).
- **Hardware-to-Model Bridge Probing (`orochi-cpu probe <model.gguf>`):** Measures true L3-bypassed DRAM bandwidth, NUMA topology, and SSD read latency, inspects GGUF active bytes/token in `<50 ms`, and prints an upfront `PASS` / `MARGINAL` / `UNDER-SPEC` verdict against a `>= 20 tok/s` floor.
- **Universal across model families:** Drives routing, quantization, chat templates, and speculative heads (`MTP`, `DFlash2`, `EAGLE-3`, `N-gram`) from GGUF metadata and tensor shapes via `cpu_arch_profile.hpp` (zero model-name branches).
- **One binary, three APIs:** Native Anthropic `/v1/messages` (Claude Code drop-in), OpenAI `/v1/chat/completions`, Ollama `/api/*`, plus built-in Web UI.

---

## Verified Pure-CPU Setups (`0 GB VRAM`)

| Setup | Model | Hardware | RAM Used | Decode Speed |
| :--- | :--- | :--- | :---: | :---: |
| **Consumer 32 GB Desktop (`Qwen4`)** | `Qwen4-35B-A3B` (`UD-Q4_K_M`) + auto `DFlash2` (`0 B RAM` Engram) | Retail 12-core AMD Ryzen 9 7900X (`63.1 GB/s` DDR5, AVX-512 VNNI) | **`20.8 - 22.1 GiB`** (fits 32 GB PC) | **35.1 - 39.6 tok/s** solo (sustained to `20.5K` ctx, `192 tok/s` prefill) |
| **Qwen4-35B-A3B (`UD-Q4_K_M`)** | `Qwen4-35B-A3B` + auto `DFlash2` (`0 B RAM` Engram) | EPYC 7763 (`91.8 GB/s` RAM, AVX2, `$0.25/hr`) | **`20.84 GiB`** | **30.8 - 37.8 tok/s** solo<br />**39.6 tok/s** 4-user agg |
| **Qwen4-35B-A3B (`Q8_0`)** | `Qwen4-35B-A3B` FULL `Q8_0` + auto `DFlash2` | EPYC 7763 (`91.8 GB/s` RAM, `0 B RAM` Engram) | **`33.35 GiB`** (vs `56.3 GiB` on disk) | **29.1 tok/s** solo (incl. 2.7K coding prompt)<br />**28.2 tok/s** 4-user agg |
| **106B Pure CPU** | `GLM-4.5-Air` (`UD-Q4_K_XL` + embedded MTP) | 48-core Zen 5 EPYC (`$0.67/hr` slice) | `63.1 GiB` | **25 - 30 tok/s** solo<br />**22 tok/s x2** (`42.4` total) |
| **32 GB Desktop (`Qwen3.6`)** | `Qwen3.6-35B-A3B` (+ 1-tap MTP) | Retail Ryzen 9 9950X (12 cores, dual-ch DDR5) | `~21 GB` | **32 - 36 tok/s**<br />(`32 tok/s` @ 10K ctx) |

---

## How We Made Pure CPU Fast

- **4-row & Zero-HSum AVX-512 VNNI + 3-ISA `IQ4_XS` / `IQ4_NL` SIMD kernels:** Reads quantized weight blocks from RAM once and multiplies multiple active tokens simultaneously inside vector registers (0-ULP bit-exact parity; `37.5x` single-core speedup on Unsloth `IQ4_XS` Dynamic Quants).
- **Zero-RAM `blk.1` Engram (`pread_exact`) & 4-Stream Hyper-Connections:** Leaves multi-gigabyte Shard 2 Engram tables (`10.7 - 20.3 GiB`) unmapped on disk, reading only the active 2/3-gram rows per token so `Qwen4-35B-A3B` fits cleanly inside 32 GB consumer RAM (`20.84 GiB` peak RSS for `UD-Q4_K_M`, `33.35 GiB` for full `Q8_0`).
- **Auto-Attached `CpuDFlashDrafter` + `ThroughputGovernor`:** Automatically discovers sibling `*dflash*.gguf` block-diffusion drafters (`K=7`, `73 - 80%` acceptance) and dynamically picks the optimal `K` per step on sparse MoE models (`+25%` to `+43%` faster than fixed `K=7` by avoiding cold-expert DDR misses).
- **139 fewer multi-core barriers per token:** Fused L1-hot Stage-1 quantization, single-socket contiguous expert streams, and removed redundant tiny-vector thread wakeups.
- **Batched multi-user speculation (`MTP` & `DFlash2`):** Packs all active users through the prediction head and MoE trunk in shared memory passes instead of shutting speculation off when a second user joins.
- **Cruise Control O(1) KV attention (`--cruise`, default ON > 8K):** Keeps attention sinks, the last 4,096 tokens exact, and scores older 4-bit cold pages using per-dimension `[min, max]` key bounds (top-24 pages) so speed stays flat at long context.
- **Startup Auto-Tuner (`--auto-tune`):** Detects container CPU quotas and measures real RAM bandwidth at startup to pick the best worker thread count automatically.

---

## Multi-User & Multi-Agent Throughput (`GLM-4.5-Air 106B`, `0 GB VRAM`)

Measured live on the 48-core Zen 5 EPYC slice (`256` tokens/user, `temp = 0.0`, default flags, `62.8 GB` RAM):

| Concurrent Load | Before Tuning | Now (Default Flags) | Combined | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **1 user (short)** | 25.8 tok/s (MTP off) | **32.05 tok/s** (MTP on) | **32.05 tok/s** | `1.24x` net MTP speedup, byte-exact |
| **2 users (cold)** | 14.9 tok/s avg | **20.6 tok/s avg** (`18.3` / `22.9`) | **32.5 tok/s** wall | `15.7s` vs `22.8s` wall (+45%) |
| **2 users (decode)** | ~15.8 tok/s avg | **22.2 tok/s avg** (`21.3` / `23.1`) | **42.4 tok/s** | `512` tok in `12.1s`, `~2.8` tok/pass |
| **3 users (decode)** | ~11.5 tok/s avg | **14.8 tok/s avg** (`14.4` / `15.4` / `14.6`) | **43.0 tok/s** | `768` tok in `17.9s`, `2.5` tok/pass |
| **4 users (short)** | 10.6 - 11.2 tok/s | **10.6 - 11.2 tok/s** | **41.4 tok/s** | `1,024` tok in `24.8s`, `63.0 GB` RAM |

- **Heavy real-world load:** Two concurrent long prompts building to `14K` context under Cruise Control balance cleanly at **16 tok/s each**.
- **Hardware scaling:** 2, 3, and 4 users all level off at **~42 - 43 tok/s combined** because this half-socket slice caps at `235 - 260 GB/s` of DDR5 bandwidth. Scale to more memory channels (full 12-channel socket or dual-socket) to raise per-agent speed for larger agent pools.

---

## Public Reference Points (Cited Sources)

These are public reference benchmarks on different host CPUs, RAM, and GPU offload setups (not same-box head-to-head runs), cited directly so readers can click through and compare:

| Setup (`GLM-4.5-Air 106B`) | Hardware & Mode | Measured Decode Speed | Source / Notes |
| :--- | :--- | :---: | :--- |
| **`llm-benchmark.de`** | CPU-only (`0 GB VRAM`) | **2.1 tok/s** | [llm-benchmark.de comparison](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware) |
| **`llm-benchmark.de`** | RTX 5070 Ti (16 GB) + CPU offload | **9.9 tok/s** | `19.0s` TTFT ([llm-benchmark.de](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware)) |
| **`llm-benchmark.de`** | RX 7900 XTX (24 GB) + CPU offload | **9.1 tok/s** | [llm-benchmark.de comparison](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware) |
| **`llm-benchmark.de`** | RTX 3090 Ti (24 GB) + CPU offload | **20.8 tok/s** | [llm-benchmark.de comparison](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware) |
| **`ik_llama.cpp` Issue `#898`** | CPU-only (`0 GB VRAM`) | **~4 tok/s** | [ik_llama.cpp Issue #898](https://github.com/ikawrakow/ik_llama.cpp/issues/898) |
| **OROCHI-CPU `v0.4.2`** | 48-core Zen 5 EPYC, Pure CPU (`0 GB VRAM`) | **25 - 30 tok/s** solo | `22 tok/s x2` concurrent · `144/164` HumanEval |

---

## Verified Quality & Honest Limits

- **HumanEval (164/164, pass@1, greedy):** **144 / 164 (87.80%)** solo/4-slot ([JSON](./benchmarks/glm45_air_epyc9655_cpu_humaneval_164.json)). Simultaneous 2-user full HumanEval (`328` runs): **141/164** and **140/164**, flat `66.84 GB` RAM, zero crashes ([JSON](./benchmarks/glm45_air_2user_concurrent_humaneval_164x2.json)).
- **MTP byte-exact proof:** Same 320-token greedy output with MTP ON (`32.05 tok/s`, `2.48` tok/pass) and MTP OFF (`25.84 tok/s`, `1.00` tok/pass), identical `1,233`-byte SHA-256 (`93b8dab2cc8beb68...151cc59b`). Net gain is **1.24x**.
- **Long-context RAM & approximate caveat:** At `61K` context, total RAM stays at `67.57 GB` (`5.1 GB` KV, `22.6 tok/s`). On a `35K` needle test with Cruise Control ON, 3 of 4 fields matched verbatim and **6/8 checksum chars** matched. Cruise Control is **approximate** long-context attention; pass `--no-cruise` when you need exact attention over every older token.
- **Native window:** Engine KV defaults to `262K` (up to `1M`), but do not expect quality beyond a model's trained context (`131K` for `GLM-4.5-Air`).

---

## Optional Code Verifier (`--compile`, OFF by Default)

- **Default:** `Compile: Off` in Web UI and CLI (`--compile true|false` or `--verify true|false`).
- **Pros:** Catches basic syntax/compile errors in standalone solo chat snippets (`--verify-max-patches N` for bounded repair).
- **Cons / Safety:** Runs child compilers in a temp directory with a timeout, **not** an OS container or seccomp sandbox. Keep it **OFF** for untrusted prompts, shared servers, or when using Claude Code / Cline (which already build inside your repo).
