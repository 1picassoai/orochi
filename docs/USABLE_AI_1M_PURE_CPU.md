**English** | [Deutsch](./USABLE_AI_1M_PURE_CPU_de.md) | [日本語](./USABLE_AI_1M_PURE_CPU_ja.md)

# Usable AI for Everyone: 8/8 First-Pass TypeScript Coding at 45.5 tok/s and 1,000,049 Context Tokens on Pure CPU (`0 GB VRAM`)

> **Hardware:** Retail 12-core desktop **AMD Ryzen 9 7900X** (Zen 4, AVX-512 VNNI, DDR5, `0 GB VRAM`)  
> **Engine:** **OROCHI-CPU `v0.4.3`** (Pure C++17 single binary, Apache-2.0, zero Python, zero CUDA)  
> **Model:** `Qwen4-35B-A3B-Fable-5-Coding-Distilled` (`Q4_K_M`, `20.49 GiB` + `10.73 GiB` zero-RAM SSD Engram + `229 MiB` DFlash2 drafter)

Most CPU inference demos show a toy Fibonacci function at 8 tokens per second and call it a day. That is not usable AI.

For `OROCHI-CPU v0.4.3`, we set two harder, real-world engineering bars on a single **12-core consumer desktop CPU (`0 GB VRAM`)**:

1. **Can it pass an everyday production TypeScript coding + Jest test-suite spec on Pass 1 with zero hints and zero compiler retries?**
2. **Can our lazy paged QSA sparse-attention KV engine climb all the way to `1,000,000` context tokens on a desktop CPU, recall needles verbatim from 1 million tokens back, and stay under 30 GB of RAM with zero swap?**

Below are the exact measured receipts, including the honest tradeoffs and numbers that hurt.

---

## 1. Everyday Coding Proof: TypeScript Bank-CSV + 24 Jest Tests (`8/8` Pass 1 at `45.5 tok/s`)

We ran an everyday TypeScript engineering task (Bank CSV export parser + summary engine + Jest suite, zero hints, zero retries, `temperature: 0.0`, `Think: OFF`):

- **Strict constraints:** TypeScript `strict`, zero `any`, zero external dependencies, integer pence arithmetic (no `parseFloat` or `Number(...)` on decimal strings), exact RFC-style quoted CSV handling (`""` escapes, commas inside quotes), real calendar leap-year validation, strict error precedence (`unterminated quote` > `expected 4 fields` > `invalid date` > `invalid amount`), CRLF + blank-line numbering, 7 worked examples, and `>= 20` Jest tests.
- **Note on prior benchmarks:** An earlier, harder async job-queue Jest spec scored `4/8` on Pass 1 (`7/8` after targeted feedback) on base `Qwen4-35B-A3B`. The `8/8` first-pass result below is specifically on the **TypeScript Bank-CSV (+ 24 Jest tests)** prompt running on the coding distill (`Qwen4-35B-A3B-Fable-5-Coding-Distilled`).

### Measured Results (`0 GB VRAM`, Ryzen 9 7900X)

| Metric | Pass 1 (`Think: OFF`) | Pass 1 (`Think: ON`, Unbounded) |
|---|---|---|
| **Decode Speed** | **`45.49 tok/s`** | `37.60 tok/s` |
| **Prefill Speed** | **`259.92 tok/s`** (`6.76 s` TTFT) | `257.92 tok/s` (`6.81 s` TTFT) |
| **Speculative Drafter (`DFlash2`)** | **`5.43 tok/pass`** (`80.4%` acc) | `4.48 tok/pass` (`66.2%` acc) |
| **Output / Wall Time** | `4,636` tokens in **`108.8 s`** | Exhausted `8,192` tok inside `<think>` (`0` final code) |
| **`tsc --strict --noEmit` (TS 5.9.3)** | **PASS (`0` errors, `0` `any`, `0` `parseFloat`)** | N/A |
| **Model's Own Jest Suite (`ts-jest`)** | **`24 / 24` PASSED (`100%`)** | `0 / 0` |
| **Independent 12-Test Spec Audit** | **`12 / 12` PASSED (`100%`, all 7 worked examples)** | `0 / 12` |
| **Independent Code-Review Score** | **`8 / 8`** ("clean and correct on every worked example, solid tests, honest self-check") | `0 / 8` |

**Honest takeaway:** With `Think: OFF`, a 3B-active-parameter model on a 12-core desktop CPU wrote 392 lines of strict TypeScript + 24 passing Jest tests in under 2 minutes at **`45.5 tok/s`**. With unbounded `Think: ON` and an 8K cap, the model over-thought inside `<think>` and ran out of tokens before emitting code, which is why `OROCHI-CPU` defaults to `Think: OFF` and lets users toggle thinking only when needed.

---

## 2. Climbing to `1,000,049` Context Tokens on Pure CPU (`0 GB VRAM`)

Next, we ran a single continuous, delta-cached multi-turn session (`64K -> 128K -> 256K -> 500K -> 1,000,049` tokens) over a varied technical corpus on the exact same 12-core **AMD Ryzen 9 7900X (`0 GB VRAM`)**.

At Stage 1 (around token `500`), we planted `NEEDLE_ALPHA = "KATANA-64K-7741"`, plus a fresh unique needle at each subsequent stage (`BETA`, `GAMMA`, `DELTA`, `OMEGA`).

### Complete 5-Stage Measured Receipts

| Stage | Total Context | Cached Reuse | Delta Prefill | Prefill Speed | Stage TTFT | Decode Speed | `DFlash2` (`tok/pass`) | Resident RAM | KV Cache (`Hot / Cold / Ratio`) | Needles Recalled (Stage) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **64K** | `64,058` | `0` (cold) | `+64,058` | `184.2 tok/s` | `5.8 min` | **`21.62 tok/s`** | `2.29x` | `21.35 GiB` | `558 MB` (`32.8K / 31.4K / 2.30x`) | **`1/1` verbatim** (`ALPHA`) |
| **128K** | `127,889` | `64,170` (`100%`) | `+63,719` | `160.2 tok/s` | `6.6 min` | **`28.96 tok/s`** | `3.57x` | `21.97 GiB` | `939 MB` (`32.8K / 95.2K / 2.69x`) | **`2/2` verbatim** (`ALPHA`, `BETA`) |
| **256K** | `255,940` | `128,021` (`100%`) | `+127,919` | `140.2 tok/s` | `15.2 min` | **`28.27 tok/s`** | `4.08x` | `22.74 GiB` | `1,683 MB` (`32.8K / 223.3K / 2.99x`) | **`3/3` verbatim** (`ALPHA`, `BETA`, `GAMMA`) |
| **500K** | `499,998` | `256,095` (`100%`) | `+243,903` | `113.2 tok/s` | `35.9 min` | **`18.17 tok/s`** | `3.41x` | `24.81 GiB` | `3,103 MB` (`32.8K / 467.3K / 3.16x`) | **`2/2` verbatim** (`ALPHA`, `DELTA`) |
| **1M** | **`1,000,049`** | `500,131` (`100%`) | `+499,785` | `82.0 tok/s` | `101.6 min` | **`9.63 tok/s`** | `3.24x` | **`27.48 GiB`** (`27.53 GiB` peak) | **`6,009 MB`** (`32.8K / 967.2K / 3.26x`) | **`2/2` verbatim** (`ALPHA`, `OMEGA`) |

### What Matters (Honest Engineering Tradeoffs Included)

1. **Exact Needle Recall Through 1 Million Tokens:** Across all 5 stages, **`10 / 10` total tested needles** were returned verbatim (`1/1` at `64K`, `2/2` at `128K`, `3/3` at `256K`, `2/2` at `500K`, and `2/2` at `1,000,049` tokens). At `1,000,049` tokens, our lazy QSA sparse indexer pulled `KATANA-64K-7741` straight out of `967,232` compressed cold `Q4_0` KV tokens without loss.
2. **Cold 1M Time-to-First-Token (Do Not Hide This):** Because this run climbed in staged delta chunks with `100%` prefix reuse, the **cumulative prefill time across all 1,000,000 tokens was `9,909 seconds` (`2 hours 45 minutes`, averaging `100.9 tok/s`)**. A user pasting `1,000,000` brand-new tokens cold on a 12-core desktop CPU should expect roughly **~2.75 hours** for initial ingestion. Once ingested, follow-up turns reuse `100%` of cached context via Delta-Only Prefix Reuse + FP16 turn checkpoints (`288 ms` TTFT on a typical multi-turn follow-up!).
3. **Memory Footprint (`27.53 GiB` Peak = `29.56 GB`, `0 B` Swap):** Total KV cache at `1,000,049` tokens was only **`6.01 GB`** (`3.26x` compression) and Shard 2 Engram (`10.73 GiB`) pinned **`0 B`** of RAM. On a bare 32 GB Linux machine, `27.5 GiB` (`29.6 GB`) fits with ~2 GB spare; on a 32 GB Windows/macOS desktop with browsers open it is **tight**; on 48 GB or 64 GB RAM it runs with wide headroom.
4. **Speed Scaling Curve:** Decode stays fast through `256K` (`28.3 - 45.5 tok/s`), steps down gracefully to `18.2 tok/s` at `500K`, and holds `9.6 tok/s` at full `1,000,049` tokens (with `DFlash2` still delivering `3.24 tok/pass`).

---

## 3. What Made `v0.4.3` Possible (Engineering Summary)

- **Native Lazy QSA Sparse Attention (`1M` Context):** Lazy FP16 compressed-K index (`0 B` at startup, `640 MiB` max at full `1M`) + page-grouped SIMD `attend_indices_multi_q` across Hot FP16 / Warm Q8_0 / Cold Q4_0 pages (`0.000e+00` bit-exact parity across ARM64 NEON and x86_64 AVX-512 VNNI).
- **AVX-512 VNNI `6x16` `IQ4_XS` + L1-Tiled DeltaNet Prefill:** Unlocked `1.75x` faster lossless cold prefill (`141 -> 246 - 260 tok/s` on 12-core Zen 4) by routing `IQ4_XS` through exact integer `sub_epi32` Zero-HSum VNNI + decoupling `Q5_K` down projections + tiling DeltaNet states in `16 KiB` L1d-resident strips + `pf_chunk = 512`.
- **Delta-Only Multi-Turn Cache + FP16 Turn-Boundary Checkpoints:** Keeps multi-turn prefixes 100% immutable across `Think: Off <-> On` toggles so follow-up turns only read new delta tokens (`288 ms` TTFT instead of re-prefilling history).
- **3-Tier Calibrated Hardware <-> Model Bridge (`orochi-cpu probe`):** Measures L3-bypassed DRAM bandwidth, cgroup effective cores, and GGUF active bytes per token in under a second to give an honest `>= 20 tok/s` verdict before loading a single weight.

---

## 4. Try It Yourself (`0 GB VRAM`)

```bash
# 1. Probe your CPU + model before downloading or serving
./orochi-cpu probe ./Qwen4-35B-A3B-Fable-5-Coding-Q4_K_M-00001-of-00002.gguf

# 2. Serve with 1M lazy QSA context, auto DFlash2, and 0 GB VRAM
./orochi-cpu serve ./Qwen4-35B-A3B-Fable-5-Coding-Q4_K_M-00001-of-00002.gguf \
  --auto-tune --slots 4 --ctx 1048576 --port 8080
```

Built out of pure systems engineering passion. Apache-2.0. Zero CUDA. Zero Python. **Usable AI for everyone.**
