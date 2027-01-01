# OROCHI-CPU: Pure-CPU Sparse-MoE Inference

`orochi-cpu` is a standalone C++17 inference engine and HTTP server for Sparse Mixture-of-Experts (MoE) language models. It runs entirely on the CPU with 0 GB of VRAM and zero GPU driver dependencies (no CUDA, no Vulkan, no Metal).

This page explains why we built it, what real hardware it runs on, how the internals work, and how to run it yourself.

---

## Why build a pure-CPU MoE engine?

Dense models scale poorly on CPUs because every generated token has to read the entire weight file from RAM. A 70B dense model at 4-bit quantization is around 40 GB of weights, and reading 40 GB per token on desktop DDR5 means waiting half a second per token.

Sparse MoE models break that bottleneck. Most of the parameters sit idle on any given token:

- `GLM-4.5-Air` has 106B total parameters (~63.1 GiB in `UD-Q4_K_XL`), but the router only activates 12.8B parameters per token.
- `Qwen3.6-35B-A3B` has 35B total parameters (~21 GB), and only activates 3B parameters per token.

System RAM is cheap and plentiful compared to GPU VRAM. Storing 64 GB or 128 GB of weights in DDR5 is routine on a normal PC or a cheap rented CPU node. As long as the CPU can stream the small active slice of weights fast enough per token, you get usable interactive speeds without fighting over GPU availability or paying GPU hourly rates.

There is also a practical operational benefit: `orochi-cpu` compiles into a single static-friendly binary with standard `g++` or `clang++` and `-pthread`. No driver mismatches, no kernel modules, and no vendor SDKs to debug on headless Linux boxes.

---

## Two verified setups

Token generation on CPU is mostly bound by memory bandwidth: how many gigabytes per second your RAM channels can feed into the CPU cores. Rather than throwing a wall of synthetic microbenchmarks at you, here are the two real machines we run and test on every day.

| Setup | Hardware | Model | RAM Used | Decode Speed |
| :--- | :--- | :--- | :---: | :---: |
| **Desktop CPU** | AMD Ryzen 9 9950X, 32 GB DDR5, 0 GB VRAM | `Qwen3.6-35B-A3B` (35B total / 3B active) + 1-tap MTP | ~21 GB | **32-36 tok/s** |
| **48-Core EPYC CPU** | AMD EPYC 9655 single-socket slice, 108 GiB DDR5, 0 GB VRAM ($0.668/hr on Vast.ai) | `GLM-4.5-Air` (106B total / 12.8B active, Unsloth `UD-Q4_K_XL`, embedded MTP) | 63.1 GiB | **25-30 tok/s** |

### The honest bandwidth math

On a standard desktop motherboard, you have 2 channels of DDR5 delivering roughly 80 GB/s of real-world memory bandwidth. For a 3B-active model like `Qwen3.6-35B-A3B`, each token only needs to stream a small amount of quantized weights, so dual-channel DDR5 has plenty of headroom and runs comfortably at 32-36 tok/s (around 32 tok/s sustained even at 10,000 tokens of context).

If you put a 12.8B-active model like `GLM-4.5-Air` onto that same dual-channel desktop (assuming you had 96 GB of RAM), the physics catches up with you: reading 12.8B active weights across 80 GB/s of bandwidth caps single-token decode around 11-16 tok/s even with speculative decoding helping.

Moving to a 48-core AMD EPYC 9655 slice solves that because server CPUs have wide multi-channel DDR5 memory controllers. You get 108 GiB of RAM, the full 63.1 GiB `GLM-4.5-Air` model stays 100% resident in RAM with its embedded MTP head, and decode lands at 25-30 tok/s. Best of all, this is just a cheap half-socket CPU slice under $1/hr with no GPU waitlists.

---

## How the engine actually works under the hood

The whole codebase is organized as a strict 33-file acyclic dependency graph (checked automatically by `make check-arch`) with `-fno-rtti` and zero virtual calls inside the inner layer, head, or SIMD loops. Four mechanisms do most of the heavy lifting:

### 1. Direct quantized SIMD matmul (AVX-512 VNNI, AVX2, ARM64 NEON)

A naive CPU engine dequantizes 4-bit or 8-bit weights into temporary FP32 buffers before multiplying them. That wastes cache capacity and burns memory bandwidth.

`orochi-cpu` keeps weights in their packed GGUF quantized formats (`Q4_K`, `Q6_K`, `Q8_0`, `IQ` quants) and runs dot products directly on the quantized blocks using hand-written AVX-512 VNNI, AVX2+FMA, or ARM64 NEON kernels. On Zen 5 and newer Intel CPUs with AVX-512 VNNI, 8-bit integer multiply-accumulate instructions chew through the inner loops fast enough that we stay right up against RAM bandwidth. At startup, `--auto-tune` briefly measures your machine's memory bandwidth, thread barrier overhead, and container cgroup CPU quota to pick the thread count automatically instead of blindly spawning threads on every hyperthread.

### 2. Embedded native MTP speculative decoding (exact greedy parity)

Reading 12.8B active weights from RAM to produce 1 token amortizes better when you verify multiple candidate tokens in a single batched pass, because shared dense weights and reused experts stay hot in CPU cache. On a sparse MoE model, batched verification still activates more routed experts per pass, so real net speedup is more modest than dense-model theory (1.24x measured on `GLM-4.5-Air` below), while remaining free of quality loss.

`orochi-cpu` uses a single `UniversalSpecHeadDrafter` driven by GGUF metadata (no hardcoded model-name branches) to run Multi-Token Prediction (MTP) heads. On `GLM-4.5-Air`, that MTP layer (`blk.46.nextn`) is already embedded inside the GGUF file. On `Qwen3.6-35B-A3B`, you pass the companion MTP file via `--draft`.

Each step, the lightweight 1-layer head guesses the next K tokens, and the main model verifies all K tokens in one batched forward pass. Any draft token that matches the main model's distribution is accepted immediately; the first mismatch is discarded and replaced by the main model's exact token, and the KV cache rolls back cleanly. Under greedy decoding (`--temp 0.0`), the output token sequence is bit-for-bit identical to running with `--no-spec`.

### 3. 3-tier lazy KV cache (FP16 -> 8-bit Q8_0 -> 4-bit Q4_0)

Allocating a full 256K-token FP16 KV cache upfront would eat tens of gigabytes of RAM before you even send a prompt. Instead, the KV cache is paged in 64-token blocks and allocated lazily as tokens arrive:

- **Hot tier (FP16):** The first 64 tokens (the attention sink page) and the most recent 512 tokens stay uncompressed in FP16 so active decode and speculative rollbacks are exact.
- **Warm tier (8-bit `Q8_0`):** Older tokens up to 32K compress down to symmetric group-32 8-bit integers (about 1.88x smaller than FP16). The attention kernel reads `Q8_0` directly via SIMD, and the old FP16 buffer is freed immediately so OS RSS drops.
- **Cold tier (4-bit `Q4_0`):** Tokens beyond 32K compress down to group-32 4-bit nibbles (about 3.56x smaller than FP16) alongside per-dimension FP16 min/max key bounds per 64-token page for upper-bound relevance scoring.

A checkpoint fence prevents pages from transitioning tiers while speculative lookahead is in flight, so rejected draft tokens always roll back cleanly.

### 4. Cruise Control O(1) bounded attention (`--cruise`)

Even with a compressed KV cache, scanning every historical token on every single decode step gets linearly slower as the conversation grows. When `--cruise` is enabled (on by default once context passes 8,192 tokens, configurable with `--cruise-tokens`), attention switches to a bounded working set:

1. The initial attention sink tokens (so attention scores stay stable).
2. The exact recent 4,096 tokens.
3. The top-24 most relevant older pages, picked using per-dimension min/max key bounds (so a single important fact inside a page cannot be drowned out by surrounding filler).

This keeps decode time per token flat at long context lengths.

One honest caveat on context length: the engine's KV store defaults to 262,144 tokens (`--ctx 262144`) and can be configured up to 1M tokens, but **engine capacity is not the same as model training length**. `GLM-4.5-Air` has a native context window of 131K tokens. The engine will happily store past 131K without crashing, yet you should expect quality to degrade if you push any model beyond the context length it was actually trained on.

---

## Big-Context & Multi-User Verification Receipts

Live verification runs on the 48-core Zen 5 EPYC node (`GLM-4.5-Air`, `UD-Q4_K_XL`, 0 GB VRAM):

### Long-context behavior and HumanEval quality

- **Official OpenAI HumanEval (164/164, pass@1, greedy temp 0.0, thinking off, compile off):** **144 / 164 (87.80%)** across 26,559 generated tokens in 980.7s wall time (**27.08 tok/s** wall aggregate across 4 concurrent slots). Full per-problem receipts: [`glm45_air_epyc9655_cpu_humaneval_164.json`](./benchmarks/glm45_air_epyc9655_cpu_humaneval_164.json) and [`glm45_air_epyc9655_cpu_humaneval_164.csv`](./benchmarks/glm45_air_epyc9655_cpu_humaneval_164.csv).
- **Large code generation (34K total context):** `10,081` prompt tokens + `24,000` generated tokens (**34,081** total) sustained **23.55 tok/s** (2.65 tok/pass) on pure CPU.
- **35K Needle-in-a-Haystack with min/max Cruise Control (`34,957` prompt tokens):** Total RAM stayed at **66.18 GB** (**3.7 GB** KV cache, 1.71x compression, 2,368 cold 4-bit tokens active), Cruise Control active. It recovered 3 of 4 fields verbatim (`KESTREL-7429`, port `19483`, `Elena Vance`), but got **6/8 checksum characters correct** (`B9F4-8801` instead of `B9F4-8812`). That is an honest limit: Cruise Control (top-24 pages) plus 4-bit cold KV is **approximate** long-context attention, not exact lossless recall. Pass `--no-cruise` if your workload requires exact attention over every older token.
- **61K KV footprint check (`61,174` prompt tokens):** Total RAM stayed at **67.57 GB** (**5.1 GB** KV cache, 2.15x compression, 28,608 cold 4-bit tokens) with **22.60 tok/s** decode (2.84 tok/pass).

### Speculative MTP vs. non-speculative greedy parity

Same prompt (`59` prompt tokens -> `320` generated tokens, `temperature = 0.0`, `enable_thinking = false`, `compile = false`):

| Mode | Prompt / Gen Tokens | TTFT | Wall Time | Avg Tokens / Pass | Decode Speed | Output SHA-256 (1,233 bytes) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **MTP ON** (embedded `blk.46.nextn`, `K=2`) | 59 / 320 | 0.88 s | 10.835 s | 2.48 | **32.05 tok/s** (**1.24x**) | `93b8dab2cc8beb68...151cc59b` |
| **MTP OFF** (`--no-spec`) | 59 / 320 | 0.73 s | 13.072 s | 1.00 | **25.84 tok/s** (1.00x) | `93b8dab2cc8beb68...151cc59b` |

Net speculative speedup on this CPU is **1.24x** (32.05 vs 25.84 tok/s): each `K=2` verification pass keeps 2.48 tokens on average while costing roughly 2x a normal single-token pass due to extra active MoE experts. Both runs produced the **exact same 1,233 bytes** (`sha256` match: `93b8dab2cc8beb68a5a5b8d46cd06548ff67e1bc687395d421530ed1151cc59b`).

### Multi-user continuous batching (`--slots`)

Continuous batching packs multiple active requests (and their batched speculative drafts from the built-in prediction head) into one shared memory pass across the model weights. Below are live measurements on the 48-core Zen 5 EPYC slice (`GLM-4.5-Air`, `UD-Q4_K_XL`, `0 GB VRAM`, `62.8 GB` RAM, `temperature = 0.0`, default flags, `256` tokens per user):

| Concurrent Load | Before Batched Spec & Kernel Tuning | After (Default Flags) | Combined Throughput | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **1 user (short)** | 25.8 tok/s (MTP off) | **32.05 tok/s** (MTP on) | **32.05 tok/s** | `1.24x` net MTP gain, byte-exact greedy parity |
| **2 users (cold prompts)** | 14.9 tok/s avg (`22.8s` wall) | **20.6 tok/s avg** (`18.3` / `22.9`, `15.7s` wall) | **32.5 tok/s** wall | +38% per user, +45% wall throughput, byte-exact |
| **2 users (pure decode)** | ~15.8 tok/s avg (`31.6` combined) | **22.2 tok/s avg** (`21.3` / `23.1` each) | **42.4 tok/s** | `512` tokens in `12.07s`, `~2.8` tok/pass |
| **3 users (cold + warm)** | 11.5 tok/s avg (`30.5` combined) | **14.0 tok/s avg** (`19.5s` wall) | **39.3 tok/s** wall | +29% combined wall throughput |
| **3 users (pure decode)** | ~11.5 tok/s avg (`~34.5` combined) | **14.8 tok/s avg** (`14.4` / `15.4` / `14.6`) | **43.0 tok/s** | `768` tokens in `17.86s`, `2.5` tok/pass |
| **4 users (short)** | 10.6 - 11.2 tok/s each | **10.6 - 11.2 tok/s** | **41.4 tok/s** | `1,024` tokens in `24.75s`, `62.97 GB` RAM |

Under heavier real-world load (two simultaneous long prompts building toward `14K` context on both slots with Cruise Control active), both streams balance cleanly around **16 tok/s each**.

Notice that 2-user (`42.4 tok/s`), 3-user (`43.0 tok/s`), and 4-user (`41.4 tok/s`) all level off around **42 to 43 tok/s combined** on this half-socket slice. That is the real physical memory bandwidth ceiling of this particular box (measured at `235 - 260 GB/s` off-cache DDR5 read). How you split that budget is up to your workload: one user, two users, or several coding agents hammering the server at once. If your team runs many heavy coding agents in parallel and wants higher per-agent decode speed, scale up the host's memory channels and bandwidth (for example a full 12-channel socket or dual-socket server).

We also ran a full two-user simultaneous OpenAI HumanEval stress run (`164 x 2 = 328` completions, User 1 running `0 -> 163` while User 2 ran `163 -> 0` concurrently, `max_tokens = 768`): **141/164 (85.98%)** and **140/164 (85.37%)** across `53,829` generated tokens with RAM frozen flat at `66.84 GB` and zero leaks or crashes ([`glm45_air_2user_concurrent_humaneval_164x2.json`](./benchmarks/glm45_air_2user_concurrent_humaneval_164x2.json)).

---

## Optional Local Code Verifier (`--compile` / `--verify`)

`orochi-cpu` includes an optional local code verifier that is **OFF by default** (the Web UI toggle starts as **`Compile: Off`**). You can control it explicitly from the CLI with `--compile true|false` or `--verify true|false` (both flags are aliases for the same setting; `--no-compile` and `--no-verify` also turn it off).

### What it does

When enabled, after the model finishes a reply containing fenced code blocks, the server writes the extracted files into a temporary directory, runs the local compiler or interpreter (for example `python3`, `g++`, `rustc`, `go`, `node`) with a hard wall-clock timeout, and checks whether the snippet compiles and passes basic execution. If you also set `--verify-max-patches N` (default `0`), it can feed compiler errors back into the model for bounded repair attempts.

### Why it is OFF by default

An inference server should never silently execute code generated by an LLM on your machine unless you explicitly ask it to.

**Important security caveat:** The verifier runs child processes inside a temporary directory with a timeout. It is **not** a full OS security sandbox or container. There is no seccomp filter, no container runtime, and no filesystem or network namespace isolation. Leave it OFF whenever you serve untrusted users, untrusted prompts, or shared endpoints.

### Pros and Cons

| Pros (when to turn it ON) | Cons (when to leave it OFF) |
| :--- | :--- |
| Catches obvious syntax, import, and type errors in standalone single-file snippets during local solo chat. | Runs generated code directly on the host OS in a temp directory with a timeout, NOT inside a VM, container, or seccomp sandbox. |
| Helpful for quick offline prototyping when using the built-in Web UI without an external editor or agent. | Redundant (and adds latency) when using coding agents like Claude Code, Cline, or OpenCode, because those tools already run builds and tests inside your real repository with your real toolchain. |
| Bounded with `--verify-max-patches` so it will not loop forever on a broken snippet. | Cannot see external repo dependencies, private packages, or custom build scripts, so valid repo-specific code can trigger false compiler failures. |

---

## Quick Start

### 1. Build `orochi-cpu`

From the root of the repository (requires only `g++` or `clang++` with C++17 support and `make`):

```bash
make orochi-cpu
make check-arch
make test-cpu
```

### 2. Run on Desktop CPU (`Qwen3.6-35B-A3B`, 32 GB RAM, 0 GB VRAM)

```bash
./build/orochi-cpu serve ./Qwen3.6-35B-A3B.gguf \
  --draft ./qwen36_mtp.gguf \
  --auto-tune --cruise --slots 4 --port 8080
```

### 3. Run on 48-Core EPYC CPU (`GLM-4.5-Air`, 108 GiB RAM, 0 GB VRAM)

`GLM-4.5-Air` (`UD-Q4_K_XL`) already includes its embedded `blk.46.nextn` MTP layer, so no `--draft` flag is needed:

```bash
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf \
  --auto-tune --cruise --slots 4 --port 8080
```

Useful optional flags:
- `--compile true|false` / `--verify true|false`: defaults to `false` (Web UI `Compile: Off`); pass `--compile true` only if you want local temp-dir compile checks on trusted solo prompts.
- `--no-cruise`: disable bounded attention and run full attention over all stored KV tokens.
- `--threads <N>`: override `--auto-tune` with a fixed worker thread count.
- `--no-spec`: disable speculative decoding for baseline testing.
- `--ctx <N>`: set maximum context window per slot (defaults to `262144`; match to your model's native window if you want tighter caps).

### 4. Connect coding agents

The server exposes both native Anthropic `/v1/messages` (including `/v1/messages/count_tokens`, tool calling, and SSE streaming) and OpenAI-compatible `/v1/chat/completions` on the same port.

**Claude Code:**

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=orochi
claude --model orochi
```

**OpenAI-compatible tools (Cline, OpenCode, Aider, curl):**

Point the base URL to `http://127.0.0.1:8080/v1`, set any non-empty API key (such as `orochi`), and use `orochi` as the model name:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer orochi" \
  -d '{
    "model": "orochi",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C++17."}],
    "temperature": 0.0
  }'
```
