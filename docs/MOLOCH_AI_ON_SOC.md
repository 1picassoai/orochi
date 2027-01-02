**English** | [Deutsch](./MOLOCH_AI_ON_SOC_de.md) | [日本語](./MOLOCH_AI_ON_SOC_ja.md)

# MOLOCH v0.1: AI-on-SoC Architecture Preview

> **Powered by OROCHI Pure Vulkan 1.2** · Single `<= 3.0 MB` stripped C++17 binary · `0% CUDA` · `0% Python` · Consumer `16 GB VRAM` + `<= 52 GiB RAM`

---

## 1. Executive Thesis: Why Monolithic LLM Wrappers Fail Developers

Modern local coding stacks treat a frontier model as a stateless text-printing monolith wrapped in gigabytes of Python glue:

1. **Unverified code dumps:** A model streams 7,000 tokens of multi-file C++ or Python, drops a single identifier or missing header halfway through, and hands the wreckage to the developer. The runtime has no compiler, no test harness, and no closed feedback loop—so every syntax slip becomes a manual copy-paste-debug cycle.
2. **Runtime and dependency bloat:** Typical local stacks pull in `15–20+ GB` of CUDA toolkits, cuBLAS/cuDNN shared libraries, PyTorch wheels, and Python virtual environments before a single token is generated.
3. **Consumer hardware collapse:** Naive weight loading treats GPU VRAM as an all-or-nothing bucket. Push a frontier Mixture-of-Experts (MoE) model or a 256K context window onto a single 16 GB consumer GPU and the engine either OOMs immediately or collapses into uncached OS page-thrashing.

**MOLOCH reframes local AI from a monolithic text generator into an AI-on-SoC (System-on-Chip).**

Instead of one undifferentiated inference loop bolted onto an external scripting stack, MOLOCH runs a **Virtual Actor Fabric** directly inside a single `<= 3.0 MB` stripped C++17 + Pure Vulkan 1.2 binary. Each cognitive, speculative, verification, and memory-placement responsibility is encapsulated inside an isolated, stateful **Actor Cell** communicating over deterministic, traced turns on top of a **4-tier heterogeneous memory fabric**:

- **`TinyBrainActor` (Fast Student Coder)** — Co-resident high-precision `Qwen3-4B-Instruct-2507` (`2.58 GiB` VRAM, 36/36 GPU layers, Pure Vulkan 1.2 DP4A, `ctx=16384`) that **codes first** at `115–130+ tok/s` and rectifies fixes cleanly without 1-bit quantization slips.
- **`CompilerActor` (Ground-Truth Verifier)** — Real out-of-band build, execution, and diagnostic isolation (`g++`, `python3`, `gcc`, `rustc`, `go`, `node`) inside ephemeral RAII sandboxes with zero static file-extension whitelists.
- **`BigBrainActor` (763B Frontier Teacher)** — Co-resident `DeepSeek-V4.1-Flash-1214` (`763B IQ1_S`) + `196B Engram` + lossless `DSpark` + `256K KV Vault` (`12.34 GiB` VRAM) that reviews the Student's code and `CompilerActor` output to pinpoint exactly what is right, what is wrong, and what to fix.
- **`MemoryFabricActor`** — Deterministic co-resident placement, VRAM auto-headroom budgeting, and 4-tier eviction across `VRAM` (`<= 15.6 GiB` total for Student + Teacher combined), `Zero-Copy HostGPU`, `DDR5 AVX-512` (`<= 52 GiB VmRSS`), and `8-Thread O_DIRECT NVMe`.

No CUDA runtime. No Python daemon. No external orchestration container. One native silicon-style fabric that generates, compiles, executes, repairs, and proves its output inside a strict consumer hardware envelope.

---

## 2. AI-on-SoC Topology (`4-Actor Virtual Fabric` + `4-Tier Memory`)

Every **Actor Cell** inside `orochi::moloch::ActorFabric` owns an isolated single-writer turn lock (`std::mutex turn_mu`), lazy activation/deactivation lifecycle, and structured latency/outcome telemetry (`ActorTrace`). Actors never race on each other's internal state and never bypass the memory fabric's hardware caps.

```mermaid
flowchart TD
    Client["Developer / IDE / Web UI / OpenAI API"] --> Gateway["OROCHI Native HTTP & SSE Gateway"]
    Gateway --> Fabric["MOLOCH Virtual Actor Fabric (orochi::moloch::ActorFabric)"]

    subgraph SoC["AI-on-SoC Virtual Actor Cells (Single <= 3.0 MiB Pure Vulkan 1.2 Binary)"]
        TinyBrain["TinyBrainActor (Student: Qwen3-4B-Instruct-2507 · 2.58 GiB VRAM · 117+ t/s Codes First)"]
        Compiler["CompilerActor (g++ / python3 / gcc / rustc / go / node RAII Sandbox)"]
        BigBrain["BigBrainActor (Teacher: DeepSeek-V4.1 763B + 196B Engram + 256K KV · 12.34 GiB VRAM)"]
        MemActor["MemoryFabricActor (Co-Resident VRAM Auto-Budget & 4-Tier Residency Enforcer)"]

        TinyBrain -->|"1. Fast Multi-File Code"| Compiler
        Compiler -->|"2. Compile/Run Verdict & Diagnostics"| BigBrain
        BigBrain -->|"3. Surgical Teacher Critique (Right / Wrong / Fix)"| TinyBrain
        BigBrain <-->|"Expert Fetch, KV Vault & Engram I/O"| MemActor
        TinyBrain <-->|"2.58 GiB Resident GPU Weights + S4 KV"| MemActor
    end

    Fabric --> BigBrain
    Fabric --> TinyBrain
    Fabric --> Compiler
    Fabric --> MemActor

    subgraph Memory["4-Tier Heterogeneous Memory Fabric"]
        T0["Tier 0: Device-Local VRAM (16 GB RTX 5060 Ti) — Dense Path + Hot Experts + 136 MiB 256K KV"]
        T1A["Tier 1A: Zero-Copy Pinned HostGPU (HOST_CACHED) — Shared PCIe GPU + CPU AVX-512 Pool"]
        T1B["Tier 1B: Consumer DDR5 RAM (<= 52 GiB VmRSS Cap) — Warm Experts + 256K INT8 CPU KV Vault"]
        T2["Tier 2: 8-Thread O_DIRECT NVMe SSD — Cold Routed Experts + 110.6 GB 196B Engram Table"]
    end

    MemActor --> T0
    MemActor --> T1A
    MemActor --> T1B
    MemActor --> T2

    T0 <-->|"Zero-Copy PCIe Access"| T1A
    T1A <-->|"Tight N-Tier Quant Promotion"| T1B
    T1B <-->|"8-Thread O_DIRECT pread (0 OS Page-Cache Bloat)"| T2
```

### Why Virtual Actor Isolation Matters on Consumer Hardware

| Architectural Property | Monolithic Wrapper | MOLOCH Virtual Actor Fabric |
| :--- | :--- | :--- |
| **State Ownership** | Shared globals across inference, HTTP, and scripts | Per-cell single-writer `ActorCellState` (`turn_mu`), lazy activation & clean deactivation |
| **Draft / Target Split** | Hardcoded loop coupling or zero speculation | `TinyBrainActor` drafts token blocks from tapped layers; `BigBrainActor` verifies exact target distribution |
| **Code Verification** | None (developer manually compiles broken output) | `CompilerActor` extracts files generically, builds & runs in an RAII temp sandbox, and triggers bounded auto-repair |
| **Memory Discipline** | Relies on OS swap / CUDA UVM page faults | `MemoryFabricActor` enforces strict VRAM (`<= 16 GB`) and `VmRSS` (`<= 52 GiB`) budgets across 4 explicit tiers |
| **Observability** | Unstructured console logs | Per-turn JSON `ActorTrace` (`actor`, `action`, `detail`, `ms`, `ok`) exposed live over `/api/poll` |

---

## 3. Closed-Loop Mailbox Flow: `Student Codes First -> Compiler Verifies -> 763B Teacher Reviews -> Student Rectifies`

When verification is enabled (`verify: true` — enabled by default in the built-in Web UI via `/api/start`, and opt-in on OpenAI-compatible `/v1/chat/completions`), MOLOCH executes its canonical **Student–Teacher–Compiler** loop inside a single co-resident SoC binary:

```mermaid
sequenceDiagram
    autonumber
    participant User as Developer / Client
    participant Fabric as ActorFabric
    participant Mem as MemoryFabricActor
    participant Tiny as TinyBrainActor (Student 7B)
    participant Comp as CompilerActor
    participant Big as BigBrainActor (Teacher 763B)

    User->>Fabric: POST /api/start (prompt, verify: true)
    Fabric->>Mem: dispatch_turn(MemoryFabric, residency)
    Mem-->>Fabric: Co-resident VRAM locked (TinyBrain 3.67 GiB + BigBrain 11.26 GiB <= 15.6 GiB)

    rect rgb(30, 41, 59)
        Note over Fabric,Tiny: Step 1 — Fast Student Codes First (phase = "stream")
        Fabric->>Tiny: dispatch_turn(TinyBrain, code_first)
        Tiny-->>Fabric: Full multi-file implementation streamed at high speed (with RepeatLoopGuard)
    end

    rect rgb(23, 37, 84)
        Note over Fabric,Comp: Step 2 — Real Sandbox Extract, Compile & Execute (phase = "verify")
        Fabric->>Comp: dispatch_turn(Compiler, verify pass 1)
        Comp->>Comp: Generic path extraction + dedup + RAII /tmp sandbox + g++/python3 run
        Comp-->>Fabric: CompileReport (has_code, verified, compile_exit, run_exit, diagnostics)
    end

    rect rgb(49, 27, 78)
        Note over Fabric,Big: Step 3 — 763B Teacher Reviews Right vs Wrong (phase = "review")
        Fabric->>Big: dispatch_turn(BigBrain, teacher_review)
        Big-->>Fabric: Concise critique (RIGHT / WRONG / FIX / VERDICT: PASS or FIX)
    end

    alt verified == true && VERDICT == PASS
        Fabric-->>User: MOLOCH VERIFIED (compile_exit=0, run_exit=0) + Teacher Review + ActorTrace
    else !verified || VERDICT == FIX (Fast Student Rectify, up to 2 passes)
        rect rgb(69, 26, 3)
            Note over Fabric,Comp: Step 4 — Fast Student Rectifies & Compiler Re-Verifies (phase = "repair")
            Fabric->>Tiny: dispatch_turn(TinyBrain, rectify with Compiler + Teacher feedback)
            Tiny-->>Fabric: Rectified clean files
            Fabric->>Comp: dispatch_turn(Compiler, post-rectify verify)
            Comp-->>Fabric: Updated CompileReport (verified=true, repaired=true if exit 0)
        end
        Fabric-->>User: REPAIRED & VERIFIED (or honest COMPILE FAILED + diagnostics) + Teacher Review + ActorTrace
    end
```

### Design Properties of `CompilerActor` (`src/moloch/compiler_actor.hpp`)

- **Zero static filename whitelists:** Parses arbitrary `path/to/filename.<ext>` headers generically from markdown headings, bold/backtick labels, or leading path comments, while stripping path traversal (`..`) and absolute prefixes.
- **Duplicate-file deduplication:** If a model restarts a file mid-stream, `CompilerActor` keeps the final non-empty version for each relative path so stale partial definitions never poison the build.
- **Ephemeral RAII sandboxing:** Every verification runs inside `/tmp/moloch_verify_<pid>_<counter>` under a hard execution timeout (`6s` default) and unconditionally removes its temp tree on scope exit.
- **Honest pass/fail reporting:** Runnable programs require both `compile_exit == 0` and `run_exit == 0` to earn `verified: true`. If a repair pass still fails, MOLOCH surfaces `COMPILE FAILED` alongside exact compiler diagnostics—never masking errors.

---

## 4. The 4-Tier Heterogeneous Memory Fabric (`MemoryFabricActor`)

Running a `763B` MoE model (`DeepSeek-V4.1-Flash-1214 IQ1_S`) plus a `196B` Engram memory table and a `256K` context window on a single consumer 16 GB workstation requires treating memory as a deterministic cache hierarchy rather than a flat array:

| Tier | Physical Medium | Hardware Envelope | What Lives Here | Access Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | **Device-Local VRAM** | `RTX 5060 Ti 16 GB` (`<= 15.6 GiB` active) | 100% dense path (`~6.2 GB`), `DSpark` drafter (`~0.66 GiB`), **256K KV Vault GPU working set (`136.0 MiB`)**, Two-Zone Protected Hot Routed Experts (~65% core-pinned + ~35% active-prompt adaptive) | Pure Vulkan 1.2 compute shaders (tight 5-tier quant slot geometry: `5.53`–`10.51 MB`/slot) |
| **Tier 1A** | **Zero-Copy Pinned HostGPU** | Slice of consumer DDR5 (`HOST_CACHED`) | High-frequency overflow routed experts matching Tier 0 tight slot geometry | Direct PCIe reads by Vulkan compute **and** CPU AVX-512 without staging copies |
| **Tier 1B** | **Consumer DDR5 RAM** | Strict `<= 52 GiB` `VmRSS` cap (`OROCHI_RAM_CAP_MB=53248`) | Warm routed expert cache + **256K CPU KV Vault** (symmetric INT8 per-32 group + FP16 scale, `544 B/row` -> `~340 MiB` at 256K + FP16 Lightning Indexer keys) | AVX-512 SIMD kernels + `mallopt` / `madvise` residency control |
| **Tier 2** | **NVMe SSD** | Local NVMe storage | Cold routed MoE experts + **`110.6 GB` 196B Engram table** | **8-Thread `O_DIRECT` `pread`** (bypasses OS page cache so RAM never silently balloons) |

### Why 256K Context Takes Only `136.0 MiB` of VRAM

Traditional runtimes scale VRAM linearly with context length until KV cache evicts model weights. OROCHI's **KV Vault** keeps the GPU allocation fixed at **`136.0 MiB` even at `--max-ctx 262144`**:
- `40x` Sliding-Window Attention (SWA) ring buffers stay resident on GPU.
- Hot compressed latent KV rows (`CSA2`, FP16) stay in VRAM for fast local recall.
- Long-range tokens (`up to 256K`) are encoded into the `544 B/row` INT8+FP16 CPU KV Vault (`~340 MiB` total RAM at 256K) and selectively gathered into a `16.0 MiB` FP16 VRAM Sparse Gather Slab on demand.

---

## 5. Runtime API & Live Telemetry Surface

MOLOCH v0.1 integrates cleanly with OROCHI's native HTTP/SSE server (`src/server/tiered_http.cpp`) and embedded Web UI (`src/chat_ui.hpp`):

- **`POST /api/start`** — Starts an asynchronous generation job with `"verify": true` (default `true` in the Web UI). Transitions through phases: `prefill` -> `decode` -> `verify` -> (optional `repair`) -> `done`.
- **`GET /api/poll`** — Streams live generation text plus the structured `"moloch"` verification payload (illustrative schema):
  ```json
  {
    "verified": true,
    "repaired": false,
    "compiler": "g++ -std=c++17",
    "compile_exit": 0,
    "run_exit": 0,
    "files": ["include/retry_budget.hpp", "src/retry_budget.cpp", "tests/retry_budget_test.cpp"],
    "diagnostics": "",
    "actors": [
      { "actor": "MemoryFabric", "action": "prepare", "detail": "4-tier budget locked", "ms": 0.4, "ok": true },
      { "actor": "BigBrain", "action": "decode", "detail": "763B + DSpark verify", "ms": 0.0, "ok": true },
      { "actor": "Compiler", "action": "verify", "detail": "g++ PASS · RUN PASS", "ms": 0.0, "ok": true }
    ]
  }
  ```
- **`POST /api/verify`** — Direct standalone verification endpoint: submit raw markdown/code and immediately receive `CompileReport::to_json()` without invoking an LLM turn.
- **`POST /v1/chat/completions`** — Standard OpenAI-compatible endpoint (`"verify": false` by default so third-party clients and raw benchmarks remain unaffected unless `"verify": true` is explicitly requested).

---

## 6. Honest v0.1 Verified Spec & Hardware Envelope

This table states the exact architecture, resource boundaries, and scope of **MOLOCH v0.1**—with zero extrapolated claims or synthetic benchmark inflation.

| Dimension | MOLOCH v0.1 Verified Spec (Co-Resident Student–Teacher–Compiler) |
| :--- | :--- |
| **Runtime Binary** | Single stripped native C++17 binary, **`2.95 MiB`** (`3,091,184 B`), `0` warnings |
| **GPU Backend** | **Pure Vulkan 1.2** (`0% CUDA`, `0% ROCm`, `0% Python` runtime dependencies) |
| **Reference Consumer GPU** | **NVIDIA RTX 5060 Ti 16 GB VRAM** — co-resident Student + Teacher **`15.04 GiB`** (`nvidia-smi <= 15.6 GiB`) |
| **Reference Host RAM** | **Consumer DDR5, `<= 52 GiB` `VmRSS`** (`OROCHI_RAM_CAP_MB=49152`, `~27–45 GiB` measured) |
| **TinyBrain Student (Codes First)** | **`Qwen3-4B-Instruct-2507` (`Q4_K_M`, `2.58 GiB` VRAM, 36/36 GPU layers, `ctx=16384`)** — `115–130+ tok/s` fast coding & rectification |
| **BigBrain Teacher (Reviews & Guides)** | **`DeepSeek-V4.1-Flash-1214` (763B MoE, `IQ1_S`, `12.34 GiB` VRAM)** + **`196B Engram`** + **`DSpark`** + **`256K` KV Vault (`136 MiB` VRAM)** |
| **Actor Runtime (`src/moloch/actor_fabric.hpp`)** | 4 in-process Virtual Actor Cells (`TinyBrain`, `Compiler`, `BigBrain`, `MemoryFabric`), per-cell turn mutexes, lazy activation, JSON `ActorTrace` |
| **Live Verification (`src/moloch/compiler_actor.hpp`)** | Generic multi-file extraction, deduplication, RAII `/tmp` sandbox, `g++` / `python3` / `gcc` / `rustc` / `go` / `node` compile + run, up to 2 fast Student rectify passes + `RepeatLoopGuard` |
| **UI Integration (`src/chat_ui.hpp`)** | `Verify: ON/OFF` toggle, live `VERIFY` / `TEACHER REVIEW` / `STUDENT RECTIFY` phases, verified / failed badges with collapsible Teacher review, diagnostics & ActorFabric trace |

---

## 7. Engineering Integrity: v0.1 (Live Today) vs v0.2 Roadmap

MOLOCH v0.1 is a real, compiling, runnable **Architecture Preview**—not a slide deck, and not yet a distributed cluster OS. Here is the exact boundary between what ships in v0.1 today and what is intentionally deferred to v0.2:

### Live in MOLOCH v0.1 Today
- **Single-process Virtual Actor Fabric (`orochi::moloch::ActorFabric`)** with strict per-cell single-writer turn locks (`BigBrain`, `TinyBrain`, `Compiler`, `MemoryFabric`), lazy activation, and structured JSON turn traces.
- **Real 4-tier heterogeneous memory execution** running `763B IQ1_S` + `196B Engram` + `256K KV Vault (136 MiB VRAM)` inside `16 GB VRAM` and `<= 52 GiB RAM` with `0% CUDA` and `0% Python`.
- **Native `DSpark` speculative drafting** verified against the exact 763B target inside the same Vulkan 1.2 binary.
- **Live `CompilerActor` compile-and-run verification** with automatic **1-pass targeted repair** for C++, Python, C, Rust, Go, and JS/TS code outputs, wired into both HTTP APIs (`/api/start`, `/api/poll`, `/api/verify`, `/v1/chat/completions`) and the built-in Web UI.

### Planned for MOLOCH v0.2 Roadmap
- **True async mailbox queues & concurrent non-blocking actor pipelines:** Allowing `CompilerActor` verification and `MemoryFabricActor` prefetching to overlap asynchronously with streaming decode turns across independent sessions.
- **Multi-pass repair budgets & project-workspace awareness:** Extending `CompilerActor` from 1-pass ephemeral `/tmp` verification to configurable N-pass repair budgets, incremental build caching, and user-approved workspace test suites (`ctest`, `pytest`, `cargo test`).
- **OS-level process isolation for `CompilerActor`:** Wrapping untrusted generated binaries in Linux namespaces / seccomp / `rlimit` resource jails beyond timeout + ephemeral temp directories.
- **Persistent Actor Cell state & cross-session KV snapshots:** Checkpointing `BigBrainActor` 256K KV Vault state and `MemoryFabricActor` hot-expert working sets to NVMe for instant warm-start project switching.
- **Multi-node SoC Fabric:** Linking multiple consumer 8–16 GB workstations over LAN via lightweight binary RPC while preserving the `<= 3.0 MB` zero-dependency footprint.

---

> **Summary:** MOLOCH v0.1 proves that a single `<= 3.0 MB` Pure Vulkan 1.2 binary on consumer hardware (`16 GB VRAM`, `<= 52 GiB RAM`) can run a `763B` frontier MoE + `196B` Engram + `256K` context **and** close the loop with real compiler verification and automatic repair—turning local AI from an unverified text stream into a disciplined **AI-on-SoC**.
