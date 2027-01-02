# OROCHI-CPU Architecture & Engineering Contract

OROCHI-CPU is a zero-Vulkan, zero-Metal, pure C++17 (`-fno-rtti`) Sparse-MoE inference engine and continuous-batching server built around clean Gang-of-Four (GoF) Strategy/Factory boundaries and top-down Dependency Injection (DI), with **zero virtual dispatch in hot SIMD/layer/head/expert inner loops**.

---

## 1. Strict Acyclic Include DAG

No header or translation unit at Level `N` may include any OROCHI-CPU header at Level `>= N` (automatically enforced by `make check-arch` directly against this table):

```text
Level 0 (Platform, Primitives, Leaf Contracts & Static Assets; zero repo includes):
  src/cli_dispatch.hpp
  src/engine/os_io_compat.hpp
  src/engine/cpu_pool.hpp
  src/engine/iq_tables.hpp
  src/engine/cpu_arch_profile.hpp      (CpuArchProfile + detect_cpu_arch_profile + detect_layer_caps)
  src/engine/cpu_trunk_tap.hpp
  src/engine/cpu_runtime_config.hpp
  src/engine/cpu_memory_preflight.hpp
  src/engine/cpu_chat_template.hpp     (IChatTemplate + ChatMlTemplate + Llama3ChatTemplate + MistralChatTemplate + Gemma4ChatTemplate + Glm4ChatTemplate)
  src/engine/cpu_vocab_shortlist.hpp   (ActiveVocabShortlist)
  src/engine/cpu_moe_speculative.hpp   (SpeculativeDecoder + NgramDrafter)
  src/server/http_common.hpp
  src/server/orochi_cpu_ui.hpp
  src/server/compiler_sandbox.hpp      (Standalone pure-C++17 multi-language compiler/test sandbox)

Level 1 (Quantization Dequantizers, Hardware Probing, Auto-Tuner & Patch Loop Engine):
  src/engine/iq_quant.hpp
  src/engine/cpu_auto_tuner.hpp        (CpuAutoTuner: cgroup quota detector + memory-BW/barrier profiler)
  src/engine/cpu_hardware_probe.hpp    (HardwareProfile + probe_hardware: L3-bypass DRAM BW, topology & SSD probe)
  src/engine/cpu_numa_weights.hpp      (NumaWeightArena: dual-socket 4KiB NUMA-local first-touch weight arena)
  src/server/patch_loop.hpp            (Bounded surgical auto-patch loop + repeat-error breaker)

Level 2 (SIMD GEMV / GEMM / Elementwise Kernels & Hardware-Model Bridge):
  src/engine/cpu_moe_kernels.hpp
  src/engine/cpu_model_bridge.hpp      (ModelProfile + BridgeReport + inspect_gguf_model_profile + evaluate_hardware_model_bridge)

Level 3 (KV Kernels & Dense Weight Repacker):
  src/engine/cpu_kv_kernels.hpp
  src/engine/cpu_weight_packer.hpp     (CpuWeightPacker)

Level 4 (Tiered KV Storage & Modular Layer Blocks):
  src/engine/cpu_kv_tier.hpp           (IKvTierStore + TieredKvLayerCache + KvTierStats)
  src/engine/cpu_qwen4_layers.hpp      (Qwen4HcWeights + CpuQwen4PleLayer + CpuQsaIndexerLayer)

Level 5 (Trunk Engine & Opaque Per-Slot Spec State):
  src/engine/cpu_spec_slot_state.hpp   (ISpecSlotState)
  src/engine/cpu_moe_engine.hpp        (CpuMoeEngine : ITrunkHiddenTap)

Level 6 (Speculative Strategy Interface & Actor Supervisor):
  src/engine/cpu_spec_drafter.hpp      (ISpecDrafter + SpecDraftRequest)
  src/engine/cpu_session_actor.hpp     (CpuSessionActorSupervisor + ISessionEvictionPolicy)

Level 7 (Concrete Drafter Strategies & Continuous-Batching Scheduler):
  src/engine/cpu_spec_head_drafter.hpp (UniversalSpecHeadDrafter: 1-tap MTP + 3-tap EAGLE-3)
  src/engine/cpu_dflash_drafter.hpp    (CpuDFlashDrafter: DFlash2 parallel block-diffusion drafter)
  src/engine/cpu_external_drafter.hpp  (ExternalModelDrafter)
  src/engine/cpu_ngram_drafter.hpp     (NgramSpecDrafter)
  src/engine/cpu_slot_pool.hpp         (CpuSlotPool + CpuContinuousBatchScheduler)

Level 8 (Speculative Drafter Factory & Code Verifier Strategy):
  src/engine/cpu_spec_drafter_factory.hpp (SpecDrafterFactory)
  src/server/cpu_code_verifier.hpp        (ICodeVerifier + CompilerPatchVerifier + NullCodeVerifier)

Level 9 (HTTP & Unified Session Facade):
  src/server/cpu_moe_server.hpp        (CpuSpeculativeSession + CpuMoeHttpServer)

Level 10 (Composition Root):
  src/run_cpu_moe.cpp                  (Composition Root)
```

---

## 2. The 10 Enforceable Repo Rules

Every PR, contributor, and agent modifying OROCHI-CPU **MUST** obey all 10 rules (automatically gated by `make check-arch`):

1. **Zero Model-Name `if` Branches Outside Loaders:**
   `cpu_slot_pool.hpp`, `cpu_moe_server.hpp`, `cpu_session_actor.hpp`, `cpu_moe_speculative.hpp`, `cpu_spec_head_drafter.hpp` (outside its legacy GGUF metadata preset fallback), and `run_cpu_moe.cpp` MUST NEVER switch on `CpuArchKind::`, model name substrings, or draft filename substrings (`_mtp`, `-mtp`). All behavior MUST be driven by GGUF metadata, tensor shapes, or injected strategy interfaces (`ISpecDrafter`, `IChatTemplate`, `ISessionEvictionPolicy`).
2. **All Speculative Drafters Implement `ISpecDrafter`:**
   Adding any new drafter (EAGLE-3, Medusa, Lookahead, External Draft) requires ONLY: (a) implementing `ISpecDrafter`, and (b) registering binary header detection in `SpecDrafterFactory::probe_artifact()` / `create()`. **Zero edits** are permitted to `CpuContinuousBatchScheduler` or `CpuMoeHttpServer`.
3. **One Single Unified Execution Engine for CLI & HTTP:**
   `orochi-cpu run/bench` and `orochi-cpu serve` MUST execute through the exact same `CpuContinuousBatchScheduler` + `CpuSlotPool` + `ISpecDrafter` path. Duplicate non-slotted `generate()` loops are strictly forbidden.
4. **Zero Speculative Logic Inside Trunk `CpuMoeEngine`:**
   `cpu_moe_engine.hpp` exposes only the generic `ITrunkHiddenTap` contract (`set_aux_hidden_layers()` / `aux_hidden_states()`) and zero-copy weight/embedding/pool views. Zero `mtp`, `eagle`, or `forward_self_draft` references are permitted in `cpu_moe_engine.hpp`.
5. **Single Environment-Variable Boundary (`CpuRuntimeConfig::from_env()`):**
   No `std::getenv()` calls are permitted inside `src/engine/` or `src/server/` outside `src/engine/cpu_runtime_config.hpp`, and `setenv()` MUST NEVER be called in `main()`. All configuration flows top-down via DI.
6. **Zero Virtual Calls in Hot Inner Loops:**
   Polymorphic GoF boundaries (`ISpecDrafter`, `ISessionEvictionPolicy`, `IKvTierStore`, `IChatTemplate`, `ITrunkHiddenTap`, `ICodeVerifier`) are strictly coarse-grained (once per request, once per speculative round, or once per eviction). Per-layer, per-head, per-expert, and SIMD loops remain non-virtual, static/inlined, and `-fno-rtti` safe.
7. **Per-Slot State Must Survive Passivation:**
   Any per-slot state added to `CpuSlotState` MUST live either symmetrically on `CpuSlotState` + `PassivatedActorState` OR inside `ISpecSlotState` (automatically swapped in O(1) across passivation/reactivation and cleaned up on `/api/switch`).
8. **Strict Acyclic Include DAG:**
   Every header obeys the strict topological DAG above; no file at Level `N` includes any OROCHI-CPU header at Level `>= N` (verified automatically by `make check-arch`).
9. **Zero Dead Experiments Committed:**
   Experimental prototypes stay off main until empirically validated and wired into the DI graph. Superseded headers and tests are deleted in the same commit that replaces them.
10. **Mandatory Compiler, Lint & Sanitizer Gate:**
    Every change must pass all four gates cleanly:
    - `make orochi-cpu` (`-Wall -Wextra -Werror -fno-rtti`)
    - `make check-arch` (automated architectural rule lint gate)
    - `make test-cpu` (full unit & bit-exact parity test suite)
    - `make test-cpu-asan` (`-fsanitize=address,undefined -fno-omit-frame-pointer -O1`: zero leaks, zero UB, zero OOB)
