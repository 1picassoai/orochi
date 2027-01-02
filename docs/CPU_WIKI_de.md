[English](CPU_WIKI.md) | **Deutsch** | [日本語](CPU_WIKI_ja.md)

# OROCHI-CPU: Pure-CPU Sparse-MoE-Architektur (`0 GB VRAM`)

**AI FOR EVERYONE.** Eine eigenständige C++17-Binary, die Sparse-MoE-Modelle von 35B bis 106B direkt im CPU-RAM ausführt, ganz ohne GPU und ohne Python-Abhängigkeiten.

---

## Schnellstart

```bash
# 1. Bauen & verifizieren (benötigt nur g++/clang++ und make)
make orochi-cpu && make check-arch && make test-cpu

# 2. 106B GLM-4.5-Air auf Pure CPU bereitstellen (eingebettetes MTP wird automatisch erkannt)
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080

# 3. Claude Code verbinden
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=orochi
claude --model orochi
```

---

## Systemarchitektur

```mermaid
flowchart LR
    A["Claude Code / OpenAI / Web-UI"] --> B["Continuous Batching Scheduler (--slots 1..16)"]
    B --> C["Batched Native MTP Drafter (1 Pass für alle User)"]
    C --> D["Sparse-MoE Trunk (AVX-512 VNNI / AVX2 / NEON)"]
    D --> E["3-stufiger Cruise Control KV-Cache (Hot FP16 / Warm Q8 / Cold Q4)"]
    E --> B
```

- **Keine GPU-Abhängigkeit:** Reines C++17 (`-fno-rtti`, `-Wall -Wextra -Werror`), architektonisch abgesichert durch einen azyklischen 38-Knoten-Include-DAG (`make check-arch`).
- **Hardware-to-Model-Bridge-Probe (`orochi-cpu probe <model.gguf>`):** Misst die echte L3-bereinigte DRAM-Bandbreite, NUMA-Topologie und SSD-Leselatenz, analysiert die aktiven GGUF-Bytes/Token in `<50 ms` und gibt vorab ein klares `PASS`-, `MARGINAL`- oder `UNDER-SPEC`-Urteil gegen eine Untergrenze von `>= 20 tok/s` aus.
- **Modellfamilien-übergreifend:** Steuert Routing, Quantisierung, Chat-Templates und spekulative Heads (`MTP`, `DFlash2`, `EAGLE-3`, `N-gram`) vollständig aus GGUF-Metadaten und Tensor-Shapes über `cpu_arch_profile.hpp` (null Modellnamen-Sonderzweige).
- **Eine Binary, drei APIs:** Natives Anthropic `/v1/messages` (Claude-Code-Drop-in), OpenAI `/v1/chat/completions`, Ollama `/api/*` sowie eine integrierte Web-UI.

---

## Verifizierte Pure-CPU-Setups (`0 GB VRAM`)

| Setup | Modell | Hardware | Genutztes RAM | Decode-Geschwindigkeit |
| :--- | :--- | :--- | :---: | :---: |
| **Consumer-32-GB-Desktop (`Qwen4`)** | `Qwen4-35B-A3B` (`UD-Q4_K_M`) + Auto-`DFlash2` (`0 B RAM` Engram) | 12-Kern AMD Ryzen 9 7900X (`63.1 GB/s` DDR5, AVX-512 VNNI) | **`20.8 - 22.1 GiB`** (passt in 32-GB-PC) | **35.1 - 39.6 tok/s** Solo (konstant bis `20.5K` ctx, `192 tok/s` Prefill) |
| **Qwen4-35B-A3B (`UD-Q4_K_M`)** | `Qwen4-35B-A3B` + Auto-`DFlash2` (`0 B RAM` Engram) | EPYC 7763 (`91.8 GB/s` RAM, AVX2, `$0.25/hr`) | **`20.84 GiB`** | **30.8 - 37.8 tok/s** Solo<br />**39.6 tok/s** 4-User gesamt |
| **Qwen4-35B-A3B (`Q8_0`)** | `Qwen4-35B-A3B` VOLLES `Q8_0` + Auto-`DFlash2` | EPYC 7763 (`91.8 GB/s` RAM, `0 B RAM` Engram) | **`33.35 GiB`** (statt `56.3 GiB` auf Disk) | **29.1 tok/s** Solo (inkl. 2.7K Coding-Prompt)<br />**28.2 tok/s** 4-User gesamt |
| **106B Pure CPU** | `GLM-4.5-Air` (`UD-Q4_K_XL` + eingebettetes MTP) | 48-Kern Zen 5 EPYC (`$0.67/hr` Slice) | `63.1 GiB` | **25 - 30 tok/s** Solo<br />**22 tok/s x2** (`42.4` gesamt) |
| **32-GB-Desktop (`Qwen3.6`)** | `Qwen3.6-35B-A3B` (+ 1-Tap-MTP) | Ryzen 9 9950X (12 Kerne, Dual-Channel-DDR5) | `~21 GB` | **32 - 36 tok/s**<br />(`32 tok/s` @ 10K ctx) |

---

## Wie wir Pure CPU schnell gemacht haben

- **4-Row- & Zero-HSum-AVX-512-VNNI + 3-ISA-`IQ4_XS`/`IQ4_NL`-SIMD-Kernel:** Quantisierte Gewichtsblöcke werden nur einmal aus dem RAM gelesen und direkt in Vektorregistern gleichzeitig mit mehreren aktiven Tokens multipliziert (0-ULP bit-exakte Parität; `37.5x` Single-Core-Speedup bei Unsloth-`IQ4_XS`-Dynamic-Quants).
- **Zero-RAM-`blk.1`-Engram (`pread_exact`) & 4-Stream Hyper-Connections:** Belässt Multi-Gigabyte-Shard-2-Engram-Tabellen (`10.7 - 20.3 GiB`) ungemappt auf der SSD und liest pro Token gezielt nur die aktiven 2-/3-Gramm-Zeilen. Dadurch passt `Qwen4-35B-A3B` problemlos in 32 GB Consumer-RAM (`20.84 GiB` Peak-RSS bei `UD-Q4_K_M`, `33.35 GiB` bei vollem `Q8_0`).
- **Automatisch angebundener `CpuDFlashDrafter` + `ThroughputGovernor`:** Erkennt benachbarte `*dflash*.gguf`-Block-Diffusion-Drafter automatisch (`K=7`, `73 - 80%` Akzeptanzrate) und wählt auf Sparse-MoE-Modellen pro Schritt dynamisch das optimale `K` (`+25%` bis `+43%` schneller als festes `K=7`, weil DDR-Misses auf kalten Experten vermieden werden).
- **139 weniger Multi-Core-Barrieren pro Token:** Fusionierte L1-heiße Stage-1-Quantisierung, zusammenhängende Experten-Streams pro Socket und Eliminierung unnötiger Thread-Wakeups bei kleinen Vektoren.
- **Gebatchte Multi-User-Spekulation (`MTP` & `DFlash2`):** Führt alle aktiven Nutzer gemeinsam in geteilten Speicher-Passes durch Prediction-Head und MoE-Trunk, statt Spekulation abzuschalten, sobald ein zweiter Nutzer hinzukommt.
- **Cruise Control O(1)-KV-Attention (`--cruise`, ab > 8K standardmäßig EIN):** Hält Attention-Sinks und die letzten 4.096 Tokens exakt im Speicher und bewertet ältere 4-Bit-Cold-Pages anhand dimensionsweiser `[min, max]`-Key-Grenzen (Top-24-Pages), sodass die Geschwindigkeit auch bei langem Kontext flach bleibt.
- **Startup Auto-Tuner (`--auto-tune`):** Erkennt Container-CPU-Quotas und misst beim Start die reale RAM-Bandbreite, um automatisch die optimale Anzahl an Worker-Threads festzulegen.

---

## Multi-User- & Multi-Agent-Durchsatz (`GLM-4.5-Air 106B`, `0 GB VRAM`)

Live gemessen auf dem 48-Kern-Zen-5-EPYC-Slice (`256` Tokens/User, `temp = 0.0`, Standard-Flags, `62.8 GB` RAM):

| Parallele Last | Vor dem Tuning | Jetzt (Standard-Flags) | Kombiniert | Hinweise |
| :--- | :---: | :---: | :---: | :--- |
| **1 User (kurz)** | 25.8 tok/s (MTP aus) | **32.05 tok/s** (MTP ein) | **32.05 tok/s** | `1.24x` Netto-MTP-Speedup, byte-exakt |
| **2 User (kalt)** | 14.9 tok/s Schnitt | **20.6 tok/s Schnitt** (`18.3` / `22.9`) | **32.5 tok/s** Wall | `15.7s` vs. `22.8s` Wall (+45%) |
| **2 User (Decode)** | ~15.8 tok/s Schnitt | **22.2 tok/s Schnitt** (`21.3` / `23.1`) | **42.4 tok/s** | `512` tok in `12.1s`, `~2.8` tok/Pass |
| **3 User (Decode)** | ~11.5 tok/s Schnitt | **14.8 tok/s Schnitt** (`14.4` / `15.4` / `14.6`) | **43.0 tok/s** | `768` tok in `17.9s`, `2.5` tok/Pass |
| **4 User (kurz)** | 10.6 - 11.2 tok/s | **10.6 - 11.2 tok/s** | **41.4 tok/s** | `1,024` tok in `24.8s`, `63.0 GB` RAM |

- **Hohe Praxislast:** Zwei parallele lange Prompts, die unter Cruise Control bis auf `14K` Kontext anwachsen, laufen stabil ausbalanciert bei je **16 tok/s**.
- **Hardware-Skalierung:** Bei 2, 3 und 4 Nutzern pendelt sich der Gesamtdurchsatz bei **~42 - 43 tok/s** ein, weil dieser Half-Socket-Slice bei `235 - 260 GB/s` DDR5-Bandbreite begrenzt ist. Mehr Speicherkanäle (voller 12-Kanal-Socket oder Dual-Socket) erhöhen den Durchsatz pro Agent für größere Agenten-Pools direkt proportional.

---

## Öffentliche Referenzwerte (zitierte Quellen)

Dies sind öffentlich zugängliche Referenz-Benchmarks auf unterschiedlichen Host-CPUs, RAM-Konfigurationen und GPU-Offload-Setups (keine Head-to-Head-Läufe auf derselben Maschine), direkt verlinkt zum eigenen Vergleich:

| Setup (`GLM-4.5-Air 106B`) | Hardware & Modus | Gemessene Decode-Geschwindigkeit | Quelle / Hinweise |
| :--- | :--- | :---: | :--- |
| **`llm-benchmark.de`** | CPU-only (`0 GB VRAM`) | **2.1 tok/s** | [llm-benchmark.de Vergleich](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware) |
| **`llm-benchmark.de`** | RTX 5070 Ti (16 GB) + CPU-Offload | **9.9 tok/s** | `19.0s` TTFT ([llm-benchmark.de](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware)) |
| **`llm-benchmark.de`** | RX 7900 XTX (24 GB) + CPU-Offload | **9.1 tok/s** | [llm-benchmark.de Vergleich](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware) |
| **`llm-benchmark.de`** | RTX 3090 Ti (24 GB) + CPU-Offload | **20.8 tok/s** | [llm-benchmark.de Vergleich](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware) |
| **`ik_llama.cpp` Issue `#898`** | CPU-only (`0 GB VRAM`) | **~4 tok/s** | [ik_llama.cpp Issue #898](https://github.com/ikawrakow/ik_llama.cpp/issues/898) |
| **OROCHI-CPU `v0.4.2`** | 48-Kern Zen 5 EPYC, Pure CPU (`0 GB VRAM`) | **25 - 30 tok/s** Solo | `22 tok/s x2` parallel · `144/164` HumanEval |

---

## Verifizierte Qualität & ehrliche Grenzen

- **HumanEval (164/164, pass@1, Greedy):** **144 / 164 (87.80%)** Solo/4-Slot ([JSON](./benchmarks/glm45_air_epyc9655_cpu_humaneval_164.json)). Paralleler 2-User-Volldurchlauf von HumanEval (`328` Läufe): **141/164** und **140/164**, konstant `66.84 GB` RAM, null Abstürze ([JSON](./benchmarks/glm45_air_2user_concurrent_humaneval_164x2.json)).
- **Byte-exakter MTP-Nachweis:** Identische 320-Token-Greedy-Ausgabe mit MTP EIN (`32.05 tok/s`, `2.48` tok/Pass) und MTP AUS (`25.84 tok/s`, `1.00` tok/Pass), identischer `1,233`-Byte-SHA-256 (`93b8dab2cc8beb68...151cc59b`). Netto-Gewinn: **1.24x**.
- **Langkontext-RAM & Näherungs-Hinweis:** Bei `61K` Kontext bleibt der gesamte RAM-Bedarf bei `67.57 GB` (`5.1 GB` KV, `22.6 tok/s`). In einem `35K`-Needle-Test mit aktivem Cruise Control wurden 3 von 4 Feldern zeichengenau und **6/8 Checksum-Zeichen** korrekt abgerufen. Cruise Control nutzt **approximative** Langkontext-Attention; verwende `--no-cruise`, wenn exakte Attention über jedes ältere Token benötigt wird.
- **Natives Kontextfenster:** Der Engine-KV-Cache unterstützt standardmäßig `262K` (bis zu `1M`), liefert aber naturgemäß keine Qualitätsgarantie jenseits der trainierten Kontextlänge des Modells (`131K` bei `GLM-4.5-Air`).

---

## Optionaler Code-Verifier (`--compile`, standardmäßig AUS)

- **Standardeinstellung:** `Compile: Off` in der Web-UI und per CLI (`--compile true|false` oder `--verify true|false`).
- **Vorteile:** Fängt einfache Syntax- und Compilerfehler in eigenständigen Solo-Chat-Snippets früh ab (`--verify-max-patches N` für begrenzte Auto-Reparatur).
- **Nachteile / Sicherheit:** Startet Kind-Compiler in einem temporären Verzeichnis mit Timeout, bietet aber **keinen** OS-Container und keine seccomp-Sandbox. Lass die Option bei nicht vertrauenswürdigen Prompts, geteilten Servern oder zusammen mit Claude Code / Cline (die ohnehin direkt im Repository bauen) unbedingt **AUS**.
