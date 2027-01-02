[English](README.md) | **Deutsch** | [日本語](README_ja.md) | [中文](README_zh.md)

<div align="center">
  <h1>OROCHI 大蛇</h1>

  <h2><strong>AI FOR EVERYONE.</strong></h2>

  <p>
    <strong>Pure CPU (0 GB VRAM): Qwen4-35B-A3B mit 35-40 tok/s auf einer 12-Kern-Desktop-CPU aus dem Handel (22 GiB RAM) und 106B GLM-4.5-Air mit 25-30 tok/s, ganz ohne GPU.</strong><br />
    Einzelne Pure-C++17-Binary &middot; Pure CPU (AVX-512 / AVX2 / NEON) &middot; Vulkan 1.2 (Linux / Windows) &middot; Metal 4 (Apple Silicon)
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="License" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.4.3"><img src="https://img.shields.io/badge/Release-v0.4.3-FF6B00.svg" alt="Release v0.4.3" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM"><img src="https://img.shields.io/badge/Wiki-CPU%20Architecture-1B1916.svg" alt="CPU Wiki" /></a>
  </p>
</div>

---

OROCHI ist eine eigenständige Pure-C++17-Inferenz-Engine samt Server, komplett ohne Python-Laufzeitabhängigkeiten. Eine einzige Binary liefert OpenAI- (`/v1/chat/completions`), Anthropic- (`/v1/messages`, direkt kompatibel mit Claude Code) und Ollama-APIs (`/api/*`) sowie eine integrierte Web-UI.

**Architektur-Walkthrough (78s):** [Wie wir 106B GLM-4.5-Air auf Pure CPU (0 GB VRAM) ausführen](https://youtu.be/BZdxq26chaM)

## Schnellstart

### 1. Pure CPU (`orochi-cpu`, 0 GB VRAM)

**Fertige `v0.4.3`-Binaries (ohne Kompilieren, [Release v0.4.3](https://github.com/1picassoai/orochi/releases/tag/v0.4.3)):**
- **Linux (`x86_64`, AVX2 + Laufzeit-AVX-512 VNNI · `3.8 MB`):** [`orochi-cpu-linux-x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.4.3/orochi-cpu-linux-x86_64)
- **macOS (`arm64` Apple Silicon NEON+SDOT):** [`orochi-cpu-macos-arm64`](https://github.com/1picassoai/orochi/releases/download/v0.4.3/orochi-cpu-macos-arm64)

Oder direkt aus dem Quellcode bauen (benötigt nur einen C++17-Compiler `g++` oder `clang++` und `make`):

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make orochi-cpu && make test-cpu

# Prüfen, ob die eigene Hardware die >= 20 tok/s-Marke für eine GGUF-Datei erreicht (<1s Probe, ohne Gewichte zu laden)
./build/orochi-cpu probe ./Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Qwen4-35B-A3B auf Pure CPU (0 GB VRAM, bindet benachbarte dflash*.gguf automatisch an, 0 B RAM Engram)
./build/orochi-cpu serve ./Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --auto-tune --slots 4 --port 8080

# 106B GLM-4.5-Air (nutzt den eingebetteten MTP-Head automatisch)
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080

# Direkter GGUF-Support (Qwen2/3/3.5/3.6/4, GLM-4/4.5, Gemma 2/3/4, Llama, Mistral/Mixtral, Phi)
./build/orochi-cpu serve ./any-model.gguf --auto-tune --slots 4 --port 8080
```

### 2. GPU-Backends (Vulkan 1.2 / Metal 4)

```bash
make -j$(nproc)
./build/orochi serve ./model.gguf --port 8080
```

### 3. Claude Code (oder beliebigen OpenAI-Client) verbinden

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=orochi
claude --model orochi
```

### 4. Hilfe bei Build oder Setup?

Hängt es beim Kompilieren, bei der Hardware-Konfiguration oder beim Laden eines Modells? [Öffne ein GitHub-Issue](https://github.com/1picassoai/orochi/issues/new), unser Team hilft direkt weiter. In der Regel antworten wir innerhalb von 24 Stunden.

---

## Verifizierte Geschwindigkeits-Benchmarks

Jede Zeile unten wurde End-to-End auf realer Hardware mit Greedy-Decoding (`temp = 0.0`) und dokumentierten Qualitätsnachweisen gemessen:

| Modell | Backend & Hardware | Speicher | Verifizierte Decode-Geschwindigkeit | Qualität & Hinweise |
| :--- | :--- | :---: | :---: | :--- |
| **Qwen4-35B-A3B (35B)** | Pure CPU (`0 GB VRAM`, 12-Kern Ryzen 9 7900X, DDR5, AVX-512 VNNI) | `20.8 - 22.1 GiB` (`UD-Q4_K_M`)<br />`27.5 GiB` Peak @ `1,000,049` ctx (`0 B` Swap) | **45.5 tok/s** (`Fable-5` Bank-CSV `8/8` Pass 1)<br />**35.1 - 39.6 tok/s** (`UD-Q4_K_M`)<br />**28.3 -> 9.6 tok/s** (`256K -> 1M` ctx) | Auto-DFlash2 (`3.2 - 5.4` tok/Pass) · `246 - 260 tok/s` Cold-Prefill · `288 ms` Delta-Cache Turn-2 · `10/10` Needles über 5 Stufen (`2/2` bei `1M`) · knapp auf 32-GB-Desktop bei `1M` |
| **GLM-4.5-Air (106B)** | Pure CPU (`0 GB VRAM`, 48-Kern Zen 5 EPYC) | `63.1 GiB` RAM | **25 - 30 tok/s** Solo<br />**22 tok/s x2** (`42.4` gesamt) | 144/164 (87.8%) HumanEval · eingebettetes MTP (`1.24x`) · 3 User: je `14.8 tok/s` (`43.0` gesamt) |
| **Qwen3.6-35B-A3B (35B)** | Pure CPU (`0 GB VRAM`, Ryzen 9950X, 32 GB) | `~21 GB` RAM | **32 - 36 tok/s** | `32 tok/s` konstant bei 10K ctx · natives MTP + Cruise Control |
| **Qwen3.8-Flash-Next (180B)** | Vulkan 1.2 (`16 GB` RTX 5080) | `14.53 GiB` VRAM | **30 - 34 tok/s** | 152/164 (92.7%) HumanEval · `19 tok/s` bei 1M ctx (`1.1s` SSD-`.orokv`-Restore) |
| **Muse-Glimmer-1.5 (30B)** | Metal 4 (`16 GB` Apple M5) | `11.17 GiB` | **22 - 32 tok/s** | 156/164 (95.1%) HumanEval · `168.8 tok/s` im Batch (`--slots 1..32`) |

Ebenfalls über die CPU- und Vulkan-1.2-Backends per fähigkeitsbasierter GGUF-Auto-Erkennung unterstützt: Llama 3/4, Mistral/Mixtral, Phi 3/4, DeepSeek-R1/V3 (671B), DeepSeek-V4.1-Flash (763B), Kimi-K2 (1T), Muse-Spark-Open (816B), GLM-5 (744B), GLM-5.3-Flash (321B), Qwen3.5 (397B) und Gemma 4 (26B/E2B/E4B). Die vollständige Übersicht steht im [Models Support Wiki](https://github.com/1picassoai/orochi/wiki/Models-Support).

---

## Vertiefungen & Dokumentation

- **[Nutzbare KI für alle: 8/8 Bank-CSV bei 45.5 tok/s & 1,000,049 Tokens auf Pure CPU](./docs/USABLE_AI_1M_PURE_CPU_de.md)** ([English](./docs/USABLE_AI_1M_PURE_CPU.md) · [日本語](./docs/USABLE_AI_1M_PURE_CPU_ja.md)): vollständige Messnachweise, ehrliche Cold-1M-TTFT- & RAM-Tradeoffs sowie `v0.4.3`-Kernel-Übersicht.
- **[Pure-CPU-Architektur & Multi-User-Benchmarks (Wiki)](https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM)** ([`docs/CPU_WIKI_de.md`](./docs/CPU_WIKI_de.md)): vollständige Solo-, 2-User-, 3-User- und 4-User-Messungen, Cruise Control, MTP-Parität und Sicherheitshinweise zu Opt-in-`--compile`.
- **[Community Field Reports](https://github.com/1picassoai/orochi/wiki/Community-Field-Reports)**: unabhängige Nutzer-Benchmarks, Fehlerberichte und verifizierte Fixes auf Consumer-Laptops und Desktops mit 8 GB VRAM.
- **[Linux- & Windows-Vulkan-1.2-Leitfaden](./docs/VULKAN_de.md)**: 180B mit 1M-Kontext-`.orokv`-Vault, 30B Dense auf 8 GB VRAM sowie fertige Binaries.
- **[macOS Apple-Silicon-Leitfaden](./docs/APPLE_SILICON_de.md)**: native Metal-4-Engine und Continuous Batching.
- **[Engine-Architekturvertrag](./ARCHITECTURE.md)**: azyklischer 38-Knoten-DAG, Hardware-Model-Bridge-Probe, universelles Drafter-Interface (`ISpecDrafter`) und `make check-arch`-Regeln.

---

## Hardware & Tests unterstützen

OROCHI ist kostenlos und unter Apache-2.0 lizenziert. Wenn es dir GPU- oder Cloud-Kosten spart und du reale CPU- und GPU-Testserver zum Benchmarking neuer Open-Weight-Modelle mitfinanzieren möchtest: [Auf Ko-fi unterstützen](https://ko-fi.com/picassoai).

## Lizenz

Apache-2.0-Lizenz. Siehe [LICENSE](./LICENSE).
