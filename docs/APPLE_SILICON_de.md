[English](APPLE_SILICON.md) | **Deutsch** | [日本語](APPLE_SILICON_ja.md)

# OROCHI für Apple Silicon (macOS · Metal 4.0)

Native **Pure-C++17 + Metal-4.0**-Inferenz-Engine für Apple-Silicon-Macs (M1 bis M5, mit automatischem Metal-3-Fallback). Ausgeliefert als eigenständige `1.0 MB`-Binary sowie als native `.dmg`- und `.pkg`-Installer.

Verifiziert auf einem Basis-Apple-M5 mit 16 GB RAM. Hardware-Berichte von M1- bis M4-Macs sind in den [GitHub Issues](https://github.com/1picassoai/orochi/issues) ausdrücklich willkommen. Für Linux- und Windows-GPUs siehe den [Vulkan-1.2-Leitfaden](./VULKAN_de.md).

---

## Downloads (`v0.3.6`)

- **macOS-Installer (`.dmg`, empfohlen · `~420 KB`):** [`OROCHI-v0.3.6-macos-arm64.dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/OROCHI-v0.3.6-macos-arm64.dmg)
- **Direkter Paket-Installer (`.pkg` · `~400 KB`):** [`OROCHI-v0.3.6-macos-arm64.pkg`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/OROCHI-v0.3.6-macos-arm64.pkg)
- **Eigenständige Einzel-Binary (`1.0 MB`):** [`orochi-v0.3.6-macos-arm64`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/orochi-v0.3.6-macos-arm64)

Oder in ~3 Sekunden mit den regulären macOS Command Line Tools aus dem Quellcode kompilieren:
```bash
git clone https://github.com/1picassoai/orochi.git && cd orochi
make -j4
./build/orochi probe
```

---

## Gemessene Leistung (Basis-Apple-M5 mit 16 GB)

Gemessen mit `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (strikte Q3+/Q4-Zielgewichte + `DFlash-2`-Draft-Modell, **11.17 GiB** gesamter GPU-Speicher, bit-exakt zur vollen Dense-Ausgabe):

| Kontextlänge | Gemessene Decode-Geschwindigkeit | Hinweise |
| :--- | :---: | :--- |
| **1K - 3K Tokens** (frisch) | **22 - 32 tok/s** | Single-File-Coding, Edits, Reviews |
| **1K - 3K Tokens** (Multi-Turn) | **44 - 61 tok/s** | Gecachter KV-Prefix (`< 1s` Folge-TTFT) |
| **7K - 10K Tokens** | **15 - 22 tok/s** | Vollständige Specs & Agent-Coding (`83-89 tok/s` Prefill) |
| **18K - 31K Tokens** | **12 - 15 tok/s** | Tiefes Multi-Turn-Coding (`14.87 tok/s` konstant bis `23.6K` ctx; getestet bis `31K`) |
| **Freie Prosa / Reasoning** | **9 - 14 tok/s** | Nahe an der rohen Unified-Memory-Bandbreite |
| **OpenAI HumanEval (164/164, pass@1)** | **156/164 (95.12%)** | Zero-Shot, `temp=0`, Think AUS, Compiler AUS ([JSON](./benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.json) · [CSV](./benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.csv)) |

- **Kontextfenster:** Bis zu **262K** dynamisch wachsender INT8-KV-Cache (startet schlank bei `16K` = `146 MiB` auf 16-GB-Macs und wächst bei Bedarf automatisch mit: `16K -> 32K -> 64K -> 128K -> 262K`).
- **Integrierte Coding-Werkzeuge:** Enthält den **3-Guard Compiler Patch Loop** (inklusive vollständiger `@dataclass`-/`pytest`-Test-Collection) und opt-in **`Chunk 5K`** (sofortige `< 2 ms` 20/80-CPU-Kompaktierung für Prompts über 5K).

---

## Schnellstart

```bash
# 1. Apple-Silicon-Metal-Pipelines prüfen
orochi probe

# 2. 30B Dense + DFlash-2 starten (Web-Chat-UI + OpenAI- + Anthropic-APIs)
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft ./Muse-Glimmer-1.5-30B-assistant \
  --hot 0 --warm 3 --cascade 100 --port 8085

# 3. Eigenständig ohne Draft-Modell (nutzt den integrierten spekulativen SAM-Decoder)
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --hot 0 --warm 3 --cascade 100 --port 8085
```

Öffne `http://127.0.0.1:8085` für die integrierte Web-Chat-UI (mit Live-`TTFT`, `Think`, opt-in **`Chunk 5K`** für sofortige 20/80-CPU-Kompaktierung bei >5K Prompts sowie dem **3-Guard Compiler Patch Loop** über deine lokal installierten Rust-, Python-, C++-, Swift-, TypeScript- oder Go-Compiler).

**Claude Code** direkt mit lokalem OROCHI verbinden:
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=orochi claude
```

---

## Speicherhinweise für 16-GB-Macs

- **16-GB-Macs (30B Dense):** `--hot 0 --warm 3 --cascade 100` belegt **11.17 GiB** Unified Memory und lässt ~4.8 GB für macOS frei. Schließe bei längeren 30B-Sessions speicherhungrige Hintergrundprogramme (VMs, Docker/OrbStack, große IDEs, viele Browser-Tabs), damit macOS keinen Speicherdruck erzeugt und Hintergrundprozesse nicht komprimiert.
- **Macs ab 24 GB RAM:** Uneingeschränktes Multitasking parallel zu Chrome, IDEs und Docker mit `--hot 512` und voller 262K-Kontextreserve.

[<- Zurück zur Haupt-README](../README_de.md)
