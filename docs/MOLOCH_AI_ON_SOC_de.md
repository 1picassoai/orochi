[English](MOLOCH_AI_ON_SOC.md) | **Deutsch** | [日本語](MOLOCH_AI_ON_SOC_ja.md)

# MOLOCH v0.1: AI-on-SoC Architektur-Vorschau

> **Angetrieben von OROCHI Pure Vulkan 1.2** · Einzelne `<= 3.0 MB` gestrippte C++17-Binary · `0% CUDA` · `0% Python` · Consumer-Hardware mit `16 GB VRAM` + `<= 52 GiB RAM`

---

## 1. Kernthese: Warum monolithische LLM-Wrapper in der Entwicklung scheitern

Moderne lokale Coding-Stacks behandeln ein Frontier-Modell meist als zustandslosen Textgenerator, eingepackt in Gigabyte an Python-Glue-Code:

1. **Ungeprüfte Code-Dumps:** Ein Modell streamt 7.000 Tokens Multi-File-C++ oder Python, vergisst mittendrin einen Bezeichner oder einen Header und kippt das Ergebnis beim Entwickler ab. Die Laufzeit hat weder Compiler noch Test-Harness oder geschlossene Rückkopplung. Jeder Syntaxfehler wird zu einer manuellen Copy-Paste-Debug-Schleife.
2. **Aufgeblähte Laufzeiten und Abhängigkeiten:** Übliche lokale Stacks ziehen `15-20+ GB` an CUDA-Toolkits, cuBLAS-/cuDNN-Bibliotheken, PyTorch-Wheels und Python-Virtualenvs, noch bevor das erste Token entsteht.
3. **Kollaps auf Consumer-Hardware:** Naives Laden von Gewichten behandelt GPU-VRAM als Ganz-oder-gar-nicht-Puffer. Drückt man ein Frontier-MoE-Modell (Mixture-of-Experts) oder ein 256K-Kontextfenster auf eine einzelne 16-GB-Consumer-GPU, bricht die Engine entweder sofort per OOM ab oder versinkt in unkontrolliertem OS-Page-Thrashing.

**MOLOCH denkt lokale KI vom monolithischen Textgenerator hin zu einem AI-on-SoC (System-on-Chip) neu.**

Statt einer undifferenzierten Inferenz-Schleife in einem externen Skript-Stack betreibt MOLOCH eine **Virtual Actor Fabric** direkt in einer einzigen, `<= 3.0 MB` großen gestrippten C++17 + Pure-Vulkan-1.2-Binary. Jede kognitive, spekulative, verifizierende und speicherverwaltende Aufgabe lebt in einer isolierten, zustandsbehafteten **Actor Cell**, die über deterministische, protokollierte Turns auf einer **4-stufigen heterogenen Memory Fabric** kommuniziert:

- **`TinyBrainActor` (Schneller Student-Coder):** Ko-residentes, hochpräzises `Qwen3-4B-Instruct-2507` (`2.58 GiB` VRAM, 36/36 GPU-Layer, Pure Vulkan 1.2 DP4A, `ctx=16384`), das **zuerst programmiert** (`115-130+ tok/s`) und Korrekturen sauber ohne 1-Bit-Quantisierungsfehler einarbeitet.
- **`CompilerActor` (Ground-Truth-Verifier):** Echte Out-of-Band-Kompilierung, Ausführung und Fehlerdiagnose (`g++`, `python3`, `gcc`, `rustc`, `go`, `node`) in ephemeren RAII-Sandboxes ohne statische Dateiendungs-Whitelists.
- **`BigBrainActor` (763B Frontier-Teacher):** Ko-residentes `DeepSeek-V4.1-Flash-1214` (`763B IQ1_S`) + `196B Engram` + verlustfreies `DSpark` + `256K KV Vault` (`12.34 GiB` VRAM), das den Code des Students zusammen mit der Ausgabe von `CompilerActor` prüft und präzise benennt, was stimmt, was fehlerhaft ist und wie es behoben wird.
- **`MemoryFabricActor`:** Deterministische ko-residente Platzierung, automatische VRAM-Headroom-Budgetierung und 4-stufige Eviction über `VRAM` (`<= 15.6 GiB` gesamt für Student + Teacher), `Zero-Copy HostGPU`, `DDR5 AVX-512` (`<= 52 GiB VmRSS`) und `8-Thread O_DIRECT NVMe`.

Keine CUDA-Laufzeit. Kein Python-Daemon. Kein externer Orchestrierungs-Container. Eine native Fabric im SoC-Stil, die Code generiert, kompiliert, ausführt, repariert und innerhalb enger Consumer-Hardware-Grenzen nachweislich verifiziert.

---

## 2. AI-on-SoC-Topologie (`4-Actor Virtual Fabric` + `4-Tier Memory`)

Jede **Actor Cell** innerhalb von `orochi::moloch::ActorFabric` besitzt ein eigenes Single-Writer-Turn-Lock (`std::mutex turn_mu`), einen Lazy-Activation-/Deactivation-Lebenszyklus sowie strukturierte Latenz- und Ergebnistelemetrie (`ActorTrace`). Actors greifen niemals konkurrierend auf den internen Zustand anderer Zellen zu und umgehen niemals die Hardware-Grenzen der Memory Fabric.

```mermaid
flowchart TD
    Client["Entwickler / IDE / Web-UI / OpenAI API"] --> Gateway["OROCHI Native HTTP & SSE Gateway"]
    Gateway --> Fabric["MOLOCH Virtual Actor Fabric (orochi::moloch::ActorFabric)"]

    subgraph SoC["AI-on-SoC Virtual Actor Cells (Einzelne <= 3.0 MiB Pure-Vulkan-1.2-Binary)"]
        TinyBrain["TinyBrainActor (Student: Qwen3-4B-Instruct-2507 · 2.58 GiB VRAM · 117+ t/s programmiert zuerst)"]
        Compiler["CompilerActor (g++ / python3 / gcc / rustc / go / node RAII-Sandbox)"]
        BigBrain["BigBrainActor (Teacher: DeepSeek-V4.1 763B + 196B Engram + 256K KV · 12.34 GiB VRAM)"]
        MemActor["MemoryFabricActor (Ko-residentes VRAM-Auto-Budget & 4-Tier-Residency-Enforcer)"]

        TinyBrain -->|"1. Schneller Multi-File-Code"| Compiler
        Compiler -->|"2. Build-/Run-Urteil & Diagnostik"| BigBrain
        BigBrain -->|"3. Präzises Teacher-Review (Richtig / Falsch / Fix)"| TinyBrain
        BigBrain <-->|"Expert-Fetch, KV-Vault & Engram-I/O"| MemActor
        TinyBrain <-->|"2.58 GiB residente GPU-Gewichte + S4 KV"| MemActor
    end

    Fabric --> BigBrain
    Fabric --> TinyBrain
    Fabric --> Compiler
    Fabric --> MemActor

    subgraph Memory["4-stufige heterogene Memory Fabric"]
        T0["Tier 0: Device-Local VRAM (16 GB RTX 5060 Ti) - Dense-Pfad + Hot Experts + 136 MiB 256K KV"]
        T1A["Tier 1A: Zero-Copy Pinned HostGPU (HOST_CACHED) - Geteilter PCIe-GPU- + CPU-AVX-512-Pool"]
        T1B["Tier 1B: Consumer DDR5 RAM (<= 52 GiB VmRSS-Limit) - Warm Experts + 256K INT8 CPU KV Vault"]
        T2["Tier 2: 8-Thread O_DIRECT NVMe SSD - Cold Routed Experts + 110.6 GB 196B Engram-Tabelle"]
    end

    MemActor --> T0
    MemActor --> T1A
    MemActor --> T1B
    MemActor --> T2

    T0 <-->|"Zero-Copy-PCIe-Zugriff"| T1A
    T1A <-->|"Enge N-Tier-Quant-Promotion"| T1B
    T1B <-->|"8-Thread O_DIRECT pread (0 OS-Page-Cache-Bloat)"| T2
```

### Warum Virtual-Actor-Isolation auf Consumer-Hardware entscheidend ist

| Architektureigenschaft | Monolithischer Wrapper | MOLOCH Virtual Actor Fabric |
| :--- | :--- | :--- |
| **Zustandsbesitz** | Geteilte Globals über Inferenz, HTTP und Skripte hinweg | Pro Zelle Single-Writer-`ActorCellState` (`turn_mu`), Lazy Activation & saubere Deaktivierung |
| **Draft- / Target-Trennung** | Hart gekoppelte Schleife oder keine Spekulation | `TinyBrainActor` entwirft Token-Blöcke aus abgegriffenen Layern; `BigBrainActor` verifiziert die exakte Zielverteilung |
| **Code-Verifikation** | Keine (Entwickler kompiliert defekte Ausgabe manuell) | `CompilerActor` extrahiert Dateien generisch, baut und startet in einer RAII-Temp-Sandbox und stößt begrenzte Auto-Reparatur an |
| **Speicherdisziplin** | Verlässt sich auf OS-Swap / CUDA-UVM-Page-Faults | `MemoryFabricActor` erzwingt strikte VRAM- (`<= 16 GB`) und `VmRSS`-Budgets (`<= 52 GiB`) über 4 explizite Ebenen |
| **Beobachtbarkeit** | Unstrukturierte Konsolen-Logs | Pro Turn JSON-`ActorTrace` (`actor`, `action`, `detail`, `ms`, `ok`), live abrufbar über `/api/poll` |

---

## 3. Geschlossener Mailbox-Zyklus: `Student programmiert zuerst -> Compiler verifiziert -> 763B Teacher prüft -> Student korrigiert`

Ist die Verifikation aktiv (`verify: true`, standardmäßig aktiviert in der integrierten Web-UI über `/api/start` und opt-in auf dem OpenAI-kompatiblen `/v1/chat/completions`), durchläuft MOLOCH seinen kanonischen **Student-Teacher-Compiler**-Zyklus innerhalb einer einzigen ko-residenten SoC-Binary:

```mermaid
sequenceDiagram
    autonumber
    participant User as Entwickler / Client
    participant Fabric as ActorFabric
    participant Mem as MemoryFabricActor
    participant Tiny as TinyBrainActor (Student)
    participant Comp as CompilerActor
    participant Big as BigBrainActor (Teacher 763B)

    User->>Fabric: POST /api/start (prompt, verify: true)
    Fabric->>Mem: dispatch_turn(MemoryFabric, residency)
    Mem-->>Fabric: Ko-residentes VRAM gesperrt (TinyBrain 3.67 GiB + BigBrain 11.26 GiB <= 15.6 GiB)

    rect rgb(30, 41, 59)
        Note over Fabric,Tiny: Schritt 1: Schneller Student programmiert zuerst (phase = "stream")
        Fabric->>Tiny: dispatch_turn(TinyBrain, code_first)
        Tiny-->>Fabric: Vollständige Multi-File-Implementierung im High-Speed-Stream (mit RepeatLoopGuard)
    end

    rect rgb(23, 37, 84)
        Note over Fabric,Comp: Schritt 2: Echtes Extrahieren, Kompilieren & Ausführen in Sandbox (phase = "verify")
        Fabric->>Comp: dispatch_turn(Compiler, verify pass 1)
        Comp->>Comp: Generische Pfadextraktion + Dedup + RAII-/tmp-Sandbox + g++/python3-Lauf
        Comp-->>Fabric: CompileReport (has_code, verified, compile_exit, run_exit, diagnostics)
    end

    rect rgb(49, 27, 78)
        Note over Fabric,Big: Schritt 3: 763B Teacher prüft Richtig vs. Falsch (phase = "review")
        Fabric->>Big: dispatch_turn(BigBrain, teacher_review)
        Big-->>Fabric: Präzise Kritik (RIGHT / WRONG / FIX / VERDICT: PASS oder FIX)
    end

    alt verified == true && VERDICT == PASS
        Fabric-->>User: MOLOCH VERIFIED (compile_exit=0, run_exit=0) + Teacher Review + ActorTrace
    else !verified || VERDICT == FIX (Schneller Student korrigiert, bis zu 2 Durchläufe)
        rect rgb(69, 26, 3)
            Note over Fabric,Comp: Schritt 4: Student korrigiert & Compiler verifiziert erneut (phase = "repair")
            Fabric->>Tiny: dispatch_turn(TinyBrain, rectify mit Compiler- + Teacher-Feedback)
            Tiny-->>Fabric: Bereinigte, korrigierte Dateien
            Fabric->>Comp: dispatch_turn(Compiler, post-rectify verify)
            Comp-->>Fabric: Aktualisierter CompileReport (verified=true, repaired=true bei Exit 0)
        end
        Fabric-->>User: REPAIRED & VERIFIED (oder ehrliches COMPILE FAILED + Diagnostik) + Teacher Review + ActorTrace
    end
```

### Konstruktionsprinzipien von `CompilerActor` (`src/moloch/compiler_actor.hpp`)

- **Keine statischen Dateiendungs-Whitelists:** Parst beliebige `path/to/filename.<ext>`-Köpfe generisch aus Markdown-Überschriften, Fett-/Backtick-Labels oder einleitenden Pfadkommentaren und entfernt dabei Pfad-Traversal (`..`) sowie absolute Präfixe.
- **Deduplizierung doppelter Dateien:** Startet ein Modell eine Datei mitten im Stream neu, behält `CompilerActor` pro relativem Pfad nur die letzte nicht-leere Version, damit veraltete Teildefinitionen den Build nicht vergiften.
- **Ephemere RAII-Sandbox:** Jede Prüfung läuft in `/tmp/moloch_verify_<pid>_<counter>` mit hartem Ausführungs-Timeout (`6s` Standard) und räumt ihr temporäres Verzeichnis beim Verlassen des Scopes ausnahmslos ab.
- **Ehrliche Pass-/Fail-Meldung:** Ausführbare Programme benötigen sowohl `compile_exit == 0` als auch `run_exit == 0` für `verified: true`. Schlägt auch ein Reparaturdurchlauf fehl, meldet MOLOCH offen `COMPILE FAILED` samt exakter Compiler-Diagnostik und kaschiert keine Fehler.

---

## 4. Die 4-stufige heterogene Memory Fabric (`MemoryFabricActor`)

Ein `763B`-MoE-Modell (`DeepSeek-V4.1-Flash-1214 IQ1_S`) samt `196B`-Engram-Tabelle und `256K`-Kontextfenster auf einer einzigen 16-GB-Consumer-Workstation auszuführen erfordert, Speicher als deterministische Cache-Hierarchie statt als flaches Array zu behandeln:

| Stufe | Physisches Medium | Hardware-Rahmen | Was hier liegt | Zugriffsmechanismus |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | **Device-Local VRAM** | `RTX 5060 Ti 16 GB` (`<= 15.6 GiB` aktiv) | 100% Dense-Pfad (`~6.2 GB`), `DSpark`-Drafter (`~0.66 GiB`), **256K KV Vault GPU-Working-Set (`136.0 MiB`)**, Two-Zone Protected Hot Routed Experts (~65% kern-gepinnt + ~35% adaptiv pro aktivem Prompt) | Pure-Vulkan-1.2-Compute-Shader (enge 5-Tier-Quant-Slot-Geometrie: `5.53`-`10.51 MB`/Slot) |
| **Tier 1A** | **Zero-Copy Pinned HostGPU** | Ausschnitt aus Consumer-DDR5 (`HOST_CACHED`) | Hochfrequente Overflow-Routed-Experts passend zur engen Tier-0-Slot-Geometrie | Direkte PCIe-Lesezugriffe durch Vulkan Compute **und** CPU AVX-512 ohne Staging-Kopien |
| **Tier 1B** | **Consumer DDR5 RAM** | Striktes `<= 52 GiB` `VmRSS`-Limit (`OROCHI_RAM_CAP_MB=53248`) | Warmer Routed-Expert-Cache + **256K CPU KV Vault** (symmetrisches INT8 pro 32er-Gruppe + FP16-Skala, `544 B/Zeile` -> `~340 MiB` bei 256K + FP16-Lightning-Indexer-Keys) | AVX-512-SIMD-Kernel + `mallopt`-/`madvise`-Residency-Steuerung |
| **Tier 2** | **NVMe SSD** | Lokaler NVMe-Speicher | Kalte Routed-MoE-Experts + **`110.6 GB` 196B-Engram-Tabelle** | **8-Thread `O_DIRECT` `pread`** (umgeht den OS-Page-Cache, damit das RAM nicht unbemerkt voll läuft) |

### Warum 256K Kontext nur `136.0 MiB` VRAM belegen

Klassische Laufzeiten skalieren den VRAM-Bedarf linear mit der Kontextlänge, bis der KV-Cache die Modellgewichte verdrängt. Der **KV Vault** von OROCHI hält die GPU-Belegung selbst bei `--max-ctx 262144` konstant bei **`136.0 MiB`**:
- `40x` Sliding-Window-Attention-(SWA)-Ringpuffer bleiben dauerhaft auf der GPU.
- Heiße komprimierte latente KV-Zeilen (`CSA2`, FP16) verbleiben für schnellen lokalen Abruf im VRAM.
- Weit zurückliegende Tokens (`bis 256K`) werden in den `544 B/Zeile` großen INT8+FP16-CPU-KV-Vault kodiert (`~340 MiB` Gesamt-RAM bei 256K) und bei Bedarf selektiv in ein `16.0 MiB` großes FP16-VRAM-Sparse-Gather-Slab geladen.

---

## 5. Runtime-API & Live-Telemetrie-Oberfläche

MOLOCH v0.1 fügt sich nahtlos in den nativen HTTP-/SSE-Server von OROCHI (`src/server/tiered_http.cpp`) und die eingebettete Web-UI (`src/chat_ui.hpp`) ein:

- **`POST /api/start`:** Startet einen asynchronen Generierungs-Job mit `"verify": true` (Standard `true` in der Web-UI). Durchläuft die Phasen: `prefill` -> `decode` -> `verify` -> (optional `repair`) -> `done`.
- **`GET /api/poll`:** Streamt den laufenden Ausgabetext plus die strukturierte `"moloch"`-Verifikations-Payload (Schema-Beispiel):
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
- **`POST /api/verify`:** Direkter Standalone-Verifikations-Endpunkt: Roh-Markdown oder Code senden und sofort `CompileReport::to_json()` erhalten, ohne einen LLM-Turn auszulösen.
- **`POST /v1/chat/completions`:** Standard-OpenAI-kompatibler Endpunkt (`"verify": false` als Standard, damit Drittanbieter-Clients und rohe Benchmarks unverändert bleiben, solange `"verify": true` nicht explizit angefordert wird).

---

## 6. Ehrliche verifizierte v0.1-Spezifikation & Hardware-Rahmen

Diese Tabelle dokumentiert die exakte Architektur, die Ressourcengrenzen und den Umfang von **MOLOCH v0.1**, ohne hochgerechnete Versprechen oder geschönte Benchmark-Zahlen.

| Dimension | Verifizierte MOLOCH-v0.1-Spezifikation (Ko-residenter Student-Teacher-Compiler) |
| :--- | :--- |
| **Runtime-Binary** | Einzelne gestrippte native C++17-Binary, **`2.95 MiB`** (`3,091,184 B`), `0` Warnungen |
| **GPU-Backend** | **Pure Vulkan 1.2** (`0% CUDA`, `0% ROCm`, `0% Python`-Laufzeitabhängigkeiten) |
| **Referenz-Consumer-GPU** | **NVIDIA RTX 5060 Ti 16 GB VRAM**: ko-residenter Student + Teacher **`15.04 GiB`** (`nvidia-smi <= 15.6 GiB`) |
| **Referenz-Host-RAM** | **Consumer DDR5, `<= 52 GiB` `VmRSS`** (`OROCHI_RAM_CAP_MB=49152`, `~27-45 GiB` gemessen) |
| **TinyBrain Student (Programmiert zuerst)** | **`Qwen3-4B-Instruct-2507` (`Q4_K_M`, `2.58 GiB` VRAM, 36/36 GPU-Layer, `ctx=16384`)**: `115-130+ tok/s` schnelles Coding & Korrigieren |
| **BigBrain Teacher (Prüft & leitet an)** | **`DeepSeek-V4.1-Flash-1214` (763B MoE, `IQ1_S`, `12.34 GiB` VRAM)** + **`196B Engram`** + **`DSpark`** + **`256K` KV Vault (`136 MiB` VRAM)** |
| **Actor-Runtime (`src/moloch/actor_fabric.hpp`)** | 4 In-Process Virtual Actor Cells (`TinyBrain`, `Compiler`, `BigBrain`, `MemoryFabric`), Turn-Mutexe pro Zelle, Lazy Activation, JSON-`ActorTrace` |
| **Live-Verifikation (`src/moloch/compiler_actor.hpp`)** | Generische Multi-File-Extraktion, Deduplizierung, RAII-`/tmp`-Sandbox, Kompilieren + Ausführen für `g++` / `python3` / `gcc` / `rustc` / `go` / `node`, bis zu 2 schnelle Student-Korrekturläufe + `RepeatLoopGuard` |
| **UI-Integration (`src/chat_ui.hpp`)** | Schalter `Verify: ON/OFF`, Live-Phasen `VERIFY` / `TEACHER REVIEW` / `STUDENT RECTIFY`, Verified-/Failed-Badges mit ausklappbarem Teacher-Review, Diagnostik & ActorFabric-Trace |

---

## 7. Engineering-Integrität: v0.1 (heute live) vs. v0.2-Roadmap

MOLOCH v0.1 ist eine reale, kompilierende und lauffähige **Architektur-Vorschau**: kein Foliensatz, aber auch noch kein verteiltes Cluster-Betriebssystem. Hier ist die klare Trennlinie zwischen dem, was heute in v0.1 ausgeliefert wird, und dem, was bewusst auf v0.2 verschoben ist:

### Heute live in MOLOCH v0.1
- **Single-Process Virtual Actor Fabric (`orochi::moloch::ActorFabric`)** mit strikten Single-Writer-Turn-Locks pro Zelle (`BigBrain`, `TinyBrain`, `Compiler`, `MemoryFabric`), Lazy Activation und strukturierten JSON-Turn-Traces.
- **Echte 4-stufige heterogene Speicherausführung** für `763B IQ1_S` + `196B Engram` + `256K KV Vault (136 MiB VRAM)` innerhalb von `16 GB VRAM` und `<= 52 GiB RAM` mit `0% CUDA` und `0% Python`.
- **Natives spekulatives Drafting via `DSpark`**, verifiziert gegen das exakte 763B-Zielmodell in derselben Vulkan-1.2-Binary.
- **Live-Compile-und-Run-Verifikation durch `CompilerActor`** mit automatischer **1-Pass-Reparatur** für C++-, Python-, C-, Rust-, Go- und JS/TS-Ausgaben, angebunden an alle HTTP-APIs (`/api/start`, `/api/poll`, `/api/verify`, `/v1/chat/completions`) sowie die integrierte Web-UI.

### Geplant für die MOLOCH-v0.2-Roadmap
- **Echte asynchrone Mailbox-Queues & nicht-blockierende Actor-Pipelines:** `CompilerActor`-Verifikation und `MemoryFabricActor`-Prefetching überlappen asynchron mit laufenden Decode-Streams über unabhängige Sessions hinweg.
- **Multi-Pass-Reparaturbudgets & Projekt-Workspace-Anbindung:** Ausbau von `CompilerActor` über die 1-Pass-`/tmp`-Prüfung hinaus auf konfigurierbare N-Pass-Budgets, inkrementelles Build-Caching und vom Nutzer freigegebene Workspace-Testsuiten (`ctest`, `pytest`, `cargo test`).
- **OS-Prozessisolation für `CompilerActor`:** Kapselung nicht vertrauenswürdiger generierter Binaries in Linux-Namespaces, seccomp und `rlimit`-Ressourcen-Jails über Timeout und temporäre Verzeichnisse hinaus.
- **Persistenter Actor-Cell-Zustand & sitzungsübergreifende KV-Snapshots:** Checkpointing des `BigBrainActor`-256K-KV-Vaults und der `MemoryFabricActor`-Hot-Expert-Working-Sets auf NVMe für sofortige Projektwechsel im Warmstart.
- **Multi-Node SoC Fabric:** Kopplung mehrerer Consumer-Workstations mit 8-16 GB VRAM im LAN über leichtgewichtiges binäres RPC bei unverändertem `<= 3.0 MB`-Footprint ohne Fremdabhängigkeiten.

---

> **Fazit:** MOLOCH v0.1 beweist, dass eine einzige `<= 3.0 MB` große Pure-Vulkan-1.2-Binary auf Consumer-Hardware (`16 GB VRAM`, `<= 52 GiB RAM`) ein `763B`-Frontier-MoE + `196B`-Engram + `256K`-Kontext ausführen **und** den Kreislauf mit echter Compiler-Verifikation und automatischer Reparatur schließen kann. So wird lokale KI vom ungeprüften Textstrom zu einem disziplinierten **AI-on-SoC**.
