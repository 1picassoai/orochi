[English](./USABLE_AI_1M_PURE_CPU.md) | **Deutsch** | [日本語](./USABLE_AI_1M_PURE_CPU_ja.md)

# Nutzbare KI für alle: 8/8 First-Pass TypeScript-Coding mit 45.5 tok/s und 1,000,049 Kontext-Tokens auf Pure CPU (`0 GB VRAM`)

> **Hardware:** Handelsüblicher 12-Kern-Desktop **AMD Ryzen 9 7900X** (Zen 4, AVX-512 VNNI, DDR5, `0 GB VRAM`)  
> **Engine:** **OROCHI-CPU `v0.4.3`** (einzelne Pure-C++17-Binary, Apache-2.0, kein Python, kein CUDA)  
> **Modell:** `Qwen4-35B-A3B-Fable-5-Coding-Distilled` (`Q4_K_M`, `20.49 GiB` + `10.73 GiB` Zero-RAM-SSD-Engram + `229 MiB` DFlash2-Drafter)

Die meisten CPU-Inferenz-Demos zeigen eine kleine Fibonacci-Funktion mit 8 Tokens pro Sekunde und belassen es dabei. Das ist keine praktisch nutzbare KI.

Für `OROCHI-CPU v0.4.3` haben wir uns zwei deutlich härtere, praxisnahe Engineering-Messlatten auf einer einzigen **12-Kern-Consumer-Desktop-CPU (`0 GB VRAM`)** gesetzt:

1. **Besteht das Setup im ersten Durchlauf (Pass 1) eine alltägliche Produktions-Spezifikation für TypeScript-Coding plus Jest-Testsuite, komplett ohne Hinweise und ohne Compiler-Retries?**
2. **Klettert unsere Lazy-Paged-QSA-Sparse-Attention-KV-Engine auf einer Desktop-CPU bis auf `1,000,000` Kontext-Tokens, ruft Needles über 1 Million Tokens hinweg zeichengenau ab und bleibt dabei unter 30 GB RAM bei null Swap?**

Unten stehen die exakt gemessenen Nachweise, einschließlich der ehrlichen Tradeoffs und der Zahlen, die wehtun.

---

## 1. Praxis-Coding-Nachweis: TypeScript Bank-CSV + 24 Jest-Tests (`8/8` Pass 1 bei `45.5 tok/s`)

Wir haben eine realistische TypeScript-Entwicklungsaufgabe laufen lassen (Bank-CSV-Export-Parser + Summary-Engine + Jest-Testsuite, null Hinweise, null Retries, `temperature: 0.0`, `Think: OFF`):

- **Strenge Anforderungen:** TypeScript `strict`, kein `any`, keine externen Abhängigkeiten, Ganzzahl-Pence-Arithmetik (kein `parseFloat` oder `Number(...)` auf Dezimalstrings), exakte RFC-konforme Behandlung von gequotetem CSV (`""`-Escapes, Kommas innerhalb von Anführungszeichen), echte Kalender-Schaltjahresprüfung, strikte Fehler-Priorisierung (`unterminated quote` > `expected 4 fields` > `invalid date` > `invalid amount`), CRLF + Zeilennummerierung bei Leerzeilen, 7 ausgearbeitete Beispiele und `>= 20` Jest-Tests.
- **Hinweis zu früheren Benchmarks:** Eine frühere, schwerere Async-Job-Queue-Jest-Spezifikation erreichte auf dem Basismodell `Qwen4-35B-A3B` `4/8` in Pass 1 (`7/8` nach gezieltem Feedback). Das `8/8`-First-Pass-Ergebnis unten gilt ausdrücklich für den **TypeScript-Bank-CSV-(+ 24 Jest-Tests)**-Prompt auf dem Coding-Distill (`Qwen4-35B-A3B-Fable-5-Coding-Distilled`).

### Gemessene Ergebnisse (`0 GB VRAM`, Ryzen 9 7900X)

| Metrik | Pass 1 (`Think: OFF`) | Pass 1 (`Think: ON`, unbegrenzt) |
|---|---|---|
| **Decode-Geschwindigkeit** | **`45.49 tok/s`** | `37.60 tok/s` |
| **Prefill-Geschwindigkeit** | **`259.92 tok/s`** (`6.76 s` TTFT) | `257.92 tok/s` (`6.81 s` TTFT) |
| **Spekulativer Drafter (`DFlash2`)** | **`5.43 tok/pass`** (`80.4%` Akzeptanz) | `4.48 tok/pass` (`66.2%` Akzeptanz) |
| **Ausgabe / Wall-Time** | `4,636` Tokens in **`108.8 s`** | `8,192` Tokens komplett in `<think>` verbraucht (`0` finaler Code) |
| **`tsc --strict --noEmit` (TS 5.9.3)** | **PASS (`0` Fehler, `0` `any`, `0` `parseFloat`)** | k. A. |
| **Eigene Jest-Suite des Modells (`ts-jest`)** | **`24 / 24` BESTANDEN (`100%`)** | `0 / 0` |
| **Unabhängiger 12-Test-Spec-Audit** | **`12 / 12` BESTANDEN (`100%`, alle 7 Beispiele)** | `0 / 12` |
| **Unabhängiger Code-Review-Score** | **`8 / 8`** ("sauber und korrekt bei jedem ausgearbeiteten Beispiel, solide Tests, ehrlicher Selbstcheck") | `0 / 8` |

**Ehrliches Fazit:** Mit `Think: OFF` schrieb ein Modell mit 3B aktiven Parametern auf einer 12-Kern-Desktop-CPU in unter 2 Minuten 392 Zeilen striktes TypeScript plus 24 grüne Jest-Tests bei **`45.5 tok/s`**. Mit unbegrenztem `Think: ON` und einem 8K-Limit vergrub sich das Modell im `<think>`-Block und lief ins Token-Limit, bevor überhaupt Code ausgegeben wurde. Genau deshalb nutzt `OROCHI-CPU` standardmäßig `Think: OFF` und überlässt das Zuschalten von Thinking bewusst dem Nutzer.

---

## 2. Hochskalieren auf `1,000,049` Kontext-Tokens auf Pure CPU (`0 GB VRAM`)

Als Nächstes fuhren wir eine einzige fortlaufende, Delta-gecachte Multi-Turn-Session (`64K -> 128K -> 256K -> 500K -> 1,000,049` Tokens) über einen gemischten technischen Korpus auf exakt demselben 12-Kern-**AMD Ryzen 9 7900X (`0 GB VRAM`)**.

In Stufe 1 (bei etwa Token `500`) platzierten wir `NEEDLE_ALPHA = "KATANA-64K-7741"`, plus je eine weitere eindeutige Needle in jeder folgenden Stufe (`BETA`, `GAMMA`, `DELTA`, `OMEGA`).

### Vollständige 5-Stufen-Messwerte

| Stufe | Gesamtkontext | Cache-Wiederverwendung | Delta-Prefill | Prefill-Geschwindigkeit | Stufen-TTFT | Decode-Geschwindigkeit | `DFlash2` (`tok/pass`) | Residentes RAM | KV-Cache (`Hot / Cold / Faktor`) | Abgerufene Needles (Stufe) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **64K** | `64,058` | `0` (kalt) | `+64,058` | `184.2 tok/s` | `5.8 min` | **`21.62 tok/s`** | `2.29x` | `21.35 GiB` | `558 MB` (`32.8K / 31.4K / 2.30x`) | **`1/1` zeichengenau** (`ALPHA`) |
| **128K** | `127,889` | `64,170` (`100%`) | `+63,719` | `160.2 tok/s` | `6.6 min` | **`28.96 tok/s`** | `3.57x` | `21.97 GiB` | `939 MB` (`32.8K / 95.2K / 2.69x`) | **`2/2` zeichengenau** (`ALPHA`, `BETA`) |
| **256K** | `255,940` | `128,021` (`100%`) | `+127,919` | `140.2 tok/s` | `15.2 min` | **`28.27 tok/s`** | `4.08x` | `22.74 GiB` | `1,683 MB` (`32.8K / 223.3K / 2.99x`) | **`3/3` zeichengenau** (`ALPHA`, `BETA`, `GAMMA`) |
| **500K** | `499,998` | `256,095` (`100%`) | `+243,903` | `113.2 tok/s` | `35.9 min` | **`18.17 tok/s`** | `3.41x` | `24.81 GiB` | `3,103 MB` (`32.8K / 467.3K / 3.16x`) | **`2/2` zeichengenau** (`ALPHA`, `DELTA`) |
| **1M** | **`1,000,049`** | `500,131` (`100%`) | `+499,785` | `82.0 tok/s` | `101.6 min` | **`9.63 tok/s`** | `3.24x` | **`27.48 GiB`** (`27.53 GiB` Peak) | **`6,009 MB`** (`32.8K / 967.2K / 3.26x`) | **`2/2` zeichengenau** (`ALPHA`, `OMEGA`) |

### Was wirklich zählt (inklusive ehrlicher Engineering-Tradeoffs)

1. **Exakter Needle-Abruf bis 1 Million Tokens:** Über alle 5 Stufen hinweg wurden **`10 / 10` getestete Needles** zeichengenau zurückgegeben (`1/1` bei `64K`, `2/2` bei `128K`, `3/3` bei `256K`, `2/2` bei `500K` und `2/2` bei `1,000,049` Tokens). Bei `1,000,049` Tokens holte unser Lazy-QSA-Sparse-Indexer `KATANA-64K-7741` verlustfrei direkt aus `967,232` komprimierten Cold-`Q4_0`-KV-Tokens heraus.
2. **Kalte 1M-Time-to-First-Token (nichts beschönigen):** Da dieser Lauf in gestuften Delta-Chunks mit `100%` Prefix-Wiederverwendung anwuchs, betrug die **kumulative Prefill-Zeit über alle 1,000,000 Tokens `9,909 Sekunden` (`2 Stunden 45 Minuten`, im Schnitt `100.9 tok/s`)**. Wer `1,000,000` komplett neue Tokens kalt auf einer 12-Kern-Desktop-CPU einfügt, sollte grob **~2.75 Stunden** für das erstmalige Einlesen einplanen. Nach dem Einlesen nutzen Folge-Turns per Delta-Only Prefix Reuse + FP16-Turn-Checkpoints `100%` des gecachten Kontexts weiter (`288 ms` TTFT bei einem typischen Multi-Turn-Folgeschritt).
3. **Speicherbedarf (`27.53 GiB` Peak = `29.56 GB`, `0 B` Swap):** Der gesamte KV-Cache bei `1,000,049` Tokens belegte nur **`6.01 GB`** (`3.26x` Kompression), und das Shard-2-Engram (`10.73 GiB`) belegte **`0 B`** RAM. Auf einer schlanken 32-GB-Linux-Maschine passen `27.5 GiB` (`29.6 GB`) mit ~2 GB Reserve; auf einem 32-GB-Windows-/macOS-Desktop mit offenen Browsern ist es **knapp**; mit 48 GB oder 64 GB RAM läuft es mit reichlich Spielraum.
4. **Geschwindigkeitsverlauf:** Das Decoding bleibt bis `256K` schnell (`28.3 - 45.5 tok/s`), fällt bei `500K` sauber auf `18.2 tok/s` ab und hält bei vollen `1,000,049` Tokens noch `9.6 tok/s` (wobei `DFlash2` weiterhin `3.24 tok/pass` liefert).

---

## 3. Was `v0.4.3` möglich gemacht hat (Technik-Zusammenfassung)

- **Native Lazy-QSA-Sparse-Attention (`1M` Kontext):** Lazy-FP16-Compressed-K-Index (`0 B` beim Start, maximal `640 MiB` bei vollen `1M`) plus seiten-gruppiertes SIMD-`attend_indices_multi_q` über Hot-FP16-, Warm-Q8_0- und Cold-Q4_0-Pages (`0.000e+00` bit-exakte Parität zwischen ARM64 NEON und x86_64 AVX-512 VNNI).
- **AVX-512 VNNI `6x16` `IQ4_XS` + L1-Tiled DeltaNet Prefill:** Erschließt `1.75x` schnelleres, verlustfreies Cold-Prefill (`141 -> 246 - 260 tok/s` auf 12-Kern Zen 4) durch exaktes Integer-`sub_epi32`-Zero-HSum-VNNI für `IQ4_XS`, Entkopplung der `Q5_K`-Down-Projektionen, Tiling der DeltaNet-Zustände in `16 KiB` L1d-residente Streifen sowie `pf_chunk = 512`.
- **Delta-Only-Multi-Turn-Cache + FP16-Turn-Boundary-Checkpoints:** Hält Multi-Turn-Präfixe auch über `Think: Off <-> On`-Umschaltungen hinweg zu 100% unverändert, sodass Folge-Turns nur neue Delta-Tokens verarbeiten (`288 ms` TTFT statt erneutem Prefill der Historie).
- **3-stufig kalibrierte Hardware-zu-Modell-Bridge (`orochi-cpu probe`):** Misst L3-bereinigte DRAM-Bandbreite, effektive cgroup-Kerne und aktive GGUF-Bytes pro Token in unter einer Sekunde für eine ehrliche `>= 20 tok/s`-Einschätzung, noch bevor ein einziges Gewicht geladen wird.

---

## 4. Selbst ausprobieren (`0 GB VRAM`)

```bash
# 1. CPU + Modell vor dem Download oder Start prüfen
./orochi-cpu probe ./Qwen4-35B-A3B-Fable-5-Coding-Q4_K_M-00001-of-00002.gguf

# 2. Mit 1M Lazy-QSA-Kontext, Auto-DFlash2 und 0 GB VRAM starten
./orochi-cpu serve ./Qwen4-35B-A3B-Fable-5-Coding-Q4_K_M-00001-of-00002.gguf \
  --auto-tune --slots 4 --ctx 1048576 --port 8080
```

Gebaut aus purer Leidenschaft für Systems Engineering. Apache-2.0. Kein CUDA. Kein Python. **Nutzbare KI für alle.**
