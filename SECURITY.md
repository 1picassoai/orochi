# Security & Independent Binary Verification

Never run an unknown binary blindly. OROCHI's core runtime is distributed as a compiled single binary to protect the underlying inference engine IP while keeping it **free for indie developers**. Every release is built so you can verify it independently before running it.

## 1. Zero-Network / Air-Gapped Verification
`orochi probe` makes **zero network calls**. You can test `orochi probe` or run `orochi run ./local-model-dir` inside **Windows Sandbox** or **`docker run --network=none`** with your internet completely unplugged.

## 2. Minimal OS Import Surface
- **Windows (`objdump -p orochi.exe`):** Imports **only 4 standard OS DLLs** — `KERNEL32.dll`, `msvcrt.dll`, `WS2_32.dll`, and `vulkan-1.dll`.
- **Zero admin elevation**, zero registry writes, zero installer services, zero telemetry, zero background daemons.

## 3. Public VirusTotal Reports (`v0.2.1`)
- **Linux binary (`orochi`):** [0 / 61 Clean](https://www.virustotal.com/gui/file/18a5091128dd28cb81f423f7460b5cd204daa07fa258857a08c57f5fef82248b)
- **Linux archive (`orochi-v0.2.1-linux-x86_64.tar.gz`):** [0 / 60 Clean](https://www.virustotal.com/gui/file/22cfa5734496e072a897fa2002ddfcaa7a53f60fe00bd7aeab9035e074b29b24)
- **Windows archive (`orochi-v0.2.1-windows-x86_64.zip`):** [0 / 67 Clean](https://www.virustotal.com/gui/file/b46bb75d48c8de085f10fadc464e90da1846783c4f58cb2db87ebdec8ccc8d45)
- **Unpacked `orochi.exe`:** [68 / 69 Clean](https://www.virustotal.com/gui/file/f6059f41e10bf2b72397f94d8a1cb5b7f879bb7be840b972385a065ef45f160c) *(1/69 generic ML heuristic common on unsigned static MinGW-w64 binaries with embedded SPIR-V shaders — code-signing via Microsoft Azure Trusted Signing in progress)*.

## 4. SHA-256 Checksums (`v0.2.1`)
Verify directly against [`SHA256SUMS.txt`](https://github.com/1picassoai/orochi/releases/download/v0.2.1/SHA256SUMS.txt):
```text
f6059f41e10bf2b72397f94d8a1cb5b7f879bb7be840b972385a065ef45f160c  orochi.exe
b46bb75d48c8de085f10fadc464e90da1846783c4f58cb2db87ebdec8ccc8d45  orochi-v0.2.1-windows-x86_64.zip
22cfa5734496e072a897fa2002ddfcaa7a53f60fe00bd7aeab9035e074b29b24  orochi-v0.2.1-linux-x86_64.tar.gz
```

## 5. Open-Source Harnesses & Examples
Inspect and run our open-source code directly in this repository:
- C++17 benchmark harness: [`bench/orochi_bench.cpp`](./bench/orochi_bench.cpp)
- Autonomous DEV ↔ QA Coding Studio: [`examples/agent-loop/`](./examples/agent-loop/)
- Full 164-task raw HumanEval CSV/JSON ledgers: [`docs/benchmarks/`](./docs/benchmarks/)
