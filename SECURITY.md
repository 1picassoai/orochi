# Security & Independent Verification

Never run an unknown binary blindly. OROCHI's complete Pure C++17 + Vulkan 1.2 source code (`src/`, `shaders/`, `Makefile`) is open source under **AGPL-3.0** so you can audit every line and compile from source in 10 seconds — or independently verify our prebuilt `v0.2.3` release binaries below.

## 1. Zero-Network / Air-Gapped Verification
`orochi probe` makes **zero network calls**. You can run `orochi probe` or `orochi run ./model.gguf` completely offline inside **Windows Sandbox** or **`docker run --network=none`**.

## 2. Minimal OS Import Surface
- **Windows (`orochi.exe`):** Imports **only 4 standard OS DLLs** — `KERNEL32.dll`, `msvcrt.dll`, `WS2_32.dll`, and `vulkan-1.dll`.
- **Zero admin elevation**, zero registry writes, zero background daemons, zero telemetry.

## 3. SHA-256 Checksums (`v0.2.3`)
Verify directly against [`SHA256SUMS.txt`](https://github.com/1picassoai/orochi/releases/download/v0.2.3/SHA256SUMS.txt):
```text
72c492e07bf0cc3659666d3c24922f56929cad3eac31b36842ce455b23892b25  orochi
e7053d4ea205ad67616939184573da59354499b4e1c11aa53a8b1a498980179c  orochi.exe
014cdc66b492aab00cdc96d6757a081aef1e27651ce5eba7d02fa0bb597ebb96  orochi-v0.2.3-linux-x86_64.tar.gz
3c1822abce5d3f24908520e4f32d10ea6bb9d7c1a24671cc472356554c1560d2  orochi-v0.2.3-windows-x86_64.zip
```

## 4. Full Open-Source Code & Audit Surface
- Pure C++17 engine & GGUF/Safetensors JIT loaders: [`src/`](./src/)
- 20 Pure GLSL Vulkan 1.2 compute shaders: [`shaders/`](./shaders/)
- Automated regression & KV-Vault verification suites: [`scripts/`](./scripts/)
- Autonomous DEV ↔ QA Coding Studio: [`examples/agent-loop/`](./examples/agent-loop/)
- Full 164-task raw HumanEval CSV/JSON ledgers: [`docs/benchmarks/`](./docs/benchmarks/)
