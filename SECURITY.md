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
f0d3ef7e1fcbf8434f0af466f827f6650671e6ecfe492ad8350659692868ed1b  orochi
9aae8d1be0b6f773471cd125726606a4a468dba5ad56287d0e42d7536e2474b2  orochi.exe
a213bfe437dd679cb848da9c46b31776037d33907ce2ba8b4150afd5badcd6b4  orochi-v0.2.3-linux-x86_64.tar.gz
58111f8dd35da9388a9af0fd325ef0607f80a43001cecc2e156160aa2bbbe1af  orochi-v0.2.3-windows-x86_64.zip
```

## 4. Full Open-Source Code & Audit Surface
- Pure C++17 engine & GGUF/Safetensors JIT loaders: [`src/`](./src/)
- 20 Pure GLSL Vulkan 1.2 compute shaders: [`shaders/`](./shaders/)
- Automated regression & KV-Vault verification suites: [`scripts/`](./scripts/)
- Autonomous DEV ↔ QA Coding Studio: [`examples/agent-loop/`](./examples/agent-loop/)
- Full 164-task raw HumanEval CSV/JSON ledgers: [`docs/benchmarks/`](./docs/benchmarks/)
