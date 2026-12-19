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
dcf34460d61a04ca2b0be170e632e8f77373aec37648788ce85dee10c59f3e86  orochi
2b38edcc33d210a06a32a31c08581bee95ff7aabf00865e6b51a2b707dc55b9c  orochi.exe
117b5d959c53ff7e168d03110fe12d7d4849ca8f636c07d47153fe8bda84ee83  orochi-v0.2.3-linux-x86_64.tar.gz
aef02b6a14d1c9ffd13ee86547b064b861e39f36fb95e6f1be3704e95c77ba45  orochi-v0.2.3-windows-x86_64.zip
```

## 4. Full Open-Source Code & Audit Surface
- Pure C++17 engine & GGUF/Safetensors JIT loaders: [`src/`](./src/)
- 20 Pure GLSL Vulkan 1.2 compute shaders: [`shaders/`](./shaders/)
- Automated regression & KV-Vault verification suites: [`scripts/`](./scripts/)
- Autonomous DEV ↔ QA Coding Studio: [`examples/agent-loop/`](./examples/agent-loop/)
- Full 164-task raw HumanEval CSV/JSON ledgers: [`docs/benchmarks/`](./docs/benchmarks/)
