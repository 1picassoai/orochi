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
367fb6542ccb82c743ce60da9672c117a1ba4552ff7b81539789332e94dd06cc  orochi
2c496a5ae0bd6cebe1738d9d63938208bf2a61220ab6e2e3359bc76dd6e04a89  orochi.exe
e7ebc1536fe6bf8e24b9de9b38f4e078729c8fd9acbb50cd707963df242efa69  orochi-v0.2.3-linux-x86_64.tar.gz
7aad6b45a6a2f16909791401757a7e46ced8e01b2988f00a3ee722747b2413ea  orochi-v0.2.3-windows-x86_64.zip
```

## 4. Full Open-Source Code & Audit Surface
- Pure C++17 engine & GGUF/Safetensors JIT loaders: [`src/`](./src/)
- 20 Pure GLSL Vulkan 1.2 compute shaders: [`shaders/`](./shaders/)
- Automated regression & KV-Vault verification suites: [`scripts/`](./scripts/)
- Autonomous DEV ↔ QA Coding Studio: [`examples/agent-loop/`](./examples/agent-loop/)
- Full 164-task raw HumanEval CSV/JSON ledgers: [`docs/benchmarks/`](./docs/benchmarks/)
