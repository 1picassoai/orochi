# Security & Independent Verification

Never run an unknown binary blindly. OROCHI's complete Pure C++17 + Vulkan 1.2 source code (`src/`, `shaders/`, `Makefile`) is open source under **AGPL-3.0** so you can audit every line and compile from source in 10 seconds — or independently verify our prebuilt `v0.2.2` release binaries below.

## 1. Zero-Network / Air-Gapped Verification
`orochi probe` makes **zero network calls**. You can run `orochi probe` or `orochi run ./model.gguf` completely offline inside **Windows Sandbox** or **`docker run --network=none`**.

## 2. Minimal OS Import Surface
- **Windows (`orochi.exe`):** Imports **only 4 standard OS DLLs** — `KERNEL32.dll`, `msvcrt.dll`, `WS2_32.dll`, and `vulkan-1.dll`.
- **Zero admin elevation**, zero registry writes, zero background daemons, zero telemetry.

## 3. SHA-256 Checksums (`v0.2.2`)
Verify directly against [`SHA256SUMS.txt`](https://github.com/1picassoai/orochi/releases/download/v0.2.2/SHA256SUMS.txt):
```text
eebad34c1d08933066aae4e70df661dd0f4decd4a9c9a48961c9ee85c4039b44  orochi
ab786348f1875db1409df337d55e22016adb174881be1311729c2cdeceb3aed7  orochi.exe
03748f539bd6df5e414bafb5a59e6d07cf8e3c7a0abcd503aee4863175b0525f  orochi-v0.2.2-linux-x86_64.tar.gz
f4b1c9941f3e350019516eb4a08c416c419e9cb9900b10f5be9fbde5a79c28b7  orochi-v0.2.2-windows-x86_64.zip
```

## 4. Full Open-Source Code & Audit Surface
- Pure C++17 engine & GGUF/Safetensors JIT loaders: [`src/`](./src/)
- 20 Pure GLSL Vulkan 1.2 compute shaders: [`shaders/`](./shaders/)
- Automated regression & KV-Vault verification suites: [`scripts/`](./scripts/)
- Autonomous DEV ↔ QA Coding Studio: [`examples/agent-loop/`](./examples/agent-loop/)
- Full 164-task raw HumanEval CSV/JSON ledgers: [`docs/benchmarks/`](./docs/benchmarks/)
