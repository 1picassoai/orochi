<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <a href="./README_de.md">Deutsch</a> &middot;
    <a href="./README_ja.md">日本語</a> &middot;
    <strong>中文</strong>
  </p>

  <h1>OROCHI 大蛇</h1>

  <h2><strong>AI FOR EVERYONE.</strong></h2>

  <p>
    <strong>纯 CPU 配置（0 GB VRAM）：零售 12 核桌面 CPU 零 GPU 运行 Qwen4-35B-A3B 达 35-40 tok/s（仅占 22 GiB 内存），106B GLM-4.5-Air 达 25-30 tok/s。</strong><br />
    Pure C++17 单文件二进制 &middot; 纯 CPU (AVX-512 / AVX2 / NEON) &middot; Vulkan 1.2 (Linux / Windows) &middot; Metal 4 (Apple Silicon)
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="Apache 2.0" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.4.3"><img src="https://img.shields.io/badge/Release-v0.4.3-FF6B00.svg" alt="Release v0.4.3" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM"><img src="https://img.shields.io/badge/Wiki-CPU%20Architecture-1B1916.svg" alt="CPU 架构 Wiki" /></a>
  </p>
</div>

---

OROCHI 是零 Python 运行时依赖的独立 Pure C++17 推理引擎与服务端。单个二进制文件内置 OpenAI（`/v1/chat/completions`）、Anthropic（`/v1/messages`，即插即用 Claude Code）、Ollama（`/api/*`）接口与 Web 界面。

**架构解析视频（78 秒）：** [如何用纯 CPU（0 GB VRAM）运行 106B GLM-4.5-Air](https://youtu.be/BZdxq26chaM)

## 快速开始

### 1. 纯 CPU 模式（`orochi-cpu`，0 GB VRAM）

仅需 C++17 编译器（`g++` 或 `clang++`）与 `make`：

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make orochi-cpu && make test-cpu

# 纯 CPU 运行 Qwen4-35B-A3B（0 GB VRAM，自动挂载同目录 dflash*.gguf，Engram 占 0 B 内存）
./build/orochi-cpu serve ./Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --auto-tune --slots 4 --port 8080

# 106B GLM-4.5-Air（自动启用内置 MTP 预测头）
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080

# 通用 GGUF 即插即用（Qwen2/3/3.5/3.6/4、GLM-4/4.5、Gemma 2/3/4、Llama、Mistral/Mixtral、Phi）
./build/orochi-cpu serve ./any-model.gguf --auto-tune --slots 4 --port 8080
```

### 2. GPU 后端（Vulkan 1.2 / Metal 4）

```bash
make -j$(nproc)
./build/orochi serve ./model.gguf --port 8080
```

### 3. 连接 Claude Code（或任意 OpenAI 客户端）

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=orochi
claude --model orochi
```

### 4. 安装遇到问题？

如果在编译、硬件配置或运行模型时遇到困难，欢迎直接[提交 GitHub Issue](https://github.com/1picassoai/orochi/issues/new)，我们的团队会尽快协助解决，通常在 24 小时内回复。

---

## 实测速度基准

以下每一行均在真实硬件上端到端实测，并附贪婪解码（`temp = 0.0`）质量验证：

| 模型 | 后端与硬件 | 内存 / 显存 | 实测解码速度 | 质量与说明 |
| :--- | :--- | :---: | :---: | :--- |
| **Qwen4-35B-A3B (35B)** | 纯 CPU（`0 GB VRAM`，零售 12 核 Ryzen 9 7900X，`63 GB/s` DDR5，AVX-512） | `20.8 - 22.1 GiB` (`UD-Q4_K_M`)<br />`33.4 GiB` (`Q8_0`) | **35.1 - 39.6 tok/s** (`UD-Q4_K_M`，20K 上下文)<br />**29.1 tok/s** (`Q8_0`)<br />**39.6 tok/s** 4 用户总计 | 自动挂载 DFlash2（`4.5-5.1` tok/pass）· `192 tok/s` 预填充 · Engram `0 B` 内存 · `48.5x` `IQ4_XS` SIMD |
| **GLM-4.5-Air (106B)** | 纯 CPU（`0 GB VRAM`，48 核 Zen 5 EPYC） | `63.1 GiB` 内存 | **25 - 30 tok/s** 单用户<br />**22 tok/s x2**（总计 `42.4`） | HumanEval 144/164 (87.8%) · 内置 MTP (`1.24x`) · 3 用户各 `14.8 tok/s`（总计 `43.0`） |
| **Qwen3.6-35B-A3B (35B)** | 纯 CPU（`0 GB VRAM`，Ryzen 9950X，32 GB） | `~21 GB` 内存 | **32 - 36 tok/s** | 10K 上下文稳定 `32 tok/s` · 原生 MTP + Cruise Control |
| **Qwen3.8-Flash-Next (180B)** | Vulkan 1.2（`16 GB` RTX 5080） | `14.53 GiB` 显存 | **30 - 34 tok/s** | HumanEval 152/164 (92.7%) · 1M 上下文 `19 tok/s`（`1.1s` SSD `.orokv` 恢复） |
| **Muse-Glimmer-1.5 (30B)** | Metal 4（`16 GB` Apple M5） | `11.17 GiB` | **22 - 32 tok/s** | HumanEval 156/164 (95.1%) · 批处理 `168.8 tok/s`（`--slots 1..32`） |

同时通过能力驱动的 GGUF 自动检测支持：Llama 3/4、Mistral/Mixtral、Phi 3/4、DeepSeek-R1/V3 (671B)、DeepSeek-V4.1-Flash (763B)、Kimi-K2 (1T)、Muse-Spark-Open (816B)、GLM-5 (744B)、GLM-5.3-Flash (321B)、Qwen3.5 (397B) 及 Gemma 4 (26B/E2B/E4B)。完整清单见 [Models Support Wiki](https://github.com/1picassoai/orochi/wiki/Models-Support)。

---

## 技术文档与深度解析

- **[纯 CPU 架构与多用户实测 Wiki](https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM)**（`docs/CPU_WIKI.md`）：单用户、2/3/4 用户并发、Cruise Control、MTP 字节级一致性及可选 `--compile` 安全说明。
- **[社区实测报告 (Community Field Reports)](https://github.com/1picassoai/orochi/wiki/Community-Field-Reports)**：来自 GitHub Issues 的独立硬件用户实测、问题反馈与修复记录。
- **[Linux / Windows Vulkan 1.2 指南](./docs/VULKAN.md)**：16 GB 显存 180B 1M 上下文 `.orokv` 缓存与 8 GB 显存 30B 稠密模型。
- **[macOS Apple Silicon 指南](./docs/APPLE_SILICON.md)**：原生 Metal 4 引擎与连续批处理。
- **[引擎架构契约](./ARCHITECTURE.md)**：38 节点无环依赖图、硬件与模型桥接探测（`orochi-cpu probe`）、通用推测解码接口（`ISpecDrafter`）与 `make check-arch` 检查规则。

---

## 支持硬件与测试

OROCHI 免费开源并采用 Apache-2.0 许可。如果它帮你省下了 GPU 或云端成本，欢迎赞助真机 CPU/GPU 测试服务器以基准评测更多开源模型：[在 Ko-fi 支持我们](https://ko-fi.com/picassoai)。

---

## 许可证

本项目采用 [Apache License 2.0](./LICENSE) 开源许可证。
