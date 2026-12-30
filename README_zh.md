<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <strong>中文</strong> &middot;
    <a href="./README_ja.md">日本語</a>
  </p>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p>
    <strong>Pure C++17 · Vulkan 1.2 + Metal 4 · 单文件前沿推理引擎</strong><br />
    <sub>DESIGNED BY 1PICASSOAI</sub>
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="Apache 2.0" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.4.1"><img src="https://img.shields.io/badge/Release-v0.4.1-FF6B00.svg" alt="Release v0.4.1" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2"><img src="https://img.shields.io/badge/Wiki-Architecture-1B1916.svg" alt="技术深度解析 Wiki" /></a>
    <a href="https://github.com/1picassoai/orochi/stargazers"><img src="https://img.shields.io/github/stars/1picassoai/orochi?style=flat&color=FF6B00" alt="GitHub Stars" /></a>
  </p>
</div>

---

## 原生 Anthropic `/v1/messages` 接口（Claude Code 即插即用）

单文件二进制内置原生 `POST /v1/messages`、`POST /v1/messages/count_tokens`、工具调用与 SSE 流式输出，覆盖 **Metal 4**、**Vulkan 1.2** 与 **Tiered MoE**：

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=orochi
claude --model orochi
```

---

## 前沿模型矩阵（`v0.4.1`）

| 模型系列 | 参数量 | 原生后端与架构 | 架构特性与实测能力 |
| :--- | :---: | :--- | :--- |
| **Kimi-K2 / K2.5** | **`1,026B` (`1T`)** | Pure C++17 · Vulkan 1.2 + AVX-512 (`deepseek2`) | 单卡 **`6.7 GiB`** 稠密权重 + 4K KV · 分层 MoE 路由 |
| **Muse-Spark-Open** | **`816B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`muse-spark`) | **Latent-MoE** (256E top-8, 8192->4096) · **1M 上下文** Hybrid SWA/NoPE |
| **DeepSeek-V4.1-Flash** | **`763B`** | Pure C++17 · Vulkan 1.2 + AVX-512 + DSpark | 原生分层 MoE + DSpark 辅助预测 |
| **GLM-5** | **`744B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`glm-dsa`) | 原生 Lightning Indexer (`glm-dsa`) + 融合 Vulkan IQ 着色器 |
| **DeepSeek-R1 / V3** | **`671B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`deepseek2`) | 原生 MLA + MoE 推理，支持 `IQ3_XXS`/`IQ3_S`/`IQ4_XS` 与 K 量化 |
| **Qwen3.5-397B-A17B** | **`397B`** | Pure C++17 · Vulkan 1.2 + AVX-512 | 原生分层 MoE，支持 OpenAI 与 Anthropic `/v1/messages` API |
| **GLM-5.3-Flash** | **`321B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`glm5-next`) | **mHC-4 + KDA + NoPE-MLA**（34 层 KDA + 11 层 NoPE-MLA/DSA，288E top-8） |
| **Qwen3.8-Flash-Next** | **`180B`** | Pure C++17 · Vulkan 1.2 (JIT 4-bit S4) | 单张 16 GB RTX 5080 实测 **`998,695` tok (1M ctx)** · **`14.53 GiB`** 显存 · HumanEval **152/164 (92.68%)** |

---

## 快速编译与运行（Pure C++17 · 单文件二进制）

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi --version
```

内置 **Web 聊天界面**、**OpenAI (`/v1/chat/completions`)**、**Ollama (`/api/*`)** 与 **Anthropic (`/v1/messages`)** 兼容接口。

---

## 许可证

本项目采用 **[Apache License, Version 2.0](./LICENSE)** 开源许可证。

**DESIGNED BY 1PICASSOAI**
