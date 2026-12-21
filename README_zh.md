<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <strong>中文</strong> &middot;
    <a href="./README_ja.md">日本語</a>
  </p>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p><strong>单张 8 GB 显卡运行 30B 稠密模型（27–29 tok/s）与 35B MoE 模型（38.1 tok/s）。</strong><br />
  Apache-2.0 开源单文件 C++17 + Vulkan 1.2 引擎（Windows &amp; Linux）&middot; 0% CUDA &middot; 0% Python &middot; 0% 投机解码水分。</p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="Apache 2.0" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/Release-v0.3.0-FF6B00.svg" alt="下载 v0.3.0" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2"><img src="https://img.shields.io/badge/Engineering%20Deep%20Dive-GitHub%20Wiki-1B1916.svg" alt="技术深度解析 Wiki" /></a>
    <a href="https://github.com/1picassoai/orochi/stargazers"><img src="https://img.shields.io/github/stars/1picassoai/orochi?style=flat&color=FF6B00" alt="GitHub Stars" /></a>
  </p>
</div>

---

## 选择平台（`v0.3.0`）

| 平台 | 硬件要求 | 8 GB 显卡实测（纯解码，0% 投机解码） | 直接下载 | 技术解析 |
| :--- | :--- | :--- | :--- | :--- |
| **Linux (`x86_64`)** | 8 GB+ Vulkan 1.2 显卡（NVIDIA / AMD） | **Muse-Glimmer-1.5 30B**（`15.7 GB` GGUF）on 8 GB RTX 3070：**27–29 tok/s**，**7.53 / 8.00 GiB 显存**，**32K 显存 KV** *(KV-Vault 支持 262K)* | [`orochi-v0.3.0-linux-x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-linux-x86_64) | [30B 如何塞进 8 GB 显存 →](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2) |
| **Windows (`x64`)** | 8 GB+ Vulkan 1.2 显卡（无需安装 CUDA） | **Qwen3.5-35B-A3B**（MoE GGUF）on 8 GB RTX 3070：**38.1 tok/s**，**262K KV-Vault** | [`orochi-v0.3.0-windows-x86_64.exe`](https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-windows-x86_64.exe) | [GitHub Wiki 主页 →](https://github.com/1picassoai/orochi/wiki) |

---

## 30 秒运行

**Linux (`x86_64`):**
```bash
chmod +x orochi-v0.3.0-linux-x86_64
./orochi-v0.3.0-linux-x86_64 run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

**Windows (PowerShell):**
```powershell
.\orochi-v0.3.0-windows-x86_64.exe run .\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

启动内置 **Web 聊天界面**（`http://127.0.0.1:8080`）以及 **OpenAI (`/v1/*`)** 与 **Ollama (`/api/*`)** 兼容接口，直接对接 **Cline、Roo Code、Cursor、Aider 与 Open WebUI**。

---

## 实测基准（单张 8 GB RTX 3070 · 纯 Vulkan 1.2）

| 模型 | 活跃显存 (`nvidia-smi`) | 纯解码速度 | 上下文 | 质量与说明 |
| :--- | :---: | :---: | :---: | :--- |
| **Meta `Muse-Glimmer-1.5-30B`** *(稠密 · Q4_K GGUF)* | **7.53 / 8.00 GiB** (`7775 MiB`) | **27.0–29.1 tok/s** *(8.8K 多轮对话 26.6 tok/s)* | **32K 显存** *(KV-Vault 262K)* | **100% 3.125-bit GPU 权重** (`W_q, W_o, W_gate, W_up, W_down`) + L2 热缓存 4 行 AVX2 尾层 · 多文件 TS+Jest `7.0–7.5 / 8` |
| **`Qwen3.5-35B-A3B`** *(MoE · Q4_K GGUF)* | **7.4 / 8.00 GiB** | **38.1 tok/s** | **262K KV-Vault** | 0% CUDA · 0% Python · 0 Vulkan 校验错误 |
| **`Qwen3.8-27B`** *(稠密)* | **7.5 / 8.00 GiB** | **16.8 tok/s** | **100K+** | 稠密双脑混合架构 |

> **完整底层架构与数学拆解：** [Running 30B Dense Models in 8 GB VRAM at 27 tok/s in Pure Vulkan 1.2 (GitHub Wiki)](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)

---

## 从源码编译（`g++` + Vulkan 1.2 · 约 10 秒）

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi probe
```

---

## 许可证

本项目采用 **[Apache License, Version 2.0](./LICENSE)** 开源许可证。
