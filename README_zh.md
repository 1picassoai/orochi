<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <strong>中文</strong> &middot;
    <a href="./README_ja.md">日本語</a>
  </p>

  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-icon.png" alt="OROCHI" width="104" height="104" />
  </a>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p>
    <a href="https://github.com/1picassoai/orochi#top"><img src="https://img.shields.io/badge/%E2%98%85%20IF%20YOU%20USE%20OROCHI%2C%20SHOW%20US%20SOME%20LOVE%20BY%20DROPPING%20A%20STAR%20ON%20GITHUB%20%E2%86%97-FF6B00?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="在 GitHub 为 OROCHI 点亮 Star" height="46" /></a>
  </p>

  <p><strong>单张 8 GB 显卡运行 Meta Muse-Glimmer-1.5 (30B) 与 Qwen3.5-35B。</strong><br />
  开源单文件 &lt;1 MB C++17 + Vulkan 1.2 引擎（支持 Windows &amp; Linux）&middot; 无需 CUDA &middot; 无需 Python。</p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases/latest"><img src="https://img.shields.io/badge/Download%20v0.2.3-Windows%20%26%20Linux-FF6B00?style=for-the-badge&amp;labelColor=1B1916" alt="下载 v0.2.3" /></a>
    <a href="https://github.com/1picassoai/orochi/releases"><img src="https://img.shields.io/github/downloads/1picassoai/orochi/total?style=for-the-badge&amp;color=215440&amp;labelColor=1B1916&amp;label=Downloads" alt="总下载量" /></a>
    <a href="https://github.com/1picassoai/orochi/stargazers"><img src="https://img.shields.io/github/stars/1picassoai/orochi?style=for-the-badge&amp;color=FF6B00&amp;labelColor=1B1916&amp;label=Stars" alt="GitHub Stars" /></a>
    <a href="https://orochi.juvina.ai"><img src="https://img.shields.io/badge/Configure%20%26%20Launch-Interactive%20Builder-215440?style=for-the-badge&amp;labelColor=1B1916" alt="在线配置与启动命令生成器" /></a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi_muse_glimmer_poster.jpg" alt="OROCHI v0.2.3 — 在 8 GB RTX 3070 上以 19.1 tok/s 与 262K 上下文运行 Meta Muse-Glimmer-1.5 (30B)" width="100%" />
  </a>
</div>

---

## 30 秒安装与运行

**Windows (PowerShell):**
```powershell
irm https://orochi.juvina.ai/install.ps1 | iex
orochi run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ctx 262144 --port 8080
```

**Linux (`x86_64`):**
```bash
curl -fsSL https://orochi.juvina.ai/install.sh | sh
orochi run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ctx 262144 --port 8080
```

将 `orochi run` 指向任意本地 `.gguf` 模型（7B–35B：Meta `Muse-Glimmer-1.5-30B`、`Qwen3.5-35B-A3B` 等）或 Hugging Face 仓库，即可在 `http://127.0.0.1:8080/v1` 启动本地 Web 聊天界面与 OpenAI 兼容 API，无缝接入 **Cline、Cursor、Aider 与 Open WebUI**。

---

## 实测速度（单张消费级显卡）

| 模型 | 显卡 | 生成速度 | 上下文 (KV-Vault) |
| :--- | :--- | :---: | :---: |
| **Meta `Muse-Glimmer-1.5-30B`** *(Apache-2.0 · `.gguf`)* | **8 GB RTX 3070** | **19.1 tok/s** | **262K** *(热显存仅 38 MB)* |
| **`Qwen3.5-35B-A3B`** *(MoE · `.gguf`)* | **8 GB RTX 3070** | **38.1 tok/s** | **262K** *(热显存仅 25 MB)* |
| **`Qwen3.8-27B`** *(Dense)* | **8 GB RTX 3070** | **16.8 tok/s** | **100K+** |
| **`Gemma-4-31B-it`** *(Dense)* | **16 GB RTX A4000** | **18.4 tok/s** | **32K** *(HumanEval 96.3%)* |

完整交互式命令生成器、支持模型目录与 164 题原始 CSV 基准数据 → **[orochi.juvina.ai](https://orochi.juvina.ai)**

---

<details>
<summary><strong>从源码编译（10 秒 · g++ &amp; Vulkan 1.2）</strong></summary>

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi probe
```

</details>

<details>
<summary><strong>接入 Cline、Cursor、Aider 与 Open WebUI</strong></summary>

| 工具 | 配置 |
| :--- | :--- |
| **Cline / Roo Code** | OpenAI Compatible · Base URL: `http://127.0.0.1:8080/v1` · Key: `orochi` · Model: `orochi` |
| **Aider** | `OPENAI_API_BASE=http://127.0.0.1:8080/v1 OPENAI_API_KEY=orochi aider --model openai/orochi` |
| **Open WebUI / Cursor** | Base URL: `http://127.0.0.1:8080/v1` · Model: `orochi` |

</details>

<details>
<summary><strong>自主 DEV ↔ QA 编程工作室与底层架构</strong></summary>

- **DEV ↔ QA 工作室:** `python3 examples/agent-loop/orochi_studio.py --orochi-url http://127.0.0.1:8080 --port 8081`
- **源码与着色器:** 纯 C++17 引擎位于 [`src/`](./src/)，20 个 GLSL Vulkan 1.2 计算着色器位于 [`shaders/`](./shaders/)
- **安全与校验和:** [SECURITY.md](./SECURITY.md)

</details>

---

## 许可证

- **开源版:** [GNU AGPL-3.0](./LICENSE) — 面向独立开发者、研究者与开源项目免费使用。
- **企业／商业版:** [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) — 适用于闭源集成、OEM 预装或商业 SaaS 服务。
