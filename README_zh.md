<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <strong>中文</strong> &middot;
    <a href="./README_ja.md">日本語</a>
  </p>

  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-icon.png" alt="OROCHI" width="112" height="112" />
  </a>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p>
    <a href="https://github.com/1picassoai/orochi#top"><img src="https://img.shields.io/badge/%E2%98%85%20IF%20YOU%20USE%20OROCHI%2C%20SHOW%20US%20SOME%20LOVE%20BY%20DROPPING%20A%20STAR%20ON%20GITHUB%20%E2%86%97-FF6B00?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Star OROCHI on GitHub" height="46" /></a>
  </p>

  <p><strong>在单张 8 GB 消费级显卡上流畅运行 Meta Muse-Glimmer-1.5 (30B, 19.1 tok/s) 与 Qwen3.5-35B-A3B (38 tok/s) —— 262K 上下文（KV-Vault），支持 Windows &amp; Linux，纯 C++17 + Vulkan 1.2（0% CUDA、0% Python）。</strong></p>

  <p>
    开源（<strong>AGPL-3.0 + 商业授权</strong>）单一 <strong>&lt;1 MB</strong> 原生可执行文件，支持直接加载本地量化 <code>.gguf</code> 与标准 Hugging Face <code>.safetensors</code>，内置 GPU 自动探测、GPU + 内存双脑协同以及 OpenAI 兼容 API。
  </p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases/latest"><img src="https://img.shields.io/badge/Download%20v0.2.3-Windows%20%26%20Linux%20x86__64-FF6B00?style=for-the-badge&amp;labelColor=1B1916" alt="Release v0.2.3" /></a>
    <img src="https://img.shields.io/badge/Meta%20Muse--Glimmer--1.5%2030B-19.1%20tok%2Fs%20%7C%20262K%20ctx-B8351A?style=flat-square" alt="Muse-Glimmer-1.5 30B" />
    <img src="https://img.shields.io/badge/Qwen3.5%2035B%20MoE%208GB-38.1%20tok%2Fs%20%7C%20262K%20ctx-215440?style=flat-square" alt="35B MoE" />
  </p>

  <p>
    <a href="./INSTALL.md"><strong>安装与快速开始</strong></a> &middot;
    <a href="https://orochi.juvina.ai/proof.html"><strong>真实难题实战证明 (&lt;think&gt; + 代码)</strong></a> &middot;
    <a href="https://orochi.juvina.ai/benchmarks.html">164 题 HumanEval 完整审计</a> &middot;
    <a href="https://orochi.juvina.ai">官网</a> &middot;
    <a href="https://github.com/1picassoai/orochi/issues">Issues 反馈</a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-architecture.gif" alt="OROCHI — 纯 Vulkan 1.2 裸金属推理引擎" width="100%" />
  </a>
</div>

---

## 两行命令安装并运行（Linux `x86_64` · 支持 NVIDIA / AMD / Intel Vulkan 1.2）

OROCHI **不绑定单一模型**，无需下载魔改权重，直接指向任意标准 Hugging Face 仓库或本地 `.safetensors` 目录即可：

```bash
# 1. 一键安装仅 847 KB 的 OROCHI 单文件引擎（0% CUDA · 0% Python · 0% PyTorch）
curl -fsSL https://orochi.juvina.ai/install.sh | sh

# 2. 在 8 GB 显卡上直接运行 55.6 GB 全稠密 27B 或 71.9 GB 35B MoE 模型：
orochi run Qwen/Qwen3.8-27B --port 8080
# 或
orochi run Qwen/Qwen3.5-35B-A3B --port 8080
```

**首次运行会自动完成：**
1. **硬件探测（`orochi probe`）** — 0.2 秒实测显存容量与真实带宽。
2. **自动解析模型（`config.json`）** — 自动识别 Dense / MoE 结构并适配你的硬件。
3. **流式单分片打包** — 每次仅处理一个 `.safetensors` 分片并保存本地 `.oro` 缓存，自动清理临时文件。
4. **立即启动服务** — 自动拉起本地 **Web 对话界面**（`http://127.0.0.1:8080`）和 **OpenAI 兼容 API**（`/v1/chat/completions`），可直接接入 Cursor、Cline、Codex 等工具。

---

## 实测 164/164 官方 HumanEval 基准（`v0.2.0` · 单张 8 GB RTX 3070）

以下全部数据均在单张消费级 **8 GB RTX 3070** 上实测（单并发 `B=1` 官方 `pass@1`、无批处理作弊、无草稿投机、**0% CUDA、0% Python、0% PyTorch**）：

| 模型 | 原始 BF16 体积 | 运行模式 | 实测显存占用 | 真实 `B=1` 速度 | 官方 HumanEval (`pass@1`) |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Qwen/Qwen3.8-27B**<br />*（27.8B 全稠密）* | `55.6 GB` | 混合 4-bit / 2-bit · 双脑协同 | **`7.47 / 8 GB`** | **`16.77 tok/s` 平均**<br />*（峰值 `17.62 tok/s`）* | **`78.05%`** (`128/164`) · 原始 [CSV](./docs/benchmarks/qwen38_27b_humaneval_164.csv) |
| **Qwen/Qwen3.5-35B-A3B**<br />*（35B MoE · 3B 激活）* | `71.9 GB` | 全 4-bit · 双脑协同 | **`7.38 / 8 GB`** | **`21.35 tok/s` 平均**<br />*（峰值 `31.15 tok/s`）* | **`90.85%`** (`149/164`) · 原始 [CSV](./docs/benchmarks/moe_humaneval_164.csv) |

> 全部 164 题原始 CSV/JSON（包含每一道通过与失败的记录）均公开发布在 [`/docs/benchmarks`](./docs/benchmarks/) 与 **[orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)**。

---

## 即将支持的模型路线

OROCHI 面向主流开源权重打造，**不绑定单一模型**。接下来将陆续支持：
- **GLM-4.5 Air**（智谱 AI）
- **Ling**（百灵 / InclusionAI）
- **Gemma**（Google）
- **持续跟进全部最新主流开源大模型**（Dense 与 MoE）—— 欢迎在 [GitHub Issues](https://github.com/1picassoai/orochi/issues) 留言你想优先支持的模型。

---

## 社区与支持

- **问题反馈与新模型测试：** 欢迎在 **[GitHub Issues](https://github.com/1picassoai/orochi/issues)** 贴出你的 `orochi probe` 输出和想测试的模型名称（支持中文提问）。
- **联系作者：** [vinn.joseph@Juvina.onmicrosoft.com](mailto:vinn.joseph@Juvina.onmicrosoft.com)
