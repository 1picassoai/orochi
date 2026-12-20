<div align="center">
  <p>
    <strong>English</strong> &middot;
    <a href="./README_zh.md">中文</a> &middot;
    <a href="./README_ja.md">日本語</a>
  </p>

  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-icon.png" alt="OROCHI" width="104" height="104" />
  </a>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p>
    <a href="https://github.com/1picassoai/orochi#top"><img src="https://img.shields.io/badge/%E2%98%85%20IF%20YOU%20USE%20OROCHI%2C%20SHOW%20US%20SOME%20LOVE%20BY%20DROPPING%20A%20STAR%20ON%20GITHUB%20%E2%86%97-FF6B00?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Star OROCHI on GitHub" height="46" /></a>
  </p>

  <p><strong>Run Meta Muse-Glimmer-1.5 (30B) and Qwen3.5-35B on a single 8 GB GPU.</strong><br />
  Single &lt;1 MB open-source C++17 + Vulkan 1.2 binary for Windows &amp; Linux &middot; Zero CUDA &middot; Zero Python.</p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases/latest"><img src="https://img.shields.io/badge/Download%20v0.2.3-Windows%20%26%20Linux-FF6B00?style=for-the-badge&amp;labelColor=1B1916" alt="Download v0.2.3" /></a>
    <a href="https://github.com/1picassoai/orochi/releases"><img src="https://img.shields.io/github/downloads/1picassoai/orochi/total?style=for-the-badge&amp;color=215440&amp;labelColor=1B1916&amp;label=Downloads" alt="Total Release Downloads" /></a>
    <a href="https://github.com/1picassoai/orochi/stargazers"><img src="https://img.shields.io/github/stars/1picassoai/orochi?style=for-the-badge&amp;color=FF6B00&amp;labelColor=1B1916&amp;label=Stars" alt="GitHub Stars" /></a>
    <a href="https://orochi.juvina.ai"><img src="https://img.shields.io/badge/Configure%20%26%20Launch-Interactive%20Builder-215440?style=for-the-badge&amp;labelColor=1B1916" alt="Configure & Launch" /></a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi_muse_glimmer_poster.jpg" alt="OROCHI v0.2.3 — Run Meta Muse-Glimmer-1.5 (30B) at 19.1 tok/s on an 8 GB RTX 3070 with 262K Context" width="100%" />
  </a>
</div>

---

## Install & Run in 30 Seconds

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

Point `orochi run` at any local `.gguf` (Meta `Muse-Glimmer-1.5-30B`, `Qwen3.5-35B-A3B`, etc.) or Hugging Face repo — opens a local Web Chat UI and OpenAI-compatible API at `http://127.0.0.1:8080/v1` for **Cline, Cursor, Aider & Open WebUI**.

---

## Live-Verified Speed (Single Consumer GPUs)

| Model | GPU | Speed | Context (KV-Vault) |
| :--- | :--- | :---: | :---: |
| **Meta `Muse-Glimmer-1.5-30B`** *(Apache-2.0 · `.gguf`)* | **8 GB RTX 3070** | **19.1 tok/s** | **262K** *(38 MB hot VRAM)* |
| **`Qwen3.5-35B-A3B`** *(MoE · `.gguf`)* | **8 GB RTX 3070** | **38.1 tok/s** | **262K** *(25 MB hot VRAM)* |
| **`Qwen3.8-27B`** *(Dense)* | **8 GB RTX 3070** | **16.8 tok/s** | **100K+** |
| **`Gemma-4-31B-it`** *(Dense)* | **16 GB RTX A4000** | **18.4 tok/s** | **32K** *(96.3% HumanEval)* |

Full interactive command builder, models catalog & raw 164-task CSV ledgers → **[orochi.juvina.ai](https://orochi.juvina.ai)**

---

<details>
<summary><strong>Build from Source (10 seconds · g++ &amp; Vulkan 1.2)</strong></summary>

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi probe
```

</details>

<details>
<summary><strong>Connect Cline, Cursor, Aider &amp; Open WebUI</strong></summary>

| Tool | Settings |
| :--- | :--- |
| **Cline / Roo Code** | OpenAI Compatible · Base URL: `http://127.0.0.1:8080/v1` · Key: `orochi` · Model: `orochi` |
| **Aider** | `OPENAI_API_BASE=http://127.0.0.1:8080/v1 OPENAI_API_KEY=orochi aider --model openai/orochi` |
| **Open WebUI / Cursor** | Base URL: `http://127.0.0.1:8080/v1` · Model: `orochi` |

</details>

<details>
<summary><strong>Autonomous DEV ↔ QA Coding Studio &amp; Architecture</strong></summary>

- **DEV ↔ QA Studio:** `python3 examples/agent-loop/orochi_studio.py --orochi-url http://127.0.0.1:8080 --port 8081`
- **Source & Shaders:** Pure C++17 engine in [`src/`](./src/) + 20 GLSL Vulkan 1.2 compute shaders in [`shaders/`](./shaders/)
- **Security & Checksums:** [SECURITY.md](./SECURITY.md)

</details>

---

## License

- **Open Source:** [GNU AGPL-3.0](./LICENSE) — free for indie developers, researchers, and open-source projects.
- **Enterprise / Commercial:** [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) — for closed-source embedding, OEM bundling, or commercial SaaS.
