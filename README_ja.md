<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <a href="./README_zh.md">中文</a> &middot;
    <strong>日本語</strong>
  </p>

  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-icon.png" alt="OROCHI" width="104" height="104" />
  </a>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p>
    <a href="https://github.com/1picassoai/orochi#top"><img src="https://img.shields.io/badge/%E2%98%85%20IF%20YOU%20USE%20OROCHI%2C%20SHOW%20US%20SOME%20LOVE%20BY%20DROPPING%20A%20STAR%20ON%20GITHUB%20%E2%86%97-FF6B00?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="GitHubでOROCHIにスターを付ける" height="46" /></a>
  </p>

  <p><strong>Meta Muse-Glimmer-1.5 (30B) や Qwen3.5-35B を 8 GB GPU 1枚で実行。</strong><br />
  Windows &amp; Linux 対応・1 MB未満のオープンソース C++17 + Vulkan 1.2 単一バイナリ &middot; CUDA不要 &middot; Python不要。</p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases/latest"><img src="https://img.shields.io/badge/Download%20v0.2.3-Windows%20%26%20Linux-FF6B00?style=for-the-badge&amp;labelColor=1B1916" alt="v0.2.3 をダウンロード" /></a>
    <a href="https://github.com/1picassoai/orochi/releases"><img src="https://img.shields.io/github/downloads/1picassoai/orochi/total?style=for-the-badge&amp;color=215440&amp;labelColor=1B1916&amp;label=Downloads" alt="総ダウンロード数" /></a>
    <a href="https://github.com/1picassoai/orochi/stargazers"><img src="https://img.shields.io/github/stars/1picassoai/orochi?style=for-the-badge&amp;color=FF6B00&amp;labelColor=1B1916&amp;label=Stars" alt="GitHub Stars" /></a>
    <a href="https://orochi.juvina.ai"><img src="https://img.shields.io/badge/Configure%20%26%20Launch-Interactive%20Builder-215440?style=for-the-badge&amp;labelColor=1B1916" alt="コマンドビルダーで設定・起動" /></a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi_muse_glimmer_poster.jpg" alt="OROCHI v0.2.3 — 8 GB RTX 3070 で Meta Muse-Glimmer-1.5 (30B) を 19.1 tok/s・262K コンテキストで実行" width="100%" />
  </a>
</div>

---

## 30秒でインストール＆起動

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

`orochi run` に任意のローカル `.gguf`（7B〜35B：Meta `Muse-Glimmer-1.5-30B`、`Qwen3.5-35B-A3B` など）または Hugging Face リポジトリを指定するだけで、`http://127.0.0.1:8080/v1` にローカル Web チャット UI と OpenAI 互換 API が起動し、**Cline・Cursor・Aider・Open WebUI** からそのまま接続できます。

---

## 実機計測ベンチマーク（コンシューマー GPU 1枚）

| モデル | GPU | 生成速度 | コンテキスト (KV-Vault) |
| :--- | :--- | :---: | :---: |
| **Meta `Muse-Glimmer-1.5-30B`** *(Apache-2.0 · `.gguf`)* | **8 GB RTX 3070** | **19.1 tok/s** | **262K** *(常駐 VRAM 38 MB)* |
| **`Qwen3.5-35B-A3B`** *(MoE · `.gguf`)* | **8 GB RTX 3070** | **38.1 tok/s** | **262K** *(常駐 VRAM 25 MB)* |
| **`Qwen3.8-27B`** *(Dense)* | **8 GB RTX 3070** | **16.8 tok/s** | **100K+** |
| **`Gemma-4-31B-it`** *(Dense)* | **16 GB RTX A4000** | **18.4 tok/s** | **32K** *(HumanEval 96.3%)* |

インタラクティブコマンドビルダー・対応モデル一覧・164タスク生データ CSV → **[orochi.juvina.ai](https://orochi.juvina.ai)**

---

<details>
<summary><strong>ソースからビルド（約10秒 · g++ &amp; Vulkan 1.2）</strong></summary>

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi probe
```

</details>

<details>
<summary><strong>Cline・Cursor・Aider・Open WebUI との接続</strong></summary>

| ツール | 設定 |
| :--- | :--- |
| **Cline / Roo Code** | OpenAI Compatible · Base URL: `http://127.0.0.1:8080/v1` · Key: `orochi` · Model: `orochi` |
| **Aider** | `OPENAI_API_BASE=http://127.0.0.1:8080/v1 OPENAI_API_KEY=orochi aider --model openai/orochi` |
| **Open WebUI / Cursor** | Base URL: `http://127.0.0.1:8080/v1` · Model: `orochi` |

</details>

<details>
<summary><strong>自律型 DEV ↔ QA コーディングスタジオ＆アーキテクチャ</strong></summary>

- **DEV ↔ QA スタジオ:** `python3 examples/agent-loop/orochi_studio.py --orochi-url http://127.0.0.1:8080 --port 8081`
- **ソース＆シェーダー:** [`src/`](./src/) に純 C++17 エンジン、[`shaders/`](./shaders/) に 20 本の GLSL Vulkan 1.2 コンピュートシェーダー
- **セキュリティ＆チェックサム:** [SECURITY.md](./SECURITY.md)

</details>

---

## ライセンス

- **オープンソース:** [GNU AGPL-3.0](./LICENSE) — 個人開発者・研究者・オープンソースプロジェクトは無料。
- **エンタープライズ／商用:** [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) — クローズドソース組み込み・OEM・商用 SaaS 向け。
