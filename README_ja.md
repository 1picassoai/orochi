<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <a href="./README_zh.md">中文</a> &middot;
    <strong>日本語</strong>
  </p>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p>
    <strong>Pure C++17 · Vulkan 1.2 + Metal 4 · 単一バイナリ次世代推論エンジン</strong><br />
    <sub>DESIGNED BY 1PICASSOAI</sub>
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="Apache 2.0" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.4.1"><img src="https://img.shields.io/badge/Release-v0.4.1-FF6B00.svg" alt="Release v0.4.1" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2"><img src="https://img.shields.io/badge/Wiki-Architecture-1B1916.svg" alt="技術解説 Wiki" /></a>
    <a href="https://github.com/1picassoai/orochi/stargazers"><img src="https://img.shields.io/github/stars/1picassoai/orochi?style=flat&color=FF6B00" alt="GitHub Stars" /></a>
  </p>
</div>

---

## ネイティブ Anthropic `/v1/messages` API（Claude Code 対応）

単一バイナリにネイティブ `POST /v1/messages`、`POST /v1/messages/count_tokens`、ツール呼び出し、SSE ストリーミングを内蔵し、**Metal 4**・**Vulkan 1.2**・**Tiered MoE** でそのまま動作します：

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=orochi
claude --model orochi
```

---

## フロンティアモデル対応表（`v0.4.1`）

| モデルファミリー | パラメータ数 | ネイティブバックエンド＆アーキテクチャ | 特徴・実測値 |
| :--- | :---: | :--- | :--- |
| **Kimi-K2 / K2.5** | **`1,026B` (`1T`)** | Pure C++17 · Vulkan 1.2 + AVX-512 (`deepseek2`) | 単一 GPU **`6.7 GiB`** 密結合重み + 4K KV · 階層 MoE ルーティング |
| **Muse-Spark-Open** | **`816B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`muse-spark`) | **Latent-MoE** (256E top-8, 8192->4096) · **1M コンテキスト** Hybrid SWA/NoPE |
| **DeepSeek-V4.1-Flash** | **`763B`** | Pure C++17 · Vulkan 1.2 + AVX-512 + DSpark | ネイティブ階層 MoE + DSpark |
| **GLM-5** | **`744B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`glm-dsa`) | ネイティブ Lightning Indexer (`glm-dsa`) + 融合 Vulkan IQ シェーダー |
| **DeepSeek-R1 / V3** | **`671B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`deepseek2`) | ネイティブ MLA + MoE 推論（`IQ3_XXS`/`IQ3_S`/`IQ4_XS` ＆ K 量子化対応） |
| **Qwen3.5-397B-A17B** | **`397B`** | Pure C++17 · Vulkan 1.2 + AVX-512 | ネイティブ階層 MoE（OpenAI ＆ Anthropic `/v1/messages` API 対応） |
| **GLM-5.3-Flash** | **`321B`** | Pure C++17 · Vulkan 1.2 + AVX-512 (`glm5-next`) | **mHC-4 + KDA + NoPE-MLA**（34 KDA + 11 NoPE-MLA/DSA 層、288E top-8） |
| **Qwen3.8-Flash-Next** | **`180B`** | Pure C++17 · Vulkan 1.2 (JIT 4-bit S4) | 16 GB RTX 5080 で **`998,695` tok (1M ctx)** · **`14.53 GiB`** VRAM · HumanEval **152/164 (92.68%)** |

---

## ソースからビルド（Pure C++17 · 単一バイナリ）

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi --version
```

内蔵 **Web チャット UI**、**OpenAI (`/v1/chat/completions`)**、**Ollama (`/api/*`)**、**Anthropic (`/v1/messages`)** API を単一バイナリで利用できます。

---

## ライセンス

**[Apache License, Version 2.0](./LICENSE)** の下で公開されています。

**DESIGNED BY 1PICASSOAI**
