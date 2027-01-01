<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <a href="./README_zh.md">中文</a> &middot;
    <strong>日本語</strong>
  </p>

  <h1>OROCHI 大蛇</h1>

  <h2><strong>AI FOR EVERYONE.</strong></h2>

  <p>
    <strong>CPU 専用構成（0 GB VRAM）に対応：GPU なしで 106B モデルを単一 25-30 tok/s、2 ユーザー同時各 22 tok/s で動作。</strong><br />
    Pure C++17 単一バイナリ &middot; Pure CPU (AVX-512 / AVX2 / NEON) &middot; Vulkan 1.2 (Linux / Windows) &middot; Metal 4 (Apple Silicon)
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="Apache 2.0" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.4.2"><img src="https://img.shields.io/badge/Release-v0.4.2-FF6B00.svg" alt="Release v0.4.2" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM"><img src="https://img.shields.io/badge/Wiki-CPU%20Architecture-1B1916.svg" alt="CPU アーキテクチャ Wiki" /></a>
  </p>
</div>

---

OROCHI は Python ランタイム不要の独立した Pure C++17 推論エンジン＆サーバーです。単一バイナリに OpenAI（`/v1/chat/completions`）、Anthropic（`/v1/messages`、Claude Code そのまま接続可能）、Ollama（`/api/*`）API と Web UI を内蔵しています。

**アーキテクチャ解説動画（78 秒）：** [Pure CPU（0 GB VRAM）で 106B GLM-4.5-Air を動かす仕組み](https://youtu.be/BZdxq26chaM)

## クイックスタート

### 1. Pure CPU（`orochi-cpu`、0 GB VRAM）

必要なのは C++17 コンパイラ（`g++` または `clang++`）と `make` のみです：

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make orochi-cpu && make test-cpu

# 106B GLM-4.5-Air（内蔵 MTP ヘッドを自動検出）
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080

# 32 GB デスクトップ CPU で 35B Qwen3.6-35B-A3B を実行
./build/orochi-cpu serve ./Qwen3.6-35B-A3B.gguf --draft ./qwen36_mtp.gguf --auto-tune --cruise --slots 4 --port 8080
```

### 2. GPU バックエンド（Vulkan 1.2 / Metal 4）

```bash
make -j$(nproc)
./build/orochi serve ./model.gguf --port 8080
```

### 3. Claude Code（または OpenAI 互換クライアント）を接続

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=orochi
claude --model orochi
```

### 4. インストールでお困りですか？

ビルドやハードウェア設定、モデル実行でつまずいた場合は、気軽に [GitHub Issue を作成](https://github.com/1picassoai/orochi/issues/new) してください。チームがすぐに対応します（通常 24 時間以内に返信します）。

---

## 実測速度ベンチマーク

すべての行は実機ハードウェアで計測し、決定論的デコード（`temp = 0.0`）の品質検証を完了しています：

| モデル | バックエンド＆ハードウェア | メモリ / VRAM | 実測デコード速度 | 品質・補足 |
| :--- | :--- | :---: | :---: | :--- |
| **GLM-4.5-Air (106B)** | Pure CPU（`0 GB VRAM`、48 コア Zen 5 EPYC） | `63.1 GiB` RAM | **25 - 30 tok/s** 単一<br />**22 tok/s x2**（合計 `42.4`） | HumanEval 144/164 (87.8%) · 内蔵 MTP (`1.24x`) · 3 ユーザー各 `14.8 tok/s`（合計 `43.0`） |
| **Qwen3.6-35B-A3B (35B)** | Pure CPU（`0 GB VRAM`、Ryzen 9950X、32 GB） | `~21 GB` RAM | **32 - 36 tok/s** | 10K コンテキストで `32 tok/s` 維持 · ネイティブ MTP + Cruise Control |
| **Qwen3.8-Flash-Next (180B)** | Vulkan 1.2（`16 GB` RTX 5080） | `14.53 GiB` VRAM | **30 - 34 tok/s** | HumanEval 152/164 (92.7%) · 1M コンテキスト `19 tok/s`（`1.1s` SSD `.orokv` 復元） |
| **Muse-Glimmer-1.5 (30B)** | Metal 4（`16 GB` Apple M5） | `11.17 GiB` | **22 - 32 tok/s** | HumanEval 156/164 (95.1%) · バッチ `168.8 tok/s`（`--slots 1..32`） |

Vulkan 1.2 および Pure CPU バックエンドでは DeepSeek-R1/V3 (671B)、DeepSeek-V4.1-Flash (763B)、Kimi-K2 (1T)、Muse-Spark-Open (816B)、GLM-5 (744B)、GLM-5.3-Flash (321B)、Qwen3.5 (397B)、Gemma 4 (26B/E2B/E4B) もサポートしています。詳細は [Models Support Wiki](https://github.com/1picassoai/orochi/wiki/Models-Support) を参照してください。

---

## ドキュメント＆技術解説

- **[Pure CPU アーキテクチャ＆マルチユーザー実測 Wiki](https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM)**（`docs/CPU_WIKI.md`）：単一・2/3/4 ユーザー同時実行、Cruise Control、MTP 一致証明、任意の `--compile` 安全性解説。
- **[コミュニティ実機レポート (Community Field Reports)](https://github.com/1picassoai/orochi/wiki/Community-Field-Reports)**：GitHub Issues からの独立ユーザーによるベンチマーク・不具合報告・修正実績。
- **[Linux / Windows Vulkan 1.2 ガイド](./docs/VULKAN.md)**：16 GB VRAM での 180B 1M コンテキスト `.orokv` および 8 GB VRAM での 30B 密結合モデル。
- **[macOS Apple Silicon ガイド](./docs/APPLE_SILICON.md)**：ネイティブ Metal 4 エンジン＆連続バッチ処理。
- **[エンジンアーキテクチャ規約](./ARCHITECTURE.md)**：33 ノード非巡回依存グラフ、汎用ドラフターインターフェース、`make check-arch` 検証ルール。
- **[OROX Micro-SDK](https://github.com/1picassoai/orox)**：共通 Apache-2.0 Vulkan 1.2 / Metal 4 C++17 マイクロ SDK。

---

## ライセンス

[Apache License 2.0](./LICENSE) の下で公開されています。
