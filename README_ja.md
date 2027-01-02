<div align="center">

[English](README.md) | [Deutsch](README_de.md) | **日本語** | [中文](README_zh.md)

  <h1>OROCHI 大蛇</h1>

  <h2><strong>AI FOR EVERYONE.</strong></h2>

  <p>
    <strong>Pure CPU（0 GB VRAM）対応：市販 12 コアデスクトップ CPU（22 GiB RAM）で Qwen4-35B-A3B を 35-40 tok/s、106B GLM-4.5-Air を 25-30 tok/s で動作。GPU 不要。</strong><br />
    Pure C++17 単一バイナリ &middot; Pure CPU (AVX-512 / AVX2 / NEON) &middot; Vulkan 1.2 (Linux / Windows) &middot; Metal 4 (Apple Silicon)
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="License" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.4.3"><img src="https://img.shields.io/badge/Release-v0.4.3-FF6B00.svg" alt="Release v0.4.3" /></a>
    <a href="./docs/CPU_WIKI_ja.md"><img src="https://img.shields.io/badge/Wiki-CPU%20Architecture-1B1916.svg" alt="CPU Wiki" /></a>
  </p>
</div>

---

OROCHI は Python ランタイム依存ゼロで動作する独立型 Pure C++17 推論エンジン＆サーバーです。単一バイナリに OpenAI（`/v1/chat/completions`）、Anthropic（`/v1/messages`、Claude Code ドロップイン対応）、Ollama（`/api/*`）の各 API と組み込み Web UI を同梱しています。

**アーキテクチャ解説動画（78 秒）：** [Pure CPU（0 GB VRAM）で 106B GLM-4.5-Air を動かす仕組み](https://youtu.be/BZdxq26chaM)

## クイックスタート

### 1. Pure CPU（`orochi-cpu`、0 GB VRAM）

**ビルド済み `v0.4.3` バイナリ（コンパイル不要 · [Release v0.4.3](https://github.com/1picassoai/orochi/releases/tag/v0.4.3)）：**
- **Linux（`x86_64`、AVX2 + 実行時 AVX-512 VNNI · `3.8 MB`）：** [`orochi-cpu-linux-x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.4.3/orochi-cpu-linux-x86_64)
- **macOS（`arm64` Apple Silicon NEON+SDOT）：** [`orochi-cpu-macos-arm64`](https://github.com/1picassoai/orochi/releases/download/v0.4.3/orochi-cpu-macos-arm64)

またはソースからビルド（必要なのは C++17 コンパイラ `g++` または `clang++` と `make` のみ）：

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make orochi-cpu && make test-cpu

# 任意の GGUF に対して使用ハードウェアが 20 tok/s 以上の基準を満たすか事前判定（1 秒未満、重みロード不要）
./build/orochi-cpu probe ./Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Pure CPU で Qwen4-35B-A3B を起動（0 GB VRAM、同一ディレクトリの dflash*.gguf を自動接続、Engram は 0 B RAM）
./build/orochi-cpu serve ./Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --auto-tune --slots 4 --port 8080

# 106B GLM-4.5-Air（内蔵 MTP ヘッドを自動使用）
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080

# 汎用 GGUF ドロップイン対応（Qwen2/3/3.5/3.6/4、GLM-4/4.5、Gemma 2/3/4、Llama、Mistral/Mixtral、Phi）
./build/orochi-cpu serve ./any-model.gguf --auto-tune --slots 4 --port 8080
```

### 2. GPU バックエンド（Vulkan 1.2 / Metal 4）

```bash
make -j$(nproc)
./build/orochi serve ./model.gguf --port 8080
```

### 3. Claude Code（または任意の OpenAI 互換クライアント）を接続

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=orochi
claude --model orochi
```

### 4. インストールでお困りの場合

ビルドやハードウェア設定、モデルの起動で行き詰まった場合は、[GitHub Issue を作成](https://github.com/1picassoai/orochi/issues/new) してください。チームが速やかに対応します（通常 24 時間以内に返信）。

---

## 実測速度ベンチマーク

以下の数値はすべて実機ハードウェアでエンドツーエンド計測し、決定論的デコード（`temp = 0.0`）による品質検証を完了しています。

| モデル | バックエンド＆ハードウェア | メモリ | 実測デコード速度 | 品質・補足 |
| :--- | :--- | :---: | :---: | :--- |
| **Qwen4-35B-A3B (35B)** | Pure CPU（`0 GB VRAM`、市販 12 コア Ryzen 9 7900X、DDR5、AVX-512 VNNI） | `20.8 - 22.1 GiB`（`UD-Q4_K_M`）<br />`1M` ctx ピーク `27.5 GiB`（スワップ `0 B`） | **45.5 tok/s**（`Fable-5` Bank-CSV `8/8` Pass-1）<br />**35.1 - 39.6 tok/s**（`UD-Q4_K_M`）<br />**28.3 -> 9.6 tok/s**（`256K -> 1,000,049` ctx） | Auto DFlash2（`3.2 - 5.4` tok/pass） · コールドプリフィル `246 - 260 tok/s` · デルタキャッシュ Turn-2 `288 ms` · 全 5 ステージ `10/10` ニードル一致（`1M` で `2/2`） · `1M` 時は 32 GB デスクトップでタイト |
| **GLM-4.5-Air (106B)** | Pure CPU（`0 GB VRAM`、48 コア Zen 5 EPYC） | `63.1 GiB` RAM | **25 - 30 tok/s** 単一<br />**22 tok/s x2**（合計 `42.4`） | HumanEval 144/164 (87.8%) · 内蔵 MTP（`1.24x`） · 3 ユーザー各 `14.8 tok/s`（合計 `43.0`） |
| **Qwen3.6-35B-A3B (35B)** | Pure CPU（`0 GB VRAM`、Ryzen 9950X、32 GB） | `~21 GB` RAM | **32 - 36 tok/s** | 10K ctx で `32 tok/s` を維持 · ネイティブ MTP + Cruise Control |
| **Qwen3.8-Flash-Next (180B)** | Vulkan 1.2（`16 GB` RTX 5080） | `14.53 GiB` VRAM | **30 - 34 tok/s** | HumanEval 152/164 (92.7%) · 1M ctx で `19 tok/s`（SSD `.orokv` 復元 `1.1s`） |
| **Muse-Glimmer-1.5 (30B)** | Metal 4（`16 GB` Apple M5） | `11.17 GiB` | **22 - 32 tok/s** | HumanEval 156/164 (95.1%) · バッチ実行 `168.8 tok/s`（`--slots 1..32`） |

機能駆動型の GGUF 自動検出により、CPU および Vulkan 1.2 バックエンドで Llama 3/4、Mistral/Mixtral、Phi 3/4、DeepSeek-R1/V3 (671B)、DeepSeek-V4.1-Flash (763B)、Kimi-K2 (1T)、Muse-Spark-Open (816B)、GLM-5 (744B)、GLM-5.3-Flash (321B)、Qwen3.5 (397B)、Gemma 4 (26B/E2B/E4B) もサポートしています。対応一覧の詳細は [Models Support Wiki](https://github.com/1picassoai/orochi/wiki/Models-Support) を参照してください。

---

## 詳細ドキュメント＆技術解説

- **[すべての人に実用的な AI を：Pure CPU で 45.5 tok/s の Bank-CSV 初回 8/8 合格＆1,000,049 トークン実証](./docs/USABLE_AI_1M_PURE_CPU_ja.md)**（[English](./docs/USABLE_AI_1M_PURE_CPU.md) · [Deutsch](./docs/USABLE_AI_1M_PURE_CPU_de.md)）：全実測レシート、コールド 1M TTFT および RAM トレードオフの率直な解説、`v0.4.3` カーネル詳細。
- **[Pure CPU アーキテクチャ＆マルチユーザーベンチマーク](./docs/CPU_WIKI_ja.md)**（[GitHub Wiki](https://github.com/1picassoai/orochi/wiki/Run-GLM-4.5-on-Pure-CPU-with-0-GB-VRAM)）：単一・2/3/4 ユーザー同時実行、Cruise Control、MTP ビット一致証明、オプトイン `--compile` の安全性ノート。
- **[Community Field Reports](https://github.com/1picassoai/orochi/wiki/Community-Field-Reports)**：市販 8 GB ノート PC およびデスクトップ環境における独立ユーザーのベンチマーク、不具合報告、修正実績。
- **[Linux / Windows Vulkan 1.2 ガイド](./docs/VULKAN_ja.md)**：180B 1M コンテキスト `.orokv` ボルト、8 GB VRAM での 30B Dense 実行、ビルド済みバイナリ。
- **[macOS Apple Silicon ガイド](./docs/APPLE_SILICON_ja.md)**：ネイティブ Metal 4 エンジンと連続バッチ処理。
- **[エンジンアーキテクチャ規約](./ARCHITECTURE.md)**：38 ノード非巡回 DAG、Hardware-Model Bridge Probe、汎用ドラフターインターフェース（`ISpecDrafter`）、`make check-arch` 検証ルール。

---

## ハードウェアと検証環境への支援

OROCHI は無償かつ Apache-2.0 ライセンスで公開されています。GPU やクラウド費用の削減に役立ち、新しいオープンウェイトモデルを検証するための CPU / GPU テストサーバー資金を支援いただける場合は、[Ko-fi で支援する](https://ko-fi.com/picassoai) からご支援いただけます。

## ライセンス

Apache License 2.0. 詳細は [LICENSE](./LICENSE) を参照してください。
