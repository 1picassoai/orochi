[English](APPLE_SILICON.md) | [Deutsch](APPLE_SILICON_de.md) | **日本語**

# OROCHI for Apple Silicon（macOS · Metal 4.0）

Apple Silicon Mac（M1-M5、Metal 3 自動フォールバック対応）向けのネイティブ **Pure C++17 + Metal 4.0** 推論エンジンです。`1.0 MB` の単一バイナリに加え、ネイティブ `.dmg` / `.pkg` インストーラを提供しています。

ベース構成の 16 GB Apple M5 で検証済みです。M1-M4 Mac での実機レポートは [GitHub Issues](https://github.com/1picassoai/orochi/issues) までお寄せください。Linux / Windows GPU 向けについては [Vulkan 1.2 ガイド](./VULKAN_ja.md) を参照してください。

---

## ダウンロード（`v0.3.6`）

- **macOS インストーラ（`.dmg`、推奨 · `~420 KB`）：** [`OROCHI-v0.3.6-macos-arm64.dmg`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/OROCHI-v0.3.6-macos-arm64.dmg)
- **直接パッケージインストーラ（`.pkg` · `~400 KB`）：** [`OROCHI-v0.3.6-macos-arm64.pkg`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/OROCHI-v0.3.6-macos-arm64.pkg)
- **単体バイナリ（`1.0 MB`）：** [`orochi-v0.3.6-macos-arm64`](https://github.com/1picassoai/orochi/releases/download/v0.3.6/orochi-v0.3.6-macos-arm64)

標準の macOS Command Line Tools を使えば、ソースからも約 3 秒でビルドできます。
```bash
git clone https://github.com/1picassoai/orochi.git && cd orochi
make -j4
./build/orochi probe
```

---

## 実測パフォーマンス（ベース 16 GB Apple M5）

`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（厳格 Q3+/Q4 ターゲット重み + `DFlash-2` ドラフトモデル、GPU メモリ合計 **11.17 GiB**、フル Dense 出力とビット完全一致）での計測結果です。

| コンテキスト長 | 実測デコード速度 | 補足 |
| :--- | :---: | :--- |
| **1K - 3K トークン**（初回） | **22 - 32 tok/s** | 単一ファイルのコーディング、編集、レビュー |
| **1K - 3K トークン**（マルチターン） | **44 - 61 tok/s** | キャッシュ済み KV プレフィックス（後続ターン TTFT `< 1s`） |
| **7K - 10K トークン** | **15 - 22 tok/s** | 詳細仕様書＆エージェントコーディング（プリフィル `83-89 tok/s`） |
| **18K - 31K トークン** | **12 - 15 tok/s** | 深いマルチターン開発（`23.6K` ctx まで `14.87 tok/s` 持続、`31K` まで検証済み） |
| **自由記述 / 推論タスク** | **9 - 14 tok/s** | ユニファイドメモリ実効帯域の上限付近 |
| **OpenAI HumanEval（164/164、pass@1）** | **156/164 (95.12%)** | Zero-shot、`temp=0`、Think OFF、Compiler OFF（[JSON](./benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.json) · [CSV](./benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.csv)） |

- **コンテキストウィンドウ：** 最大 **262K** の動的拡張 INT8 KV キャッシュ（16 GB Mac では軽量な `16K` = `146 MiB` から開始し、必要に応じて `16K -> 32K -> 64K -> 128K -> 262K` と自動拡張）。
- **組み込みコーディングツール：** **3-Guard Compiler Patch Loop**（`@dataclass` / `pytest` テスト収集に完全対応）およびオプトインの **`Chunk 5K`**（5K 超プロンプトを `< 2 ms` で 20/80 CPU 圧縮）を内蔵しています。

---

## クイックスタート

```bash
# 1. Apple Silicon Metal パイプラインを検証
orochi probe

# 2. 30B Dense + DFlash-2 を起動（Web Chat UI + OpenAI + Anthropic API）
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft ./Muse-Glimmer-1.5-30B-assistant \
  --hot 0 --warm 3 --cascade 100 --port 8085

# 3. ドラフトモデルなしで単体起動（内蔵 SAM 投機デコーダを使用）
orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --hot 0 --warm 3 --cascade 100 --port 8085
```

ブラウザで `http://127.0.0.1:8085` を開くと組み込み Web Chat UI が利用できます（ライブ `TTFT`、`Think`、5K 超プロンプト向けオプトイン **`Chunk 5K`** 即時 20/80 CPU 圧縮、ローカルの Rust / Python / C++ / Swift / TypeScript / Go コンパイラを使った **3-Guard Compiler Patch Loop** を搭載）。

**Claude Code** をローカルの OROCHI へ直接接続するには以下を実行します。
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=orochi claude
```

---

## 16 GB Mac 向けメモリ運用ガイド

- **16 GB Mac（30B Dense）：** `--hot 0 --warm 3 --cascade 100` はユニファイドメモリを **11.17 GiB** 使用し、macOS 用に約 4.8 GB を残します。長時間の 30B セッション中に macOS のメモリ圧縮が走らないよう、負荷の大きいバックグラウンドアプリ（VM、Docker / OrbStack、大規模 IDE、大量のブラウザタブ）は閉じておくことを推奨します。
- **24 GB 以上の Mac：** `--hot 512` とフル 262K コンテキストの余裕を確保したまま、Chrome・IDE・Docker との並行マルチタスクが可能です。

[<- メイン README に戻る](../README_ja.md)
