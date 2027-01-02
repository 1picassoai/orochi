[English](CPU_WIKI.md) | [Deutsch](CPU_WIKI_de.md) | **日本語**

# OROCHI-CPU: Pure CPU Sparse-MoE アーキテクチャ（`0 GB VRAM`）

**AI FOR EVERYONE.** GPU ゼロ、Python 依存ゼロの単一 C++17 バイナリで、35B〜106B クラスの Sparse-MoE モデルを CPU RAM 上で直接実行します。

---

## クイックスタート

```bash
# 1. ビルド＆検証（g++/clang++ と make のみ必要）
make orochi-cpu && make check-arch && make test-cpu

# 2. Pure CPU で 106B GLM-4.5-Air を起動（内蔵 MTP を自動検出）
./build/orochi-cpu serve ./GLM-4.5-Air-UD-Q4_K_XL.gguf --auto-tune --cruise --slots 4 --port 8080

# 3. Claude Code を接続
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=orochi
claude --model orochi
```

---

## システムアーキテクチャ

```mermaid
flowchart LR
    A["Claude Code / OpenAI / Web UI"] --> B["連続バッチスケジューラ (--slots 1..16)"]
    B --> C["バッチ化ネイティブ MTP ドラフター (全ユーザーを 1 パスで処理)"]
    C --> D["Sparse-MoE トランク (AVX-512 VNNI / AVX2 / NEON)"]
    D --> E["3 階層 Cruise Control KV キャッシュ (Hot FP16 / Warm Q8 / Cold Q4)"]
    E --> B
```

- **GPU 依存ゼロ：** Pure C++17（`-fno-rtti`, `-Wall -Wextra -Werror`）で実装し、38 ノードの非巡回インクルード DAG（`make check-arch`）でアーキテクチャ境界を強制しています。
- **Hardware-to-Model Bridge Probing（`orochi-cpu probe <model.gguf>`）：** L3 キャッシュをバイパスした実効 DRAM 帯域幅、NUMA トポロジー、SSD 読み込みレイテンシを計測し、`<50 ms` で GGUF のトークンあたりアクティブバイト数を解析します。`>= 20 tok/s` の下限基準に対して `PASS` / `MARGINAL` / `UNDER-SPEC` の判定を事前出力します。
- **モデルファミリー非依存の汎用設計：** `cpu_arch_profile.hpp` を通じて GGUF メタデータとテンソル形状からルーティング、量子化、チャットテンプレート、投機的デコードヘッド（`MTP`、`DFlash2`、`EAGLE-3`、`N-gram`）を駆動します（モデル名によるハードコード分岐ゼロ）。
- **単一バイナリで 3 種類の API を提供：** ネイティブ Anthropic `/v1/messages`（Claude Code ドロップイン対応）、OpenAI `/v1/chat/completions`、Ollama `/api/*` に加え、組み込み Web UI を備えています。

---

## 検証済み Pure CPU 構成（`0 GB VRAM`）

| 構成 | モデル | ハードウェア | 使用 RAM | デコード速度 |
| :--- | :--- | :--- | :---: | :---: |
| **市販 32 GB デスクトップ（`Qwen4`）** | `Qwen4-35B-A3B`（`UD-Q4_K_M`）+ auto `DFlash2`（`0 B RAM` Engram） | 市販 12 コア AMD Ryzen 9 7900X（`63.1 GB/s` DDR5、AVX-512 VNNI） | **`20.8 - 22.1 GiB`**（32 GB PC に収容） | **35.1 - 39.6 tok/s** 単一（`20.5K` ctx まで持続、`192 tok/s` プリフィル） |
| **Qwen4-35B-A3B（`UD-Q4_K_M`）** | `Qwen4-35B-A3B` + auto `DFlash2`（`0 B RAM` Engram） | EPYC 7763（`91.8 GB/s` RAM、AVX2、`$0.25/hr`） | **`20.84 GiB`** | **30.8 - 37.8 tok/s** 単一<br />**39.6 tok/s** 4 ユーザー合計 |
| **Qwen4-35B-A3B（`Q8_0`）** | `Qwen4-35B-A3B` FULL `Q8_0` + auto `DFlash2` | EPYC 7763（`91.8 GB/s` RAM、`0 B RAM` Engram） | **`33.35 GiB`**（ディスク上は `56.3 GiB`） | **29.1 tok/s** 単一（2.7K コーディングプロンプト含む）<br />**28.2 tok/s** 4 ユーザー合計 |
| **106B Pure CPU** | `GLM-4.5-Air`（`UD-Q4_K_XL` + 内蔵 MTP） | 48 コア Zen 5 EPYC（`$0.67/hr` スライス） | `63.1 GiB` | **25 - 30 tok/s** 単一<br />**22 tok/s x2**（合計 `42.4`） |
| **32 GB デスクトップ（`Qwen3.6`）** | `Qwen3.6-35B-A3B`（+ 1-tap MTP） | 市販 Ryzen 9 9950X（12 コア、デュアルチャネル DDR5） | `~21 GB` | **32 - 36 tok/s**<br />（10K ctx で `32 tok/s`） |

---

## Pure CPU を高速化する技術要素

- **4-row ＆ Zero-HSum AVX-512 VNNI + 3-ISA `IQ4_XS` / `IQ4_NL` SIMD カーネル：** 量子化済み重みブロックを RAM から 1 回だけ読み込み、ベクタレジスタ内で複数のアクティブトークンを同時に乗算します（0-ULP ビット完全一致、Unsloth `IQ4_XS` Dynamic Quants でシングルコア `37.5x` 高速化）。
- **Zero-RAM `blk.1` Engram（`pread_exact`）＆ 4-Stream Hyper-Connections：** 数十 GB に及ぶ Shard 2 の Engram テーブル（`10.7 - 20.3 GiB`）をメモリマップせずディスク上に残し、トークンごとに必要な 2/3-gram 行だけを読み込みます。これにより `Qwen4-35B-A3B` を 32 GB の市販 PC RAM 内に収めています（ピーク RSS：`UD-Q4_K_M` で `20.84 GiB`、フル `Q8_0` で `33.35 GiB`）。
- **自動接続 `CpuDFlashDrafter` + `ThroughputGovernor`：** 同一ディレクトリの `*dflash*.gguf` ブロック拡散ドラフター（`K=7`、受理率 `73 - 80%`）を自動検出し、Sparse-MoE モデル上でステップごとに最適な `K` を動的選択します。コールドエキスパートによる DDR ミスを回避し、固定 `K=7` と比べて `+25%`〜`+43%` 高速化しています。
- **1 トークンあたりのマルチコアバリアを 139 回削減：** L1 常駐の Stage-1 量子化融合、シングルソケット連続エキスパートストリーム化、極小ベクタに対する不要なスレッド起床の排除を実施しました。
- **バッチ化マルチユーザー投機デコード（`MTP` ＆ `DFlash2`）：** 2 人目のユーザーが接続しても投機デコードを無効化せず、全アクティブユーザーをまとめて予測ヘッドと MoE トランクの共有メモリパスに通します。
- **Cruise Control O(1) KV アテンション（`--cruise`、8K 超でデフォルト ON）：** Attention Sink と直近 4,096 トークンを厳密保持し、それ以前の 4-bit コールドページは次元ごとの `[min, max]` キー境界でスコアリングして上位 24 ページのみを参照することで、長文コンテキストでも速度をフラットに維持します。
- **起動時オートチューナー（`--auto-tune`）：** コンテナの CPU クォータを検出し、起動時に実効 RAM 帯域幅を実測して最適なワーカースレッド数を自動決定します。

---

## マルチユーザー＆マルチエージェントスループット（`GLM-4.5-Air 106B`、`0 GB VRAM`）

48 コア Zen 5 EPYC スライス上で実測（`256` トークン/ユーザー、`temp = 0.0`、デフォルトフラグ、`62.8 GB` RAM）：

| 同時負荷 | チューニング前 | 現在（デフォルトフラグ） | 合計スループット | 補足 |
| :--- | :---: | :---: | :---: | :--- |
| **1 ユーザー（短文）** | 25.8 tok/s（MTP OFF） | **32.05 tok/s**（MTP ON） | **32.05 tok/s** | MTP 正味 `1.24x` 高速化、バイト完全一致 |
| **2 ユーザー（コールド）** | 平均 14.9 tok/s | **平均 20.6 tok/s**（`18.3` / `22.9`） | **32.5 tok/s** 実時間 | 実時間 `15.7s` vs `22.8s`（+45%） |
| **2 ユーザー（デコード）** | 平均 ~15.8 tok/s | **平均 22.2 tok/s**（`21.3` / `23.1`） | **42.4 tok/s** | `512` tok を `12.1s`、`~2.8` tok/pass |
| **3 ユーザー（デコード）** | 平均 ~11.5 tok/s | **平均 14.8 tok/s**（`14.4` / `15.4` / `14.6`） | **43.0 tok/s** | `768` tok を `17.9s`、`2.5` tok/pass |
| **4 ユーザー（短文）** | 10.6 - 11.2 tok/s | **10.6 - 11.2 tok/s** | **41.4 tok/s** | `1,024` tok を `24.8s`、`63.0 GB` RAM |

- **実運用向け高負荷：** Cruise Control 有効下で `14K` コンテキストまで積み上がる長文プロンプト 2 本を同時実行した場合、それぞれ **16 tok/s** で安定してバランスします。
- **ハードウェアスケーリング：** 2・3・4 ユーザー同時実行がいずれも **合計 ~42 - 43 tok/s** で頭打ちになるのは、このハーフソケットスライスの DDR5 帯域上限が `235 - 260 GB/s` であるためです。より大規模なエージェントプールでエージェントあたりの速度を引き上げるには、メモリチャネル数を増やす構成（フル 12 チャネルソケットまたはデュアルソケット）へスケールしてください。

---

## 公開リファレンス計測値（出典明記）

以下は異なるホスト CPU・RAM・GPU オフロード環境における公開リファレンスベンチマークです（同一マシンでの直接比較ではありません）。読者が直接参照・比較できるよう出典リンクを記載しています。

| 構成（`GLM-4.5-Air 106B`） | ハードウェア＆モード | 実測デコード速度 | 出典・補足 |
| :--- | :--- | :---: | :--- |
| **`llm-benchmark.de`** | CPU のみ（`0 GB VRAM`） | **2.1 tok/s** | [llm-benchmark.de 比較ページ](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware) |
| **`llm-benchmark.de`** | RTX 5070 Ti (16 GB) + CPU オフロード | **9.9 tok/s** | TTFT `19.0s`（[llm-benchmark.de](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware)） |
| **`llm-benchmark.de`** | RX 7900 XTX (24 GB) + CPU オフロード | **9.1 tok/s** | [llm-benchmark.de 比較ページ](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware) |
| **`llm-benchmark.de`** | RTX 3090 Ti (24 GB) + CPU オフロード | **20.8 tok/s** | [llm-benchmark.de 比較ページ](https://llm-benchmark.de/benchmark/run-20260727-125308-0c484e?lang=en&field=gpu#glm-4-5-air-on-various-hardware) |
| **`ik_llama.cpp` Issue `#898`** | CPU のみ（`0 GB VRAM`） | **~4 tok/s** | [ik_llama.cpp Issue #898](https://github.com/ikawrakow/ik_llama.cpp/issues/898) |
| **OROCHI-CPU `v0.4.2`** | 48 コア Zen 5 EPYC、Pure CPU（`0 GB VRAM`） | **25 - 30 tok/s** 単一 | 同時実行 `22 tok/s x2` · HumanEval `144/164` |

---

## 検証済み品質と制約事項

- **HumanEval（164/164、pass@1、greedy）：** 単一 / 4 スロット構成で **144 / 164 (87.80%)**（[JSON](./benchmarks/glm45_air_epyc9655_cpu_humaneval_164.json)）。2 ユーザー同時フル HumanEval（計 `328` 回実行）では **141/164** および **140/164**、RAM 使用量は `66.84 GB` でフラット、クラッシュゼロ（[JSON](./benchmarks/glm45_air_2user_concurrent_humaneval_164x2.json)）。
- **MTP バイト完全一致の証明：** 同一の 320 トークン greedy 出力において、MTP ON（`32.05 tok/s`、`2.48` tok/pass）と MTP OFF（`25.84 tok/s`、`1.00` tok/pass）で完全に同一の `1,233` バイト SHA-256（`93b8dab2cc8beb68...151cc59b`）を確認しています。正味高速化は **1.24x** です。
- **長文コンテキスト時の RAM と近似アテンションの注意点：** `61K` コンテキスト時、総 RAM は `67.57 GB`（KV キャッシュ `5.1 GB`、速度 `22.6 tok/s`）に収まります。Cruise Control ON の `35K` Needle テストでは 4 項目中 3 項目が完全一致、チェックサムは **8 文字中 6 文字** が一致しました。Cruise Control は **近似** 長文アテンションであるため、過去の全トークンに対する厳密なアテンションが必要な場合は `--no-cruise` を指定してください。
- **ネイティブコンテキスト長：** エンジンの KV デフォルト上限は `262K`（最大 `1M`）ですが、各モデルの学習済みコンテキスト長（`GLM-4.5-Air` では `131K`）を超える領域での品質は保証されません。

---

## オプションのコード検証機能（`--compile`、デフォルト OFF）

- **デフォルト設定：** Web UI・CLI ともに `Compile: Off` です（`--compile true|false` または `--verify true|false` で切り替え可能）。
- **利点：** 単一ユーザーチャットで生成された独立コードスニペットの基本的な構文エラー・コンパイルエラーを自動検出できます（`--verify-max-patches N` で上限回数付きの自動修正に対応）。
- **注意点・安全性：** 一時ディレクトリ上でタイムアウト付きの子コンパイラプロセスを実行しますが、OS コンテナや seccomp サンドボックスでは **ありません**。信頼できないプロンプトを扱う環境、共有サーバー、あるいはリポジトリ内で既にビルドを行う Claude Code / Cline との併用時は **OFF** のままにしてください。
