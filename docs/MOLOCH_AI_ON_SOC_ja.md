[English](MOLOCH_AI_ON_SOC.md) | [Deutsch](MOLOCH_AI_ON_SOC_de.md) | **日本語**

# MOLOCH v0.1: AI-on-SoC アーキテクチャプレビュー

> **Powered by OROCHI Pure Vulkan 1.2** · 単一 `<= 3.0 MB` stripped C++17 バイナリ · `0% CUDA` · `0% Python` · 市販 `16 GB VRAM` + `<= 52 GiB RAM`

---

## 1. 基本思想：なぜモノリシックな LLM ラッパーは開発現場で破綻するのか

従来のローカルコーディング環境は、フロンティアモデルを「数 GB の Python グルーコードで包んだステートレスなテキスト出力器」として扱っています。

1. **未検証のコードダンプ：** モデルが複数ファイルの C++ や Python コードを 7,000 トークン一気に生成しても、途中で識別子を 1 つ落としたりヘッダを書き忘れたりしたまま開発者に投げ渡されます。ランタイム側にコンパイラもテストハーネスもクローズドなフィードバックループも存在しないため、構文ミスのたびに手動のコピペ＆デバッグ作業が発生します。
2. **ランタイムと依存関係の肥大化：** 一般的なローカルスタックは、1 トークンも生成する前に `15-20+ GB` の CUDA ツールキット、cuBLAS / cuDNN 共有ライブラリ、PyTorch wheel、Python 仮想環境を引き込みます。
3. **市販ハードウェアでの破綻：** 単純な重みロード設計は GPU VRAM を「全部載るか、全滅か」の単一バケットとして扱います。フロンティア級の Mixture-of-Experts（MoE）モデルや 256K コンテキストウィンドウを市販の 16 GB GPU 1 基に載せようとすると、即座に OOM で落ちるか、OS のページスラッシングで極端に失速します。

**MOLOCH は、ローカル AI を「単一のテキスト生成器」から「AI-on-SoC（System-on-Chip）」へと再定義します。**

外部スクリプト層の上に未分化の推論ループを載せるのではなく、MOLOCH は単一の `<= 3.0 MB` stripped C++17 + Pure Vulkan 1.2 バイナリ内部で **Virtual Actor Fabric** を直接駆動します。推論・投機デコード・コンパイル検証・メモリ配置の各責務は、独立したステートフルな **Actor Cell** として分離され、**4 階層ヘテロジニアスメモリファブリック**上で決定論的かつトレース可能なターン通信を行います。

- **`TinyBrainActor`（高速 Student コーダー）：** 同居常駐する高精度 `Qwen3-4B-Instruct-2507`（`2.58 GiB` VRAM、36/36 GPU レイヤー、Pure Vulkan 1.2 DP4A、`ctx=16384`）。**最初にコード生成を担当**し、`115-130+ tok/s` の高速出力と、1-bit 量子化由来の崩れがないクリーンな修正（Rectify）を実行します。
- **`CompilerActor`（グラウンドトゥルース検証器）：** 静的ファイル拡張子ホワイトリストを持たない一時 RAII サンドボックス内で、実際の帯域外ビルド・実行・診断分離（`g++`、`python3`、`gcc`、`rustc`、`go`、`node`）を行います。
- **`BigBrainActor`（763B フロンティア Teacher）：** 同居常駐する `DeepSeek-V4.1-Flash-1214`（`763B IQ1_S`）+ `196B Engram` + ロスレス `DSpark` + `256K KV Vault`（`12.34 GiB` VRAM）。Student のコードと `CompilerActor` の出力をレビューし、何が正しく、何が誤りで、どこを直すべきかを的確に指摘します。
- **`MemoryFabricActor`：** 決定論的な同居メモリ配置、VRAM 自動ヘッドルーム予算管理、および 4 階層エヴィクション（Student + Teacher 合計 `<= 15.6 GiB` の `VRAM`、`Zero-Copy HostGPU`、`<= 52 GiB VmRSS` の `DDR5 AVX-512`、`8-Thread O_DIRECT NVMe`）を統制します。

CUDA ランタイム不要。Python デーモン不要。外部オーケストレーションコンテナ不要。厳格な市販ハードウェア枠の中で、生成・コンパイル・実行・修復・証明までを完結させるシリコン指向のネイティブファブリックです。

---

## 2. AI-on-SoC トポロジー（`4-Actor Virtual Fabric` + `4-Tier Memory`）

`orochi::moloch::ActorFabric` 内の各 **Actor Cell** は、独立した単一ライター用ターンロック（`std::mutex turn_mu`）、遅延アクティベーション / デアクティベーションのライフサイクル、および構造化されたレイテンシ・結果テレメトリ（`ActorTrace`）を保持します。アクター同士が内部状態で競合したり、メモリファブリックのハードウェア上限を逸脱したりすることはありません。

```mermaid
flowchart TD
    Client["開発者 / IDE / Web UI / OpenAI API"] --> Gateway["OROCHI ネイティブ HTTP & SSE ゲートウェイ"]
    Gateway --> Fabric["MOLOCH Virtual Actor Fabric (orochi::moloch::ActorFabric)"]

    subgraph SoC["AI-on-SoC Virtual Actor Cells (単一 <= 3.0 MiB Pure Vulkan 1.2 バイナリ)"]
        TinyBrain["TinyBrainActor (Student: Qwen3-4B-Instruct-2507 · 2.58 GiB VRAM · 117+ t/s で先行コーディング)"]
        Compiler["CompilerActor (g++ / python3 / gcc / rustc / go / node RAII サンドボックス)"]
        BigBrain["BigBrainActor (Teacher: DeepSeek-V4.1 763B + 196B Engram + 256K KV · 12.34 GiB VRAM)"]
        MemActor["MemoryFabricActor (同居 VRAM 自動予算管理 & 4 階層常駐エンフォーサー)"]

        TinyBrain -->|"1. 高速マルチファイルコード生成"| Compiler
        Compiler -->|"2. コンパイル/実行判定 & 診断ログ"| BigBrain
        BigBrain -->|"3. Teacher による的確な指摘 (Right / Wrong / Fix)"| TinyBrain
        BigBrain <-->|"エキスパート取得・KV Vault・Engram I/O"| MemActor
        TinyBrain <-->|"2.58 GiB 常駐 GPU 重み + S4 KV"| MemActor
    end

    Fabric --> BigBrain
    Fabric --> TinyBrain
    Fabric --> Compiler
    Fabric --> MemActor

    subgraph Memory["4 階層ヘテロジニアスメモリファブリック"]
        T0["Tier 0: Device-Local VRAM (16 GB RTX 5060 Ti): Dense パス + Hot エキスパート + 136 MiB 256K KV"]
        T1A["Tier 1A: Zero-Copy Pinned HostGPU (HOST_CACHED): PCIe GPU + CPU AVX-512 共有プール"]
        T1B["Tier 1B: 市販 DDR5 RAM (<= 52 GiB VmRSS 上限): Warm エキスパート + 256K INT8 CPU KV Vault"]
        T2["Tier 2: 8-Thread O_DIRECT NVMe SSD: Cold ルーテッドエキスパート + 110.6 GB 196B Engram テーブル"]
    end

    MemActor --> T0
    MemActor --> T1A
    MemActor --> T1B
    MemActor --> T2

    T0 <-->|"Zero-Copy PCIe アクセス"| T1A
    T1A <-->|"高密度 N-Tier 量子化昇格"| T1B
    T1B <-->|"8-Thread O_DIRECT pread (OS ページキャッシュ肥大化ゼロ)"| T2
```

### 市販ハードウェアにおいて Virtual Actor 分離が重要な理由

| アーキテクチャ特性 | モノリシックラッパー | MOLOCH Virtual Actor Fabric |
| :--- | :--- | :--- |
| **状態所有権** | 推論・HTTP・スクリプト間でグローバル状態を共有 | セル単位の単一ライター `ActorCellState`（`turn_mu`）、遅延アクティベーション＆クリーン解放 |
| **ドラフト / ターゲット分離** | ループへのハードコード結合、または投機デコード非対応 | `TinyBrainActor` がタップ層からトークンブロックを起案し、`BigBrainActor` が厳密なターゲット分布で検証 |
| **コード検証** | なし（壊れた出力を開発者が手動コンパイル） | `CompilerActor` がファイルを汎用抽出し、RAII 一時サンドボックスでビルド＆実行、上限付き自動修正を起動 |
| **メモリ規律** | OS スワップ / CUDA UVM ページフォールト任せ | `MemoryFabricActor` が 4 つの明示階層で厳格な VRAM（`<= 16 GB`）および `VmRSS`（`<= 52 GiB`）予算を強制 |
| **可観測性** | 非構造化コンソールログ | ターン単位の JSON `ActorTrace`（`actor`, `action`, `detail`, `ms`, `ok`）を `/api/poll` 経由でライブ配信 |

---

## 3. クローズドループ・メールボックスフロー：`Student 先行コーディング -> Compiler 検証 -> 763B Teacher レビュー -> Student 修正`

検証が有効な場合（`verify: true`、組み込み Web UI の `/api/start` ではデフォルト有効、OpenAI 互換の `/v1/chat/completions` ではオプトイン）、MOLOCH は単一の同居 SoC バイナリ内部で標準の **Student-Teacher-Compiler** ループを実行します。

```mermaid
sequenceDiagram
    autonumber
    participant User as 開発者 / クライアント
    participant Fabric as ActorFabric
    participant Mem as MemoryFabricActor
    participant Tiny as TinyBrainActor (Student)
    participant Comp as CompilerActor
    participant Big as BigBrainActor (Teacher 763B)

    User->>Fabric: POST /api/start (prompt, verify: true)
    Fabric->>Mem: dispatch_turn(MemoryFabric, residency)
    Mem-->>Fabric: 同居 VRAM ロック完了 (TinyBrain 3.67 GiB + BigBrain 11.26 GiB <= 15.6 GiB)

    rect rgb(30, 41, 59)
        Note over Fabric,Tiny: Step 1: 高速 Student が先に実装 (phase = "stream")
        Fabric->>Tiny: dispatch_turn(TinyBrain, code_first)
        Tiny-->>Fabric: マルチファイル実装を高速ストリーミング (RepeatLoopGuard 付き)
    end

    rect rgb(23, 37, 84)
        Note over Fabric,Comp: Step 2: 実サンドボックスで抽出・コンパイル・実行 (phase = "verify")
        Fabric->>Comp: dispatch_turn(Compiler, verify pass 1)
        Comp->>Comp: 汎用パス抽出 + 重複除去 + RAII /tmp サンドボックス + g++/python3 実行
        Comp-->>Fabric: CompileReport (has_code, verified, compile_exit, run_exit, diagnostics)
    end

    rect rgb(49, 27, 78)
        Note over Fabric,Big: Step 3: 763B Teacher が正誤をレビュー (phase = "review")
        Fabric->>Big: dispatch_turn(BigBrain, teacher_review)
        Big-->>Fabric: 簡潔な講評 (RIGHT / WRONG / FIX / VERDICT: PASS または FIX)
    end

    alt verified == true && VERDICT == PASS
        Fabric-->>User: MOLOCH VERIFIED (compile_exit=0, run_exit=0) + Teacher Review + ActorTrace
    else !verified || VERDICT == FIX (高速 Student 修正、最大 2 パス)
        rect rgb(69, 26, 3)
            Note over Fabric,Comp: Step 4: 高速 Student が修正し Compiler が再検証 (phase = "repair")
            Fabric->>Tiny: dispatch_turn(TinyBrain, Compiler + Teacher 指摘に基づく修正)
            Tiny-->>Fabric: 修正済みクリーンファイル
            Fabric->>Comp: dispatch_turn(Compiler, post-rectify verify)
            Comp-->>Fabric: 更新された CompileReport (終了コード 0 なら verified=true, repaired=true)
        end
        Fabric-->>User: REPAIRED & VERIFIED (または正直な COMPILE FAILED + 診断ログ) + Teacher Review + ActorTrace
    end
```

### `CompilerActor` の設計特性（`src/moloch/compiler_actor.hpp`）

- **静的ファイル名ホワイトリストゼロ：** Markdown 見出し、太字 / バッククォートラベル、先頭パスコメントから任意の `path/to/filename.<ext>` ヘッダを汎用パースします。パストラバーサル（`..`）や絶対パス接頭辞は自動で除去します。
- **重複ファイルのデデュプリケーション：** モデルが生成途中で同一ファイルを書き直した場合、`CompilerActor` は各相対パスについて最後の非空バージョンを採用するため、古い不完全な定義でビルドが汚染されません。
- **一時 RAII サンドボックス：** すべての検証は `/tmp/moloch_verify_<pid>_<counter>` 内でハード実行タイムアウト（デフォルト `6s`）付きで実行され、スコープ終了時に一時ディレクトリツリーを無条件に削除します。
- **正直な成否レポート：** 実行可能プログラムが `verified: true` を得るには、`compile_exit == 0` と `run_exit == 0` の両方が必須です。修正パス後も失敗する場合は、エラーを隠さず正確なコンパイラ診断メッセージとともに `COMPILE FAILED` を返します。

---

## 4. 4 階層ヘテロジニアスメモリファブリック（`MemoryFabricActor`）

`763B` MoE モデル（`DeepSeek-V4.1-Flash-1214 IQ1_S`）、`196B` Engram メモリテーブル、および `256K` コンテキストウィンドウを市販 16 GB ワークステーション 1 台で動かすには、メモリをフラットな配列ではなく決定論的なキャッシュ階層として扱う必要があります。

| 階層 | 物理媒体 | ハードウェア上限 | 配置データ | アクセス機構 |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | **Device-Local VRAM** | `RTX 5060 Ti 16 GB`（アクティブ `<= 15.6 GiB`） | 100% Dense パス（`~6.2 GB`）、`DSpark` ドラフター（`~0.66 GiB`）、**256K KV Vault GPU ワーキングセット（`136.0 MiB`）**、Two-Zone 保護 Hot ルーテッドエキスパート（コア固定 ~65% + アクティブプロンプト適応 ~35%） | Pure Vulkan 1.2 コンピュートシェーダ（高密度 5 階層量子化スロット形状：`5.53-10.51 MB`/スロット） |
| **Tier 1A** | **Zero-Copy Pinned HostGPU** | 市販 DDR5 の一部領域（`HOST_CACHED`） | Tier 0 の高密度スロット形状に一致する高頻度オーバーフロー・ルーテッドエキスパート | ステージングコピーなしの Vulkan コンピュート **および** CPU AVX-512 からの直接 PCIe リード |
| **Tier 1B** | **市販 DDR5 RAM** | 厳格な `<= 52 GiB` `VmRSS` 上限（`OROCHI_RAM_CAP_MB=53248`） | Warm ルーテッドエキスパートキャッシュ + **256K CPU KV Vault**（32 要素グループ対称 INT8 + FP16 スケール、`544 B/row` -> 256K で `~340 MiB` + FP16 Lightning Indexer キー） | AVX-512 SIMD カーネル + `mallopt` / `madvise` 常駐制御 |
| **Tier 2** | **NVMe SSD** | ローカル NVMe ストレージ | Cold ルーテッド MoE エキスパート + **`110.6 GB` 196B Engram テーブル** | **8-Thread `O_DIRECT` `pread`**（OS ページキャッシュをバイパスし、RAM の無自覚な肥大化を防止） |

### 256K コンテキストが VRAM `136.0 MiB` だけで収まる理由

従来のランタイムはコンテキスト長に比例して VRAM 使用量が増大し、やがて KV キャッシュがモデルの重みを追い出してしまいます。OROCHI の **KV Vault** は、`--max-ctx 262144` でも GPU 側の割り当てを **`136.0 MiB` 固定** に維持します。

- `40x` Sliding-Window Attention（SWA）リングバッファを GPU に常駐させます。
- 圧縮潜在 KV 行（`CSA2`、FP16）のホット領域を VRAM に保持し、高速なローカル参照を実現します。
- 長距離トークン（最大 `256K`）は `544 B/row` の INT8+FP16 CPU KV Vault（256K 時点で合計 RAM `~340 MiB`）にエンコードし、必要時のみ `16.0 MiB` の FP16 VRAM Sparse Gather Slab へ選択的にギャザーします。

---

## 5. ランタイム API とライブテレメトリ

MOLOCH v0.1 は OROCHI のネイティブ HTTP / SSE サーバー（`src/server/tiered_http.cpp`）および組み込み Web UI（`src/chat_ui.hpp`）にクリーンに統合されています。

- **`POST /api/start`：** `"verify": true`（Web UI ではデフォルト `true`）で非同期生成ジョブを開始します。フェーズは `prefill` -> `decode` -> `verify` ->（必要時 `repair`）-> `done` と遷移します。
- **`GET /api/poll`：** ライブ生成テキストに加えて構造化された `"moloch"` 検証ペイロードを返します（スキーマ例）：
  ```json
  {
    "verified": true,
    "repaired": false,
    "compiler": "g++ -std=c++17",
    "compile_exit": 0,
    "run_exit": 0,
    "files": ["include/retry_budget.hpp", "src/retry_budget.cpp", "tests/retry_budget_test.cpp"],
    "diagnostics": "",
    "actors": [
      { "actor": "MemoryFabric", "action": "prepare", "detail": "4-tier budget locked", "ms": 0.4, "ok": true },
      { "actor": "BigBrain", "action": "decode", "detail": "763B + DSpark verify", "ms": 0.0, "ok": true },
      { "actor": "Compiler", "action": "verify", "detail": "g++ PASS · RUN PASS", "ms": 0.0, "ok": true }
    ]
  }
  ```
- **`POST /api/verify`：** 独立した直接検証エンドポイントです。生の Markdown / コードを送信すると、LLM ターンを実行せずに即座に `CompileReport::to_json()` を返します。
- **`POST /v1/chat/completions`：** 標準 OpenAI 互換エンドポイントです。サードパーティクライアントや素のベンチマークに影響しないようデフォルトは `"verify": false` になっており、明示的に `"verify": true` を指定したときのみ検証ループが動作します。

---

## 6. v0.1 検証済みスペックとハードウェア上限

以下の表は、推測値や合成ベンチマークによる水増しを一切含まない **MOLOCH v0.1** の正確なアーキテクチャ、リソース境界、および実装範囲を示しています。

| 項目 | MOLOCH v0.1 検証済みスペック（同居 Student-Teacher-Compiler） |
| :--- | :--- |
| **ランタイムバイナリ** | 単一 stripped ネイティブ C++17 バイナリ、**`2.95 MiB`**（`3,091,184 B`）、コンパイル警告 `0` |
| **GPU バックエンド** | **Pure Vulkan 1.2**（`0% CUDA`、`0% ROCm`、`0% Python` ランタイム依存なし） |
| **リファレンス市販 GPU** | **NVIDIA RTX 5060 Ti 16 GB VRAM**（Student + Teacher 同居で **`15.04 GiB`**、`nvidia-smi <= 15.6 GiB`） |
| **リファレンスホスト RAM** | **市販 DDR5、`<= 52 GiB` `VmRSS`**（`OROCHI_RAM_CAP_MB=49152`、実測 `~27-45 GiB`） |
| **TinyBrain Student（先行コーディング）** | **`Qwen3-4B-Instruct-2507`（`Q4_K_M`、`2.58 GiB` VRAM、36/36 GPU レイヤー、`ctx=16384`）**：`115-130+ tok/s` の高速コーディング＆修正 |
| **BigBrain Teacher（レビュー＆指針提示）** | **`DeepSeek-V4.1-Flash-1214`（763B MoE、`IQ1_S`、`12.34 GiB` VRAM）** + **`196B Engram`** + **`DSpark`** + **`256K` KV Vault（`136 MiB` VRAM）** |
| **Actor ランタイム（`src/moloch/actor_fabric.hpp`）** | インプロセス 4 Virtual Actor Cells（`TinyBrain`、`Compiler`、`BigBrain`、`MemoryFabric`）、セル別ターンミューテックス、遅延アクティベーション、JSON `ActorTrace` |
| **ライブ検証（`src/moloch/compiler_actor.hpp`）** | 汎用マルチファイル抽出、重複除去、RAII `/tmp` サンドボックス、`g++` / `python3` / `gcc` / `rustc` / `go` / `node` コンパイル＆実行、最大 2 回の高速 Student 修正パス + `RepeatLoopGuard` |
| **UI 統合（`src/chat_ui.hpp`）** | `Verify: ON/OFF` トグル、ライブ `VERIFY` / `TEACHER REVIEW` / `STUDENT RECTIFY` フェーズ表示、折りたたみ可能な Teacher レビュー・診断ログ・ActorFabric トレース付き成否バッジ |

---

## 7. エンジニアリング誠実性：v0.1（現行実装）vs v0.2 ロードマップ

MOLOCH v0.1 はスライド上の構想ではなく、現実にコンパイル・実行可能な **アーキテクチャプレビュー** ですが、まだ分散クラスタ OS ではありません。現行 v0.1 で動作する範囲と、意図的に v0.2 へ先送りしている範囲の境界を明確に示します。

### MOLOCH v0.1 で現在動作する機能
- 厳格なセル単位単一ライターターンロック（`BigBrain`、`TinyBrain`、`Compiler`、`MemoryFabric`）、遅延アクティベーション、構造化 JSON ターントレースを備えた **単一プロセス Virtual Actor Fabric（`orochi::moloch::ActorFabric`）**。
- `0% CUDA`・`0% Python` のまま `16 GB VRAM` および `<= 52 GiB RAM` 内で `763B IQ1_S` + `196B Engram` + `256K KV Vault (136 MiB VRAM)` を実行する **実動 4 階層ヘテロジニアスメモリ実行系**。
- 同一 Vulkan 1.2 バイナリ内で厳密な 763B ターゲットに対して検証する **ネイティブ `DSpark` 投機ドラフティング**。
- C++、Python、C、Rust、Go、JS/TS 出力に対して自動の **1 パス標的修復** を行い、HTTP API（`/api/start`、`/api/poll`、`/api/verify`、`/v1/chat/completions`）と組み込み Web UI の双方に接続された **ライブ `CompilerActor` コンパイル＆実行検証**。

### MOLOCH v0.2 ロードマップ予定機能
- **真の非同期メールボックスキューと並列ノンブロッキングアクターパイプライン：** 独立したセッション間で、`CompilerActor` の検証や `MemoryFabricActor` のプリフェッチをストリーミングデコードターンと非同期にオーバーラップ実行。
- **マルチパス修復予算とプロジェクトワークスペース連携：** `CompilerActor` を 1 パスの一時 `/tmp` 検証から拡張し、設定可能な N パス修復予算、インクリメンタルビルドキャッシュ、ユーザー承認済みのワークスペーステストスイート（`ctest`、`pytest`、`cargo test`）に対応。
- **`CompilerActor` 向け OS レベルのプロセス分離：** タイムアウトと一時ディレクトリに加え、信頼できない生成バイナリを Linux namespaces / seccomp / `rlimit` リソースジェイルで隔離。
- **永続 Actor Cell 状態とセッション横断 KV スナップショット：** `BigBrainActor` の 256K KV Vault 状態と `MemoryFabricActor` のホットエキスパートワーキングセットを NVMe にチェックポイント保存し、即座にウォームスタートでプロジェクト切替を実現。
- **マルチノード SoC Fabric：** `<= 3.0 MB` のゼロ依存フットプリントを維持したまま、LAN 上の複数台の市販 8-16 GB ワークステーションを軽量バイナリ RPC で連結。

---

> **まとめ：** MOLOCH v0.1 は、市販ハードウェア（`16 GB VRAM`、`<= 52 GiB RAM`）上で動作する単一 `<= 3.0 MB` の Pure Vulkan 1.2 バイナリが、`763B` フロンティア MoE + `196B` Engram + `256K` コンテキストを実行し、**さらに**実際のコンパイラ検証と自動修復でループを閉じられることを実証しています。これによりローカル AI は、未検証のテキストストリームから規律ある **AI-on-SoC** へと進化します。
