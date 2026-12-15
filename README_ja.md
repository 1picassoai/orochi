<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <a href="./README_zh.md">中文</a> &middot;
    <strong>日本語</strong>
  </p>

  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-icon.png" alt="OROCHI" width="112" height="112" />
  </a>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p><strong>8 GB GPU 1枚で 55 GB超のフルデンス 27B および 72 GB MoE フロンティアモデルを動作させる — 純粋 C++17 + Vulkan 1.2（CUDA 0%・Python 0%・PyTorch 0%）。</strong></p>

  <p>
    わずか <strong>847 KB</strong> の単一ネイティブバイナリ（<code>348 KB</code> <code>.tar.gz</code>）。GPU 自動計測、標準 Hugging Face <code>.safetensors</code> からのストリーミング圧縮、GPU + ホスト RAM デュアルブレイン実行、Web UI・OpenAI 互換 API を内蔵しています。
  </p>

  <p>
    <a href="https://github.com/1picassoai/orochi/releases"><img src="https://img.shields.io/badge/release-v0.2.0%20Linux%20x86__64-215440?style=flat-square" alt="Release v0.2.0" /></a>
    <img src="https://img.shields.io/badge/runtime-Pure%20Vulkan%201.2%20(0%25%20CUDA)-B8351A?style=flat-square" alt="Pure Vulkan 1.2" />
    <img src="https://img.shields.io/badge/27B%20Dense%208GB-16.77%20tok%2Fs%20%7C%2078.05%25%20HE-215440?style=flat-square" alt="27B Dense" />
    <img src="https://img.shields.io/badge/35B%20MoE%208GB-21.35%20tok%2Fs%20%7C%2090.85%25%20HE-B8351A?style=flat-square" alt="35B MoE" />
  </p>

  <p>
    <a href="./INSTALL.md"><strong>インストール・クイックスタート</strong></a> &middot;
    <a href="https://orochi.juvina.ai/proof.html"><strong>難問コーディング実証 (&lt;think&gt; + コード)</strong></a> &middot;
    <a href="https://orochi.juvina.ai/benchmarks.html">164問 HumanEval 全件監査</a> &middot;
    <a href="https://orochi.juvina.ai">公式サイト</a> &middot;
    <a href="https://github.com/1picassoai/orochi/issues">Issues</a>
  </p>

  <br />
  <a href="https://orochi.juvina.ai">
    <img src="./assets/orochi-architecture.gif" alt="OROCHI — 純粋 Vulkan 1.2 ベアメタル推論エンジン" width="100%" />
  </a>
</div>

---

## 2コマンドで導入・起動（Linux `x86_64` · NVIDIA / AMD / Intel Vulkan 1.2 対応）

OROCHI は**モデル非依存**です。専用変換モデルのアップロードは不要で、標準の Hugging Face リポジトリまたはローカルの `.safetensors` フォルダをそのまま指定できます：

```bash
# 1. 単一 847 KB バイナリをインストール（CUDA 0%・Python 0%・PyTorch 0%）
curl -fsSL https://orochi.juvina.ai/install.sh | sh

# 2. 8 GB GPU で 55.6 GB フルデンス 27B または 71.9 GB 35B MoE を即座に実行：
orochi run Qwen/Qwen3.8-27B --port 8080
# または
orochi run Qwen/Qwen3.5-35B-A3B --port 8080
```

**初回起動時に自動で実行される処理：**
1. **ハードウェア計測（`orochi probe`）** — 0.2秒で GPU VRAM 容量と実測メモリ帯域幅を自動検出します。
2. **モデル解析（`config.json`）** — Dense / MoE を自動判別し、環境に合わせて最適化します。
3. **1シャードずつのストリーミング圧縮** — 標準の `.safetensors` を順次ローカル `.oro` キャッシュへ保存し、一時ファイルを自動削除します。
4. **即座にサービング開始** — ローカル **Web チャット UI**（`http://127.0.0.1:8080`）と **OpenAI 互換 API**（`/v1/chat/completions`）を同時に起動します。

---

## 実測 164/164 公式 HumanEval ベンチマーク（`v0.2.0` · 単一 8 GB RTX 3070）

以下の数値はすべて市販の **8 GB RTX 3070 1枚** 上での実測値です（単一ユーザー `B=1` 公式 `pass@1`、バッチ水増し・投機デコードなし、**CUDA 0%・Python 0%・PyTorch 0%**）：

| モデル | 元 BF16 サイズ | 実行モード | 実測 VRAM | 実測 `B=1` 速度 | 公式 HumanEval (`pass@1`) |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Qwen/Qwen3.8-27B**<br />*（27.8B フルデンス）* | `55.6 GB` | 混合 4-bit / 2-bit · デュアルブレイン | **`7.47 / 8 GB`** | **`16.77 tok/s` 平均**<br />*（最大 `17.62 tok/s`）* | **`78.05%`** (`128/164`) · 生 [CSV](./docs/benchmarks/qwen38_27b_humaneval_164.csv) |
| **Qwen/Qwen3.5-35B-A3B**<br />*（35B MoE・3B 活性）* | `71.9 GB` | フル 4-bit · デュアルブレイン | **`7.38 / 8 GB`** | **`21.35 tok/s` 平均**<br />*（最大 `31.15 tok/s`）* | **`90.85%`** (`149/164`) · 生 [CSV](./docs/benchmarks/moe_humaneval_164.csv) |

> 全 164 問の PASS / FAIL を含む生の CSV・JSON 台帳は [`/docs/benchmarks`](./docs/benchmarks/) および **[orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)** で公開しています。

---

## 今後の対応予定モデル

OROCHI は特定のチェックポイントに依存せず、最新のオープンウェイトモデルへ順次対応していきます：
- **GLM-4.5 Air**（Zhipu AI）
- **Ling**（InclusionAI）
- **Gemma**（Google）
- **その他すべての最新主要オープンウェイトモデル**（Dense・MoE）— ご希望のモデルは [GitHub Issues](https://github.com/1picassoai/orochi/issues) よりお気軽にリクエストください。

---

## コミュニティ＆サポート

- **不具合報告・モデル検証：** `orochi probe` の出力とモデル名を添えて **[GitHub Issues](https://github.com/1picassoai/orochi/issues)** までお寄せください。
- **社会貢献：** 収益は **Down Syndrome UK**（[downsyndromeuk.co.uk/think-again](https://downsyndromeuk.co.uk/think-again)）の支援に充てられます。
- **お問い合わせ：** [vinn.joseph@Juvina.onmicrosoft.com](mailto:vinn.joseph@Juvina.onmicrosoft.com)
