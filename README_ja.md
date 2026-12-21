<div align="center">
  <p>
    <a href="./README.md">English</a> &middot;
    <a href="./README_zh.md">中文</a> &middot;
    <strong>日本語</strong>
  </p>

  <h1>OROCHI &nbsp;大蛇</h1>

  <p><strong>8 GB GPU 1枚で 30B 密結合モデル（27–29 tok/s）＆ 35B MoE モデル（38.1 tok/s）を実行。</strong><br />
  Apache-2.0 オープンソース・単一バイナリ C++17 + Vulkan 1.2 エンジン（Windows &amp; Linux）&middot; CUDA不要 &middot; Python不要 &middot; 投機的デコード不使用。</p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-215440.svg" alt="Apache 2.0" /></a>
    <a href="https://github.com/1picassoai/orochi/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/Release-v0.3.0-FF6B00.svg" alt="v0.3.0 をダウンロード" /></a>
    <a href="https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2"><img src="https://img.shields.io/badge/Engineering%20Deep%20Dive-GitHub%20Wiki-1B1916.svg" alt="技術解説 Wiki" /></a>
    <a href="https://github.com/1picassoai/orochi/stargazers"><img src="https://img.shields.io/github/stars/1picassoai/orochi?style=flat&color=FF6B00" alt="GitHub Stars" /></a>
  </p>
</div>

---

## プラットフォーム選択（`v0.3.0`）

| プラットフォーム | ハードウェア要件 | 8 GB 実機ベンチマーク（通常デコード・SDなし） | 直接ダウンロード | 技術解説 |
| :--- | :--- | :--- | :--- | :--- |
| **Linux (`x86_64`)** | 8 GB+ Vulkan 1.2 GPU（NVIDIA / AMD） | **Muse-Glimmer-1.5 30B**（`15.7 GB` GGUF）on 8 GB RTX 3070：**27–29 tok/s**、**7.53 / 8.00 GiB VRAM**、**32K VRAM KV** *(KV-Vault で 262K)* | [`orochi-v0.3.0-linux-x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-linux-x86_64) | [30B を 8 GB VRAM に収める仕組み →](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2) |
| **Windows (`x64`)** | 8 GB+ Vulkan 1.2 GPU（CUDA Toolkit 不要） | **Qwen3.5-35B-A3B**（MoE GGUF）on 8 GB RTX 3070：**38.1 tok/s**、**262K KV-Vault** | [`orochi-v0.3.0-windows-x86_64.exe`](https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-windows-x86_64.exe) | [GitHub Wiki ホーム →](https://github.com/1picassoai/orochi/wiki) |

---

## 30秒で起動

**Linux (`x86_64`):**
```bash
chmod +x orochi-v0.3.0-linux-x86_64
./orochi-v0.3.0-linux-x86_64 run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

**Windows (PowerShell):**
```powershell
.\orochi-v0.3.0-windows-x86_64.exe run .\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

内蔵 **Web チャット UI**（`http://127.0.0.1:8080`）に加え、**OpenAI (`/v1/*`)** と **Ollama (`/api/*`)** 互換 API を同時起動し、**Cline・Roo Code・Cursor・Aider・Open WebUI** からそのまま接続できます。

---

## 実機計測ベンチマーク（8 GB RTX 3070 1枚 · Pure Vulkan 1.2）

| モデル | 実使用 VRAM (`nvidia-smi`) | 通常デコード速度 | コンテキスト | 品質・備考 |
| :--- | :---: | :---: | :---: | :--- |
| **Meta `Muse-Glimmer-1.5-30B`** *(Dense · Q4_K GGUF)* | **7.53 / 8.00 GiB** (`7775 MiB`) | **27.0–29.1 tok/s** *(8.8K マルチターンで 26.6 tok/s)* | **32K VRAM** *(KV-Vault 262K)* | **GPU 重みを 100% 3.125-bit 化** (`W_q, W_o, W_gate, W_up, W_down`) + L2 常駐 4行 AVX2 テール · 難関 TS+Jest `7.0–7.5 / 8` |
| **`Qwen3.5-35B-A3B`** *(MoE · Q4_K GGUF)* | **7.4 / 8.00 GiB** | **38.1 tok/s** | **262K KV-Vault** | CUDA不要・Python不要・Vulkan VUID エラー 0 |
| **`Qwen3.8-27B`** *(Dense)* | **7.5 / 8.00 GiB** | **16.8 tok/s** | **100K+** | 密結合ハイブリッド推論 |

> **詳細なメモリ計算＆最適化解説：** [Running 30B Dense Models in 8 GB VRAM at 27 tok/s in Pure Vulkan 1.2 (GitHub Wiki)](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)

---

## ソースからビルド（`g++` + Vulkan 1.2 · 約10秒）

```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi probe
```

---

## ライセンス

**[Apache License, Version 2.0](./LICENSE)** の下で公開されています。
