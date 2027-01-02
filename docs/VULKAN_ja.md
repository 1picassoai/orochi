[English](VULKAN.md) | [Deutsch](VULKAN_de.md) | **日本語**

# OROCHI for Linux & Windows（Pure Vulkan 1.2 · Stable）

NVIDIA、AMD、Intel GPU 向けの Pure **C++17 + Vulkan 1.2** 推論エンジンです（Linux バイナリ `~2.3 MB` / Windows `.exe` `~3.3 MB`）。OpenAI 互換および Ollama 互換 API と組み込み Web Chat UI を備えています。

Apple Silicon Mac（Beta）については [Apple Silicon ガイド](./APPLE_SILICON_ja.md) を参照してください。

---

## ダウンロード（`v0.3.1`）

- **Linux（`x86_64` · `~2.3 MB`）：** [`orochi-v0.3.1-linux-x86_64`](https://github.com/1picassoai/orochi/releases/download/v0.3.1/orochi-v0.3.1-linux-x86_64)
- **Windows（`x64` · `~3.3 MB`）：** [`orochi-v0.3.1-windows-x86_64.exe`](https://github.com/1picassoai/orochi/releases/download/v0.3.1/orochi-v0.3.1-windows-x86_64.exe)

---

## クイックスタート

**Linux（`x86_64`）：**
```bash
chmod +x orochi-v0.3.1-linux-x86_64
./orochi-v0.3.1-linux-x86_64 run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

**Windows（PowerShell）：**
```powershell
.\orochi-v0.3.1-windows-x86_64.exe run .\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

---

## 実測ベンチマーク（Pure Vulkan 1.2 · プレーンデコード）

| モデル | GPU | アクティブ VRAM | プレーンデコード | コンテキスト | 補足 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Meta `Muse-Glimmer-1.5-30B`** *(Dense · Q4_K)* | **16 GB RTX 5070 Ti** | **10.78 / 15.92 GiB** | **60.9 tok/s** *(4.7K 実コード)* | **262K 100% GPU VRAM KV** | 52/52 レイヤー 100% GPU 3.125-bit DP4A（CPU テール `0`、4-bit LM Head） |
| **Meta `Muse-Glimmer-1.5-30B`** *(Dense · Q4_K)* | **8 GB RTX 3070** | **7.53 / 8.00 GiB** | **27.0-29.1 tok/s** *(8.8K で 26.6)* | **32K VRAM** *(262K KV-Vault)* | 100% 3.125-bit GPU 重み + L2 常駐 4-row AVX2 テール |
| **`Qwen3.5-35B-A3B`** *(MoE · Q4_K)* | **8 GB RTX 3070** | **7.40 / 8.00 GiB** | **38.1 tok/s** | **262K KV-Vault** | Pure Vulkan 1.2、Vulkan バリデーションエラー 0 |
| **`Qwen3.8-27B`** *(Dense)* | **8 GB RTX 3070** | **7.50 / 8.00 GiB** | **16.8 tok/s** | **100K+** | フル Dense Dual-Brain |

> **技術詳細解説：** [Pure Vulkan 1.2 で 8 GB VRAM 上に 30B Dense モデルを 27 tok/s で動かす仕組み（GitHub Wiki）](https://github.com/1picassoai/orochi/wiki/Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)

---

## ソースからのビルド（標準 Ubuntu 22.04 / 24.04 / 26.04）

標準の `libvulkan.so.1` のみにリンクします（ネイティブ `VK_EXT_subgroup_size_control` Wave32 対応 AMD Mesa RADV、NVIDIA Vulkan、または Intel ANV）。
```bash
sudo apt-get update && sudo apt-get install -y g++ make glslang-tools libvulkan-dev vulkan-tools
git clone https://github.com/1picassoai/orochi.git && cd orochi
make -j4
./build/orochi probe
```

---

## マルチ GPU（`--tp` / `--pp`）＆ NVMe-to-VRAM 直接ストリーミング（`O_DIRECT`）

```bash
# シングル GPU スモークテスト（AMD Mesa RADV / Ryzen AI Max+ 395 / NVIDIA）
./build/orochi run /path/to/model.gguf --prompt "Write a C++17 ring buffer." --max-tokens 128

# マルチ GPU 4 基テンソル並列（--tp）
./build/orochi run /path/to/model.gguf --tp --dp4a --prompt "Explain Vulkan subgroups." --max-tokens 128

# 4 GPU 構成での OpenAI 互換 HTTP サーバー起動
./build/orochi serve /path/to/model.gguf --tp --dp4a --port 8080

# 大規模階層型 MoE モデル（DeepSeek-V4.1-Flash-1214 763B / Qwen3.5-397B-A17B）
./build/orochi serve /path/to/763B-MoE-Q4.gguf --tp --port 8080
```

### 実測マルチ GPU Pure Vulkan 1.2 ベンチマーク（`--tp`、`DP4A=ON`、プレーンデコード）

| ハードウェア | モデル | モード | 実測速度 | ピークホスト RAM |
| :--- | :--- | :---: | :---: | :---: |
| **4x RTX 4090（96 GB VRAM）** | **`Qwen3.5-35B-A3B`（`Q4_K_M`、20.6 GiB）** | `--tp`（All-GPU） | **206.5 tok/s** *(4x DP4A、ホストコピー 0.25x)* | `< 0.5 GiB`（`O_DIRECT`） |
| **4x RTX 4090（96 GB VRAM）** | **`Qwen3.5-397B-A17B`（`IQ4_XS`、214 GiB）** | `--tp` 階層型 MoE | **10.7-11.7 tok/s** | `< 0.6 GiB`（`O_DIRECT`） |
| **4x RTX 5090（128 GB VRAM）** | **`DeepSeek-V4.1-Flash-1214`（`Q4_K_M`、425 GiB）** | `--tp` 階層型 MoE | **6.1-6.5 tok/s** | `< 0.6 GiB`（`O_DIRECT`） |

[<- メイン README に戻る](../README_ja.md)
