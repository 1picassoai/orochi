# Installing & Running OROCHI (`v0.2.3`)

OROCHI is a single, self-contained **Pure C++17 + Vulkan 1.2** binary (`<1 MB` compressed) — **0% CUDA, 0% Python, 0% PyTorch**.  
It runs standard quantized `.gguf` files (Meta `Muse-Glimmer-1.5-30B`, `Qwen3.5-35B-A3B`, etc.) and raw Hugging Face `.safetensors` directly on consumer GPUs (NVIDIA, AMD, or Intel).

> **Requirements:** Windows 10/11 `x86_64` or Linux `x86_64` with any Vulkan 1.2–capable GPU (NVIDIA, AMD, or Intel).  
> Standard desktop Windows & Linux GPU drivers already include `vulkan-1.dll` / `libvulkan.so.1`. On minimal/headless Ubuntu or Docker containers, install `sudo apt install -y libvulkan1 libegl1` (NVIDIA) or `sudo apt install -y libvulkan1 mesa-vulkan-drivers` (AMD/Intel). No CUDA Toolkit, no Vulkan SDK, no MSVC Redistributable, no Python, and no PyTorch needed.

---

## Step 1 — Install OROCHI

### Windows `x86_64` (PowerShell)

Install the standalone `orochi.exe` (`764 KB` zip, zero external DLLs) with one command:

```powershell
irm https://orochi.juvina.ai/install.ps1 | iex
```

Or download `orochi-v0.2.3-windows-x86_64.zip` directly from **[GitHub Releases](https://github.com/1picassoai/orochi/releases/latest)** and extract `orochi.exe`.

### Linux `x86_64`

Install the single binary with one command:

```bash
curl -fsSL https://orochi.juvina.ai/install.sh | sh
```

Or download `orochi-v0.2.3-linux-x86_64.tar.gz` directly from **[GitHub Releases](https://github.com/1picassoai/orochi/releases/latest)**, extract it, and make it executable:

```bash
tar -xzf orochi-v0.2.3-linux-x86_64.tar.gz
chmod +x orochi
```

---

## Step 2 — Run Hardware Probe *(Optional standalone check — also runs automatically first in Step 3)*

Verify your GPU, usable VRAM, real GDDR memory bandwidth, and model fit in `0.2s`:

```bash
orochi probe
```

Example live output on an 8 GB consumer GPU:

```text
================================================================
  OROCHI Vulkan 1.2 Hardware Probe (0% CUDA · 0% Python)
================================================================
  GPU Device        : NVIDIA GeForce RTX 3070
  Dedicated VRAM    : 8.00 GiB
  Real GDDR BW      : 428.6 GB/s (measured live)
  MoE Precision     : 100% Full 4-bit S4 (0% 2-bit)
  71.9 GB 35B MoE   : READY (Dual-Brain GPU+RAM)
  55.6 GB 27B Dense : READY (Dual-Brain GPU+RAM)
  <=14B Dense (28G) : FITS 100% ON GPU (4-bit S4)
================================================================
```

---

## Step 3 — Run Any Standard Model (Full Dense or MoE)

OROCHI is **model-agnostic** — no custom model repos required. Point `orochi run` at any standard Hugging Face repo ID or local folder containing `config.json` and `.safetensors` weights:

```bash
# Full Dense 27B (55.6 GB BF16) on an 8 GB GPU:
orochi run Qwen/Qwen3.8-27B --port 8080

# Or 35B MoE (71.9 GB BF16) on an 8 GB GPU:
orochi run Qwen/Qwen3.5-35B-A3B --port 8080

# Or Day-0 NVIDIA Nemotron 3.5 Decision 8B (16.98 GB BF16 -> 3.92 GB VRAM):
orochi run nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --port 8080
# CLI one-shot calibrated decision:
orochi decide nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --request '{"state":"Since 09:12 checkout returns 500.","questions":{"urgent":{"type":"noul","instructions":"Is this urgent?"}}}'

# Or any local directory with config.json + .safetensors:
orochi run /path/to/your/model --port 8080
```

### What Happens Automatically on First Run

1. **Hardware Probe Runs First** — OROCHI measures your exact GPU VRAM and real memory bandwidth.
2. **Model Inspection (`config.json`)** — automatically detects Dense vs. MoE architecture and fits the model to your hardware.
3. **One-Time On-The-Fly Packing** — streams **1 `.safetensors` shard at a time** (minimal temp disk usage), compresses directly into OROCHI's hardware-fitted layout, cleans up the temporary shard, and saves a local `.oro` cache.
4. **Starts Serving Immediately** — launches both:
   - **Web Chat UI:** `http://127.0.0.1:8080`
   - **OpenAI-Compatible API:** `http://127.0.0.1:8080/v1/chat/completions`
5. **Fast Restarts** — subsequent `orochi run ...` launches load straight from your local `.oro` cache with zero re-downloading.

### Quick API Test

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "orochi",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C++."}]
  }'
```

---

## Need Help or Testing a Different Model?

If you run into any issues installing OROCHI or running your model, please open an issue in **[GitHub Issues](https://github.com/1picassoai/orochi/issues)** with your `orochi probe` output and model name.
