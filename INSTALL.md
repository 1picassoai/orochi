# Installing & Running OROCHI

OROCHI is a single, self-contained **Pure C++17 + Vulkan 1.2** binary (`~367 KB`) — **0% CUDA, 0% Python, 0% PyTorch, 0% 2-bit**.  
It runs standard, unmodified open-weights models (Dense or MoE) directly on consumer GPUs (NVIDIA, AMD, or Intel).

> **Requirements:** Linux `x86_64` with any Vulkan 1.2–capable GPU (NVIDIA, AMD, or Intel).  
> Standard desktop Linux drivers already include `libvulkan.so.1`. On minimal/headless Ubuntu or Docker containers, install `sudo apt install -y libvulkan1 libegl1` (NVIDIA) or `sudo apt install -y libvulkan1 mesa-vulkan-drivers` (AMD/Intel). No CUDA Toolkit, no Vulkan SDK, no Python, and no PyTorch needed.

---

## Step 1 — Install OROCHI

Install the single binary with one command:

```bash
curl -fsSL https://orochi.juvina.ai/install.sh | sh
```

Or download the binary directly from **[GitHub Releases](https://github.com/1picassoai/orochi/releases)**, extract it, and make it executable:

```bash
tar -xzf orochi-v0.1.0-linux-x86_64.tar.gz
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
  Precision Floor   : 100% Full 4-bit S4 (0% 2-bit · 0% 3-bit)
  71.9 GB 35B MoE   : READY (Dual-Brain GPU+RAM · 100% 4-bit S4)
  55.6 GB 27B Dense : Dual-Brain GPU+RAM (4-bit S4 · 16 GB+ for all-GPU)
  <=14B Dense (28G) : FITS 100% ON GPU (4-bit S4)
================================================================
```

---

## Step 3 — Run Your Own Model (Dense or MoE)

OROCHI is **model-agnostic** — there are no custom OROCHI model repos to download. Point `orochi run` at any standard Hugging Face repo ID or local folder containing `config.json` and `.safetensors` weights:

```bash
# Option A: Official Hugging Face model ID (Dense or MoE)
orochi run Qwen/Qwen3.5-27B
# or
orochi run Qwen/Qwen3.5-35B-A3B

# Option B: Any local directory with config.json + .safetensors
orochi run /path/to/your/model
```

### What Happens Automatically on First Run

1. **Hardware Probe Runs First** — OROCHI measures your exact GPU VRAM and real memory bandwidth.
2. **Model Inspection (`config.json`)** — automatically detects Dense vs. MoE architecture, layer dimensions, attention/router layout, and model size.
3. **One-Time On-The-Fly Compression** — streams **1 `.safetensors` shard at a time** (minimal temp disk usage), compresses directly on your GPU into OROCHI's hardware-fitted layout, cleans up the temporary shard, and saves a local `.oro` cache on your machine.
4. **Starts Serving Immediately** — launches both:
   - **Web Chat UI:** `http://127.0.0.1:8080`
   - **OpenAI-Compatible API:** `http://127.0.0.1:8080/v1/chat/completions`
5. **Fast Restarts (`~5s`)** — every subsequent `orochi run ...` loads straight from your local `.oro` cache with zero re-compression.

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

## Need Help or Running a Different Model?

If you have any issues installing OROCHI or running your model, please let us know in the **[GitHub Issues](https://github.com/1picassoai/orochi/issues)** section and include the output of `orochi probe` along with the model you tried.
