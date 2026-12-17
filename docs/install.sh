#!/usr/bin/env sh
# OROCHI v0.2.1 — 1-Line Linux x86_64 Installer (Pure C++17 + Vulkan 1.2 · 0% CUDA · 0% Python · 0% PyTorch)
set -eu

VER="v0.2.1"
BIN_DIR="${OROCHI_BIN_DIR:-$HOME/.local/bin}"
URL="https://github.com/1picassoai/orochi/releases/download/${VER}/orochi-${VER}-linux-x86_64.tar.gz"

echo "[OROCHI] Installing OROCHI ${VER} (Pure Vulkan 1.2 · 0% CUDA · 0% Python) to ${BIN_DIR}/orochi ..."
mkdir -p "${BIN_DIR}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

curl -fsSL "${URL}" -o "${TMP_DIR}/orochi.tar.gz"
tar -xzf "${TMP_DIR}/orochi.tar.gz" -C "${TMP_DIR}"
install -m 0755 "${TMP_DIR}/orochi" "${BIN_DIR}/orochi"

echo ""
echo "=================================================================="
echo " OROCHI ${VER} Installed Successfully!"
echo "=================================================================="
echo " 1) Probe your GPU VRAM & real memory bandwidth (0.2s, 0% CUDA):"
echo "    ${BIN_DIR}/orochi probe"
echo ""
echo " 2) Run any standard Hugging Face or local model (Dense or MoE):"
echo "    ${BIN_DIR}/orochi run Qwen/Qwen3.5-35B-A3B --port 8080"
echo "    (Web UI + OpenAI API live on http://127.0.0.1:8080)"
echo ""
echo " Tip: Add ${BIN_DIR} to your PATH if 'orochi' is not found."
echo " Need help? Open an issue at https://github.com/1picassoai/orochi/issues"
echo "=================================================================="
