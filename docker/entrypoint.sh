#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="${OROCHI_MODELS_DIR:-/workspace/models}"
PORT="${OROCHI_PORT:-8080}"
CTX="${OROCHI_CTX:-32768}"
URL="${MODEL_URL:-https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
FNAME="${MODEL_FILE:-$(basename "${URL%%\?*}")}"
TARGET="${MODELS_DIR}/${FNAME}"

mkdir -p "$MODELS_DIR"

echo "================================================================="
echo "  OROCHI (大蛇) — Pure Vulkan 1.2 Inference Engine (0% CUDA)"
echo "  Model : ${FNAME}"
echo "  Port  : ${PORT} (OpenAI /v1 + Ollama /api)"
echo "  Ctx   : ${CTX}"
echo "================================================================="

/usr/local/bin/orochi probe --all || true

if [[ ! -f "$TARGET" ]] || [[ -f "${TARGET}.aria2" ]]; then
    echo "[OROCHI] Downloading ${FNAME} via 8 parallel streams..."
    ARIA_ARGS=(
        -x 8 -s 8 -k 8M
        --continue=true
        --max-tries=8
        --retry-wait=2
        --lowest-speed-limit=50K
        --timeout=30
        --summary-interval=10
        --dir="$MODELS_DIR"
        --out="$FNAME"
    )
    if [[ -n "${HF_TOKEN:-}" ]]; then
        ARIA_ARGS+=(--header="Authorization: Bearer ${HF_TOKEN}")
    fi
    aria2c "${ARIA_ARGS[@]}" "$URL"
fi

echo "[OROCHI] Launching server on http://0.0.0.0:${PORT} ..."
exec /usr/local/bin/orochi run "$TARGET" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --ctx "$CTX" \
    --models-dir "$MODELS_DIR" \
    ${OROCHI_EXTRA_ARGS:-}
