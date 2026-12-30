#!/usr/bin/env sh
# OROCHI - One-Line Hugging Face Inference Endpoint Launcher
# Usage: curl -fsSL https://orochi.juvina.ai/install.sh | sh
# Zero external dependencies beyond curl. Your token stays local and is sent directly to Hugging Face.
set -eu

IMAGE_URL="ghcr.io/1picassoai/orochi-serve-public:latest"
HF_WHOAMI_URL="https://huggingface.co/api/whoami-v2"
HF_ENDPOINTS_BASE="https://api.endpoints.huggingface.cloud/v2/endpoint"

ts() {
  date +"%H:%M:%S"
}

log() {
  printf "[%s] %s\n" "$(ts)" "$1"
}

fail() {
  printf "\nError: %s\n" "$1" >&2
  exit 1
}

json_escape() {
  printf "%s" "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'
}

json_get() {
  # Extract first simple string field from compact/pretty JSON without jq
  printf "%s" "$1" | tr '\n' ' ' | sed -n "s/.*\"$2\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p" | head -n 1
}

read_tty() {
  _prompt="$1"
  _default="${2:-}"
  _secret="${3:-0}"
  _val=""
  if [ -n "$_default" ]; then
    printf "%s [%s]: " "$_prompt" "$_default" >/dev/tty 2>/dev/null || printf "%s [%s]: " "$_prompt" "$_default"
  else
    printf "%s: " "$_prompt" >/dev/tty 2>/dev/null || printf "%s: " "$_prompt"
  fi
  if [ "$_secret" = "1" ] && [ -r /dev/tty ]; then
    stty -echo </dev/tty 2>/dev/null || true
    IFS= read -r _val </dev/tty || true
    stty echo </dev/tty 2>/dev/null || true
    printf "\n" >/dev/tty 2>/dev/null || true
  elif [ -r /dev/tty ]; then
    IFS= read -r _val </dev/tty || true
  else
    IFS= read -r _val || true
  fi
  if [ -z "$_val" ]; then
    _val="$_default"
  fi
  printf "%s" "$_val"
}

command -v curl >/dev/null 2>&1 || fail "curl is required to launch an endpoint."

printf "\n"
printf "==================================================================\n"
printf "  OROCHI / One-Line Hugging Face Inference Endpoint Launcher\n"
printf "  Private single-GPU serving inside your own Hugging Face account\n"
printf "==================================================================\n\n"

# 1. Hugging Face Token
HF_TOKEN="${HF_TOKEN:-}"
if [ -z "$HF_TOKEN" ]; then
  printf "Create a token with Inference Endpoints write permission at:\n"
  printf "  https://huggingface.co/settings/tokens\n\n"
  HF_TOKEN="$(read_tty "Hugging Face API Token (hf_...)" "" 1)"
fi
[ -n "$HF_TOKEN" ] || fail "Hugging Face token is required."

log "Verifying Hugging Face account..."
WHOAMI_RES="$(curl -sS -w "\n%{http_code}" \
  -H "Authorization: Bearer ${HF_TOKEN}" \
  -H "Accept: application/json" \
  "${HF_WHOAMI_URL}")" || fail "Could not reach huggingface.co."

WHOAMI_CODE="$(printf "%s" "$WHOAMI_RES" | tail -n 1)"
WHOAMI_BODY="$(printf "%s" "$WHOAMI_RES" | sed '$d')"
[ "$WHOAMI_CODE" = "200" ] || fail "Hugging Face rejected this token (HTTP ${WHOAMI_CODE}). Verify your token and try again."

DETECTED_USER="$(json_get "$WHOAMI_BODY" "name")"
[ -n "$DETECTED_USER" ] || fail "Could not determine Hugging Face username."
log "Authenticated as ${DETECTED_USER}."

# 2. Namespace
HF_NAMESPACE="${HF_NAMESPACE:-}"
if [ -z "$HF_NAMESPACE" ]; then
  HF_NAMESPACE="$(read_tty "Hugging Face namespace (username or org)" "$DETECTED_USER")"
fi
[ -n "$HF_NAMESPACE" ] || fail "Namespace is required."

# 3. Model Selection
OROCHI_MODEL="${OROCHI_MODEL:-}"
if [ -z "$OROCHI_MODEL" ]; then
  printf "\nSelect a model to deploy:\n"
  printf "  1) Qwen/Qwen2.5-32B-Instruct       (Recommended on 1x L4 24 GB)\n"
  printf "  2) mistralai/Devstral-Small-2505    (Recommended on 1x L4 24 GB)\n"
  printf "  3) meta-llama/Llama-3.3-70B-Instruct (Recommended on 1x L40S 48 GB)\n"
  printf "  4) deepseek-ai/DeepSeek-V3          (Frontier 763B class on 1x L40S)\n"
  printf "  5) Custom Hugging Face repository\n\n"
  CHOICE="$(read_tty "Choose model [1-5]" "1")"
  case "$CHOICE" in
    1) OROCHI_MODEL="Qwen/Qwen2.5-32B-Instruct" ;;
    2) OROCHI_MODEL="mistralai/Devstral-Small-2505" ;;
    3) OROCHI_MODEL="meta-llama/Llama-3.3-70B-Instruct" ;;
    4) OROCHI_MODEL="deepseek-ai/DeepSeek-V3" ;;
    5) OROCHI_MODEL="$(read_tty "Hugging Face model repo (org/model)" "Qwen/Qwen2.5-32B-Instruct")" ;;
    *) OROCHI_MODEL="$CHOICE" ;;
  esac
fi

# 4. GPU Instance Type
OROCHI_GPU="${OROCHI_GPU:-}"
if [ -z "$OROCHI_GPU" ]; then
  DEFAULT_GPU="nvidia-l4"
  case "$OROCHI_MODEL" in
    *70B*|*DeepSeek*|*123B*) DEFAULT_GPU="nvidia-l40s" ;;
  esac
  printf "\nSelect GPU instance:\n"
  printf "  1) nvidia-l4    (1x NVIDIA L4 24 GB)\n"
  printf "  2) nvidia-l40s  (1x NVIDIA L40S 48 GB)\n"
  printf "  3) nvidia-a10g  (1x NVIDIA A10G 24 GB)\n\n"
  GPU_CHOICE="$(read_tty "Choose GPU [1-3]" "$DEFAULT_GPU")"
  case "$GPU_CHOICE" in
    1|nvidia-l4)   OROCHI_GPU="nvidia-l4" ;;
    2|nvidia-l40s) OROCHI_GPU="nvidia-l40s" ;;
    3|nvidia-a10g) OROCHI_GPU="nvidia-a10g" ;;
    *)             OROCHI_GPU="$GPU_CHOICE" ;;
  esac
fi

# 5. Region
OROCHI_REGION="${OROCHI_REGION:-}"
if [ -z "$OROCHI_REGION" ]; then
  printf "\nSelect cloud region:\n"
  printf "  1) eu-west-1 (Europe / Ireland)\n"
  printf "  2) us-east-1 (US East / Virginia)\n\n"
  REG_CHOICE="$(read_tty "Choose region [1-2]" "1")"
  case "$REG_CHOICE" in
    1|eu-west-1) OROCHI_REGION="eu-west-1" ;;
    2|us-east-1) OROCHI_REGION="us-east-1" ;;
    *)           OROCHI_REGION="$REG_CHOICE" ;;
  esac
fi

# 6. License Key
OROCHI_LICENSE_KEY="${OROCHI_LICENSE_KEY:-}"
if [ -z "$OROCHI_LICENSE_KEY" ]; then
  OROCHI_LICENSE_KEY="$(read_tty "OROCHI License Key (use 'trial' for Free Tier)" "trial")"
fi
[ -n "$OROCHI_LICENSE_KEY" ] || OROCHI_LICENSE_KEY="trial"

SCALE_TO_ZERO="${OROCHI_SCALE_TO_ZERO:-15}"

# Endpoint Name (DNS-safe, <= 32 chars)
if [ -n "${OROCHI_ENDPOINT_NAME:-}" ]; then
  ENDPOINT_NAME="$OROCHI_ENDPOINT_NAME"
else
  SHORT_SLUG="$(printf "%s" "${OROCHI_MODEL##*/}" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9]/-/g; s/--*/-/g; s/^-//; s/-$//' | cut -c1-14 | sed 's/-$//')"
  SUFFIX="$(date +%M%S)"
  ENDPOINT_NAME="orochi-${SHORT_SLUG:-llm}-${SUFFIX}"
fi

ESC_NAME="$(json_escape "$ENDPOINT_NAME")"
ESC_MODEL="$(json_escape "$OROCHI_MODEL")"
ESC_GPU="$(json_escape "$OROCHI_GPU")"
ESC_REGION="$(json_escape "$OROCHI_REGION")"
ESC_KEY="$(json_escape "$OROCHI_LICENSE_KEY")"
ESC_IMG="$(json_escape "$IMAGE_URL")"

PAYLOAD="{
  \"name\": \"${ESC_NAME}\",
  \"type\": \"authenticated\",
  \"provider\": {
    \"vendor\": \"aws\",
    \"region\": \"${ESC_REGION}\"
  },
  \"compute\": {
    \"accelerator\": \"gpu\",
    \"instanceType\": \"${ESC_GPU}\",
    \"instanceSize\": \"x1\",
    \"scaling\": {
      \"minReplica\": 0,
      \"maxReplica\": 1,
      \"scaleToZeroTimeout\": ${SCALE_TO_ZERO}
    }
  },
  \"model\": {
    \"framework\": \"custom\",
    \"task\": \"custom\",
    \"repository\": \"${ESC_MODEL}\",
    \"image\": {
      \"custom\": {
        \"url\": \"${ESC_IMG}\",
        \"port\": 8000,
        \"healthRoute\": \"/health\"
      }
    },
    \"env\": {
      \"OROCHI_LICENSE_KEY\": \"${ESC_KEY}\",
      \"NVIDIA_DRIVER_CAPABILITIES\": \"all\",
      \"PORT\": \"8000\"
    }
  }
}"

printf "\n"
log "Creating endpoint '${ENDPOINT_NAME}' in namespace '${HF_NAMESPACE}'..."
log "Model: ${OROCHI_MODEL} | GPU: 1x ${OROCHI_GPU} | Region: ${OROCHI_REGION}"

CREATE_RES="$(curl -sS -w "\n%{http_code}" \
  -X POST \
  -H "Authorization: Bearer ${HF_TOKEN}" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d "${PAYLOAD}" \
  "${HF_ENDPOINTS_BASE}/${HF_NAMESPACE}")" || fail "Failed to contact Hugging Face Inference Endpoints API."

CREATE_CODE="$(printf "%s" "$CREATE_RES" | tail -n 1)"
CREATE_BODY="$(printf "%s" "$CREATE_RES" | sed '$d')"

case "$CREATE_CODE" in
  200|201|202)
    log "Endpoint accepted by Hugging Face (HTTP ${CREATE_CODE})."
    ;;
  402)
    fail "Add a payment method at https://huggingface.co/settings/billing to launch dedicated GPU endpoints."
    ;;
  *)
    ERR_MSG="$(json_get "$CREATE_BODY" "error")"
    [ -n "$ERR_MSG" ] || ERR_MSG="$(json_get "$CREATE_BODY" "message")"
    [ -n "$ERR_MSG" ] || ERR_MSG="HTTP ${CREATE_CODE}"
    fail "Hugging Face could not create endpoint: ${ERR_MSG}"
    ;;
esac

log "Provisioning GPU and starting container (this typically takes 2 to 5 minutes)..."

LAST_STATE=""
ENDPOINT_URL=""
ATTEMPT=0
MAX_ATTEMPTS=120

while [ "$ATTEMPT" -lt "$MAX_ATTEMPTS" ]; do
  ATTEMPT=$((ATTEMPT + 1))
  POLL_RES="$(curl -sS -w "\n%{http_code}" \
    -H "Authorization: Bearer ${HF_TOKEN}" \
    -H "Accept: application/json" \
    "${HF_ENDPOINTS_BASE}/${HF_NAMESPACE}/${ENDPOINT_NAME}" || true)"
  POLL_CODE="$(printf "%s" "$POLL_RES" | tail -n 1)"
  POLL_BODY="$(printf "%s" "$POLL_RES" | sed '$d')"

  if [ "$POLL_CODE" = "200" ]; then
    STATE="$(json_get "$POLL_BODY" "state")"
    URL_NOW="$(json_get "$POLL_BODY" "url")"
    if [ -n "$URL_NOW" ]; then
      ENDPOINT_URL="$URL_NOW"
    fi
    if [ -n "$STATE" ] && [ "$STATE" != "$LAST_STATE" ]; then
      LAST_STATE="$STATE"
      case "$STATE" in
        pending)      log "State: pending (allocating GPU node in ${OROCHI_REGION})" ;;
        initializing) log "State: initializing (pulling container and loading model)" ;;
        updating)     log "State: updating (starting health checks on port 8000)" ;;
        running)      log "State: running (endpoint is live and healthy)" ;;
        failed)       fail "Endpoint reported state 'failed'. Inspect logs at https://orochi.juvina.ai/console" ;;
        *)            log "State: ${STATE}" ;;
      esac
    fi
    if [ "$STATE" = "running" ] && [ -n "$ENDPOINT_URL" ]; then
      break
    fi
  fi
  sleep 5
done

printf "\n"
printf "==================================================================\n"
if [ "$LAST_STATE" = "running" ] && [ -n "$ENDPOINT_URL" ]; then
  printf "  Endpoint Live!\n"
  printf "==================================================================\n"
  printf "  Endpoint URL : %s\n" "$ENDPOINT_URL"
  printf "  OpenAI Base  : %s/v1\n" "$ENDPOINT_URL"
  printf "  Console UI   : https://orochi.juvina.ai/console\n\n"
  printf "  Quick test:\n"
  printf "  curl -sS %s/v1/chat/completions \\\n" "$ENDPOINT_URL"
  printf "    -H \"Authorization: Bearer \$HF_TOKEN\" \\\n"
  printf "    -H \"Content-Type: application/json\" \\\n"
  printf "    -d '{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello from OROCHI.\"}]}'\n"
else
  printf "  Endpoint '%s' is still provisioning (last state: %s).\n" "$ENDPOINT_NAME" "${LAST_STATE:-pending}"
  printf "==================================================================\n"
  printf "  Track live logs and test in one click at:\n"
  printf "  https://orochi.juvina.ai/console\n"
fi
printf "==================================================================\n\n"
