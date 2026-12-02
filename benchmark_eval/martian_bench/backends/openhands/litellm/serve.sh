#!/usr/bin/env bash
# Start the OpenHands-only LiteLLM Chat Completions proxy.
set -euo pipefail

PROFILE="${1:-local-vllm}"
PORT="${2:-4002}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
CONFIG_DIR="$ROOT/benchmark_eval/martian_bench/backends/openhands/litellm/configs"
HARBOR_SERVE="$ROOT/harbor/scripts/serve_llm"

case "$PROFILE" in
  local-vllm|local_vllm)
    CONFIG="$CONFIG_DIR/local_vllm.yaml"
    : "${OH_UPSTREAM_MODEL:?local-vllm requires OH_UPSTREAM_MODEL (for example openai/Lego-X/checkpoint)}"
    export OH_UPSTREAM_BASE_URL="${OH_UPSTREAM_BASE_URL:-http://127.0.0.1:8000/v1}"
    export OH_UPSTREAM_API_KEY="${OH_UPSTREAM_API_KEY:-unused}"
    ;;
  *)
    echo "serve_litellm: profile must be local-vllm (got $PROFILE)" >&2
    exit 2
    ;;
esac

[[ -f "$CONFIG" ]] || { echo "missing config: $CONFIG" >&2; exit 2; }
[[ -f "$HARBOR_SERVE/trajectory_logger.py" ]] || {
  echo "missing OpenHands callback: $HARBOR_SERVE/trajectory_logger.py" >&2
  exit 2
}
[[ -f "$HARBOR_SERVE/codereview_sanitizer.py" ]] || {
  echo "missing OpenHands callback: $HARBOR_SERVE/codereview_sanitizer.py" >&2
  exit 2
}

# LiteLLM 1.89 resolves callback modules relative to the YAML directory rather
# than PYTHONPATH. Build an ephemeral, self-contained runtime directory while
# keeping the reviewed configs and Harbor callback implementations in their
# canonical locations.
RUNTIME_DIR="$(mktemp -d /tmp/martian-openhands-litellm.XXXXXX)"
cleanup_runtime() {
  rm -f \
    "$RUNTIME_DIR/config.yaml" \
    "$RUNTIME_DIR/trajectory_logger.py" \
    "$RUNTIME_DIR/local_dp_router.py" \
    "$RUNTIME_DIR/codereview_sanitizer.py"
  rmdir "$RUNTIME_DIR" 2>/dev/null || true
}
trap cleanup_runtime EXIT
cp "$CONFIG" "$RUNTIME_DIR/config.yaml"
ln -s "$HARBOR_SERVE/trajectory_logger.py" "$RUNTIME_DIR/trajectory_logger.py"
ln -s \
  "$HARBOR_SERVE/codereview_sanitizer.py" \
  "$RUNTIME_DIR/codereview_sanitizer.py"
if [[ -n "${LEGO_REVIEW_LOCAL_DP_DATABASE:-}" ]]; then
  [[ "$PROFILE" == local-vllm || "$PROFILE" == local_vllm ]] || exit 2
  ln -s "$CONFIG_DIR/../local_dp_router.py" "$RUNTIME_DIR/local_dp_router.py"
  # This callback only adds the vLLM rank header; the model body is unchanged.
  printf '    - "local_dp_router.local_dp_router"\n' >> "$RUNTIME_DIR/config.yaml"
fi

export LITELLM_CONFIG="$RUNTIME_DIR/config.yaml"
export LITELLM_PORT="$PORT"
export LITELLM_STICKY_ROUTING_ALIASES=""
export CR_DS_API_KEY="${CR_DS_API_KEY:-unused}"
bash "$HARBOR_SERVE/serve_litellm.sh"
