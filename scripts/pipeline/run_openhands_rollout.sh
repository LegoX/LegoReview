#!/usr/bin/env bash

set -euo pipefail

TASK_DIR="${1:?用法: $0 <task-dir> <job-name> [n-concurrent]}"
JOB_NAME="${2:?用法: $0 <task-dir> <job-name> [n-concurrent]}"
N_CONCURRENT="${3:-32}"

VERSION="${OH_SDK_VERSION:-1.33.0}"
RUNTIME_IMAGE="${OH_RUNTIME_IMAGE:-jierun/c-oh-sdk-${VERSION}:v0.1}"
LITELLM_PORT="${OH_LITELLM_PORT:-4002}"

MODEL="${OH_MODEL:-openai/${CR_DS_MODEL:-deepseek-v4-flash-0731}}"
MAX_ITERATIONS="${OH_MAX_ITERATIONS:-200}"
TEMPERATURE="${OH_TEMPERATURE:-1.0}"
REASONING_EFFORT="${OH_REASONING_EFFORT:-max}"
SEND_REASONING="${OH_SEND_REASONING_MODELS:-deepseek}"
AGENT_TIMEOUT_MULT="${OH_AGENT_TIMEOUT_MULT:-2}"
AGENT_SETUP_TIMEOUT_MULT="${OH_AGENT_SETUP_TIMEOUT_MULT:-3.0}"
ENV_BUILD_TIMEOUT_MULT="${OH_ENV_BUILD_TIMEOUT_MULT:-3.0}"

AGENT_IMPORT_PATH="harbor.agents.custom.openhands_sdk:CustomOpenHandsSDK"
IMAGE_SUBPATH="${OH_RUNTIME_IMAGE_SUBPATH:-opt/custom-agent-runtime/oh-sdk}"
CONTAINER_RUNTIME_ROOT="${OH_CONTAINER_RUNTIME_ROOT:-/opt/oh-sdk}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
JOBS_DIR="${JOBS_DIR:-$ROOT/outputs/rollout-jobs}"

pick_llm_host() {
  if [ -n "${OH_LLM_HOST:-}" ]; then
    printf '%s\n' "$OH_LLM_HOST"
    return
  fi
  if [[ "$(uname)" == "Darwin" ]]; then
    printf '%s\n' "host.docker.internal"
    return
  fi
  local docker0
  docker0="$(ip -4 -o addr show docker0 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)"
  if [ -n "$docker0" ]; then
    printf '%s\n' "$docker0"
    return
  fi
  hostname -I | awk '{print $1}'
}
HOST_IP="$(pick_llm_host)"
LLM_BASE_URL="http://${HOST_IP}:${LITELLM_PORT}/v1"
LLM_API_KEY="${OH_LLM_API_KEY:-dummy-key-codereview}"

MOUNTS_JSON="$(
  RUNTIME_SOURCE_IMAGE="${RUNTIME_IMAGE}" \
  RUNTIME_IMAGE_SUBPATH="${IMAGE_SUBPATH}" \
  CONTAINER_RUNTIME_ROOT="${CONTAINER_RUNTIME_ROOT}" \
  python3 -c 'import json, os
mounts = [{
  "type": "image",
  "source": os.environ["RUNTIME_SOURCE_IMAGE"],
  "target": os.environ["CONTAINER_RUNTIME_ROOT"],
  "read_only": True,
  "image": {"subpath": os.environ["RUNTIME_IMAGE_SUBPATH"].lstrip("/")},
}]
print(json.dumps(mounts))'
)"

[ -d "$TASK_DIR" ] || { echo "✗ task-dir 不存在: $TASK_DIR" >&2; exit 1; }
N=$(find "$TASK_DIR" -mindepth 1 -maxdepth 1 | wc -l)

_probe_ok=0
for _ in 1 2 3 4 5; do
  if curl -sf "http://127.0.0.1:${LITELLM_PORT}/v1/models" \
      -H "Authorization: Bearer ${LLM_API_KEY}" >/dev/null; then
    _probe_ok=1
    break
  fi
  sleep 2
done
if [ "$_probe_ok" -ne 1 ]; then
  echo "✗ LiteLLM 未响应 (port ${LITELLM_PORT})" >&2
  exit 1
fi

_PROBE_BODY="$(cat <<EOF
{
  "model": "${CR_DS_MODEL:-deepseek-v4-flash-0731}",
  "stream": false,
  "temperature": 1,
  "max_tokens": 128,
  "thinking": {"type": "enabled"},
  "reasoning_effort": "${REASONING_EFFORT}",
  "messages": [{"role": "user", "content": "Call execute_bash with command=echo hi"}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "execute_bash",
      "description": "run a command",
      "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"]
      }
    }
  }]
}
EOF
)"
_PROBE_OUT="$(mktemp)"
_think_ok=0
_last_probe=""
for _ in 1 2 3 4 5; do
  if ! curl -sS --max-time 90 "http://127.0.0.1:${LITELLM_PORT}/v1/chat/completions" \
      -H "Authorization: Bearer ${LLM_API_KEY}" \
      -H "Content-Type: application/json" \
      -d "$_PROBE_BODY" >"$_PROBE_OUT"; then
    _last_probe="http"
    sleep 2
    continue
  fi
  if python3 - "$_PROBE_OUT" <<'PY'
import json, sys
from pathlib import Path
raw = Path(sys.argv[1]).read_text()
try:
    data = json.loads(raw)
except json.JSONDecodeError:
    print("not json", file=sys.stderr)
    sys.exit(1)
msg = ((data.get("choices") or [{}])[0].get("message") or {})
rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
if not isinstance(rc, str):
    rc = ""
tools = msg.get("tool_calls") or []
if not rc.strip() or not tools:
    print(
        f"reasoning_len={len(rc.strip())} tool_calls={len(tools) if isinstance(tools, list) else 0}",
        file=sys.stderr,
    )
    sys.exit(1)
PY
  then
    _think_ok=1
    break
  fi
  _last_probe="empty_reasoning"
  sleep 2
done
if [ "$_think_ok" -ne 1 ]; then
  if [ "$_last_probe" = "http" ]; then
    echo "✗ LiteLLM thinking 探活 HTTP 失败 (port ${LITELLM_PORT})" >&2
  else
    echo "✗ LiteLLM thinking 探活失败: 需要 tool_calls + 非空 reasoning_content (port ${LITELLM_PORT})" >&2
  fi
  rm -f "$_PROBE_OUT"
  exit 1
fi
rm -f "$_PROBE_OUT"

echo "=== Teacher rollout (OpenHands ${VERSION} + LiteLLM) ===" >&2
echo "  task-dir:       $TASK_DIR ($N tasks)" >&2
echo "  job-name:       $JOB_NAME" >&2
echo "  n-concurrent:   $N_CONCURRENT" >&2
echo "  runtime:        $RUNTIME_IMAGE" >&2
echo "  LLM_BASE_URL:   $LLM_BASE_URL" >&2
echo "  model:          $MODEL @ LiteLLM:${LITELLM_PORT} → ${CR_DS_BASE_URL:-<CR_DS_BASE_URL>}" >&2
echo "  max_iterations: $MAX_ITERATIONS" >&2
echo "  agent超时:      ${AGENT_TIMEOUT_MULT}x" >&2
echo "  reasoning:      effort=${REASONING_EFFORT} replay=${SEND_REASONING}" >&2
echo "  jobs-dir:       $JOBS_DIR" >&2
echo >&2

export CR_EXTRA_HARBOR_ARGS="--environment-build-timeout-multiplier ${ENV_BUILD_TIMEOUT_MULT}"

if [ -n "${OH_EXTRA_BODY_JSON:-}" ]; then
  EXTRA_BODY_JSON="$OH_EXTRA_BODY_JSON"
else
  # 不要写成 ${VAR:-{...}}：默认值里的 }} 会提前闭合参数展开，多出来的花括号
  # 被当字面量拼在 JSON 尾部，发出去就是坏 JSON。
  EXTRA_BODY_JSON="{\"reasoning_effort\":\"${REASONING_EFFORT}\",\"thinking\":{\"type\":\"enabled\"}}"
fi

harbor job start \
  --path "$TASK_DIR" \
  --job-name "$JOB_NAME" \
  --jobs-dir "$JOBS_DIR" \
  --agent-import-path "$AGENT_IMPORT_PATH" \
  --model "$MODEL" \
  --mounts-json "$MOUNTS_JSON" \
  --ak "version=${VERSION}" \
  --ak "temperature=${TEMPERATURE}" \
  --ak "reasoning_effort=${REASONING_EFFORT}" \
  --ak "send_reasoning_content_models=${SEND_REASONING}" \
  --ak "max_iterations=${MAX_ITERATIONS}" \
  --ae "LLM_BASE_URL=${LLM_BASE_URL}" \
  --ae "LLM_API_KEY=${LLM_API_KEY}" \
  --ae "LITELLM_EXTRA_BODY=${EXTRA_BODY_JSON}" \
  --ae "CUSTOM_AGENT_RUNTIME_ROOT=${CONTAINER_RUNTIME_ROOT}" \
  --ae "CUSTOM_AGENT_PYTHON=${CONTAINER_RUNTIME_ROOT}/bin/python" \
  --n-concurrent "$N_CONCURRENT" \
  --agent-setup-timeout-multiplier "$AGENT_SETUP_TIMEOUT_MULT" \
  --agent-timeout-multiplier "$AGENT_TIMEOUT_MULT" \
  ${CR_EXTRA_HARBOR_ARGS:-} \
  --yes
