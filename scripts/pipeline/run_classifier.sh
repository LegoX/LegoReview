#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  echo "Usage: $0 TASKS_DIR JOB_NAME [CONCURRENCY]"
  echo 'TASKS_DIR accepts the classifier builder output root or its tasks/ directory.'
  echo 'Requires LLM_MODEL, LLM_BASE_URL, and LLM_API_KEY in the environment.'
  echo 'Use LLM_MODEL=openai/<served-model> for an OpenAI-compatible API endpoint.'
  echo 'Completed containers are removed; the shared classifier image is retained.'
  exit 0
fi
if [ "$#" -lt 2 ]; then
  echo "Usage: $0 TASKS_DIR JOB_NAME [CONCURRENCY]" >&2; exit 2
fi
: "${LLM_MODEL:?Set LLM_MODEL to a LiteLLM-qualified name, e.g. openai/your-served-model}"
: "${LLM_BASE_URL:?Set a container-reachable LLM_BASE_URL}"
: "${LLM_API_KEY:?Set LLM_API_KEY}"
# The pinned adapter reads this directly from its process environment. Keep the
# value out of CLI arguments and the serialized AgentConfig.env mapping.
export LLM_API_KEY
TASKS_DIR="$1"
if [ -f "$TASKS_DIR/manifest.json" ] && [ -d "$TASKS_DIR/tasks" ]; then
  TASKS_DIR="$TASKS_DIR/tasks"
fi
if [ ! -d "$TASKS_DIR" ]; then
  echo "Classifier task directory does not exist: $TASKS_DIR" >&2
  exit 2
fi
TASKS_DIR="$(cd "$TASKS_DIR" && pwd)"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PATH="$ROOT/.external/harbor/.venv/bin:$PATH"
exec harbor job start --path "$TASKS_DIR" --job-name "$2" \
  --jobs-dir "${JOBS_DIR:-$ROOT/outputs/classifier-jobs}" \
  --no-delete \
  --agent-import-path harbor.agents.custom.openhands_sdk:CustomOpenHandsSDK \
  --model "$LLM_MODEL" --ak version=1.33.0 \
  --ae "LLM_BASE_URL=$LLM_BASE_URL" \
  --ae "LLM_MODEL=$LLM_MODEL" --ae "LLM_REASONING_EFFORT=${LLM_REASONING_EFFORT:-max}" \
  --ae CUSTOM_AGENT_RUNTIME_ROOT=/opt/classifier \
  --ae CUSTOM_AGENT_PYTHON=/opt/classifier/bin/python \
  --ae CUSTOM_AGENT_RUNTIME_ENTRYPOINT=/opt/classifier/runtime/run_classifier.py \
  --n-concurrent "${3:-1}" --yes
