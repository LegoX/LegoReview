#!/usr/bin/env bash
# Explicit configuration wrapper for the production OpenHands launcher.
set -euo pipefail
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  echo "Usage: $0 TASKS_DIR JOB_NAME [CONCURRENCY]"
  echo 'Requires CR_DS_MODEL, OH_LITELLM_PORT, OH_LLM_HOST, and OH_EXTRA_BODY_JSON.'
  exit 0
fi
if [ "$#" -lt 2 ]; then
  echo "Usage: $0 TASKS_DIR JOB_NAME [CONCURRENCY]" >&2; exit 2
fi
: "${CR_DS_MODEL:?Set CR_DS_MODEL to the teacher model name}"
: "${OH_LITELLM_PORT:?Set OH_LITELLM_PORT to the running proxy port}"
: "${OH_LLM_HOST:?Set OH_LLM_HOST to a container-reachable proxy host}"
: "${OH_EXTRA_BODY_JSON:?Set OH_EXTRA_BODY_JSON to the teacher reasoning options (JSON)}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PATH="$ROOT/.external/harbor/.venv/bin:$PATH"
export OH_RUNTIME_IMAGE="${OH_RUNTIME_IMAGE:-jierun/c-oh-sdk-1.33.0@sha256:6e40b2e6e6df8b497759edb284ec5f1ad64941ff85b9f147184354b962b35a8d}"
export JOBS_DIR="${JOBS_DIR:-$ROOT/outputs/rollout-jobs}"
exec bash "$ROOT/scripts/pipeline/run_openhands_rollout.sh" "$@"
