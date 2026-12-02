#!/usr/bin/env bash
# Serve a reviewer with the evaluation context, parsers and sampling settings.
# Usage: serve_ckpt.sh <model-path> <served-name> <port> <gpu-list>
set -euo pipefail
DEPLOY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$DEPLOY_DIR/.venv/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
MODEL_PATH=${1:?model path}; SERVED=${2:?served name}; PORT=${3:?port}; GPUS=${4:?gpu list}
export CUDA_VISIBLE_DEVICES="$GPUS"
unset VLLM_PORT
NGPU=$(awk -F, '{print NF}' <<<"$GPUS")
# TP2 x DP2 on four GPUs; fall back to plain TP on any other count.
if (( NGPU % 2 == 0 && NGPU >= 4 )); then TP=2; DP=$(( NGPU / 2 )); else TP=$NGPU; DP=1; fi
[[ -d "$MODEL_PATH" ]] || { echo "Error: no such checkpoint dir: $MODEL_PATH" >&2; exit 1; }
version_output="$(vllm --version)"; version="${version_output##*$'\n'}"; version="${version%$'\r'}"
if [[ "$version" != "0.27.1" ]]; then echo "Error: vllm --version must be 0.27.1; got: $version_output" >&2; exit 1; fi
[[ "$SERVED" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || { echo "Error: invalid served name" >&2; exit 1; }
CHAT_TEMPLATE=$(python "$DEPLOY_DIR/snapshot_chat_template.py" \
    --source "$MODEL_PATH/chat_template.jinja" \
    --output "$DEPLOY_DIR/chat_templates/checkpoint-default/$SERVED.jinja" \
    --model "$SERVED")
exec vllm serve "$MODEL_PATH" \
    --reasoning-parser qwen3 \
    --max-model-len 524288 \
    --max-num-batched-tokens 16384 \
    --hf-overrides '{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}' \
    --host 0.0.0.0 --port "$PORT" \
    --served-model-name "$SERVED" \
    --tensor-parallel-size "$TP" --data-parallel-size "$DP" \
    --max-num-seqs 24 \
    --enable-prefix-caching \
    --generation-config vllm \
    --gpu-memory-utilization 0.88 \
    --dtype bfloat16 \
    --trust-remote-code \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --language-model-only
