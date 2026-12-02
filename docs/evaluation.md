# Evaluate on LegoReview-Bench

Evaluate an API reviewer or a locally served checkpoint on 75 tasks with three
repetitions, then score the resulting findings. A two-task example is available
under [quick evaluation](#quick-evaluation-two-tasks).

## Install and download

Complete [installation](installation.md), including Harbor, the model proxy,
and the teacher task base image. Set the proxy environment and download the benchmark:

```bash
.venv/bin/python -m benchmark_eval.check_release
export LITELLM_BIN_DIR="$PWD/.venv-proxy/bin"
```

```bash
.venv/bin/hf download Lego-X/LegoReview-Bench --repo-type dataset \
  --revision 131944ee4b53d0728d2257351baa54d5d972675c \
  --local-dir data/legoreview-bench
```

The [data guide](data.md) lists the resources and pinned revisions.

## Prepare the full benchmark

```bash

.venv/bin/python -m benchmark_eval.prepare \
  --dataset data/legoreview-bench --output outputs/eval

export LEGO_REVIEW_STATE="$PWD/outputs/eval"
export JOBS_DIR="$PWD/outputs/eval/jobs"

.venv/bin/python -m benchmark_eval.martian_bench.scripts.prebuild_images \
  --tasks "$LEGO_REVIEW_STATE/tasks_review_lego_review"
```

This prepares task images, host-side references, and the pool for all 225
task/repetition pairs. The internal benchmark key in commands is `bm100`.

## Evaluate an API model

Set `REVIEW_BASE_URL` and `REVIEW_API_KEY` in the environment and replace
`YOUR_SERVED_MODEL` with the model alias exposed by your API:

```bash
.external/harbor/.venv/bin/python -m benchmark_eval.martian_bench.runners.mixed \
  --model YOUR_SERVED_MODEL --prefix review-api-001 \
  --api-base-url-env REVIEW_BASE_URL --api-key-env REVIEW_API_KEY \
  --benchmarks bm100 --pool "$LEGO_REVIEW_STATE/release_pool" \
  --proxy-port 4002 --jobs-dir "$JOBS_DIR"
```

API evaluation uses four active task slots. The endpoint must support streamed
chat completions, tool calls, reasoning history, and the request settings below:

| Setting | Value |
| --- | --- |
| Temperature / top-p | 1.0 / 0.95 |
| Reasoning effort | `max` |
| Maximum output tokens per call | 32,768 |
| Per-task budget | 500 iterations, 180 minutes |

For a provider that omits reasoning text, explicitly select
`--api-reasoning-text optional`. Provider-specific reasoning fields can be supplied
with `--api-extra-body FILE`.

## Evaluate a local checkpoint

Use a separate GPU environment with vLLM 0.27.1. Start the reviewer service:

```bash
bash benchmark_eval/martian_bench/scripts/serve_ckpt.sh \
  /absolute/checkpoint legoreview-model 8000 0,1,2,3
```

The four-GPU recipe uses TP2 × DP2, BF16, memory utilization 0.88, a 524,288-token
context, `qwen3_coder` tool parsing, and `qwen3` reasoning parsing. The serving
script writes a chat-template snapshot and manifest next to itself under
`chat_templates/checkpoint-default/`. Copy those generated files to the control
machine when serving on a different host.

Then launch evaluation from the control environment:

```bash
.external/harbor/.venv/bin/python -m benchmark_eval.martian_bench.runners.mixed \
  --checkpoint /absolute/checkpoint --model legoreview-model \
  --prefix review-local-001 --box local-gpu --host 127.0.0.1 \
  --upstream-port 8000 --proxy-port 4002 \
  --template-manifest benchmark_eval/martian_bench/scripts/chat_templates/checkpoint-default/legoreview-model.manifest.json \
  --benchmarks bm100 --pool "$LEGO_REVIEW_STATE/release_pool" \
  --jobs-dir "$JOBS_DIR"
```

`--host` is the service host reachable from the control machine; `--box` names
the GPU resource lock. Local evaluation uses 16 active task slots.

## Score completed runs

Set `JUDGE_BASE_URL`, `JUDGE_API_KEY`, and `JUDGE_MODEL` in the environment.
The paper uses `gpt-5.6-sol` to match generated findings to reference defects.
After inference finishes, score all three repetitions:

```bash
export JUDGE_KEY_ENV=JUDGE_API_KEY
export PREFIX=review-local-001

for repeat in 1 2 3; do
  .venv/bin/python -m benchmark_eval.martian_bench.scripts.verify_trial_weights \
    --job "$PREFIX-bm100-s$repeat" --expect legoreview-model --jobs-dir "$JOBS_DIR" || exit
  .venv/bin/python -m benchmark_eval.martian_bench.scripts.score_parallel \
    --job "$PREFIX-bm100-s$repeat" --benchmark bm100 --shards 8 || exit
done

.venv/bin/python -m benchmark_eval.martian_bench.score.clean_inclusive_micro \
  --prefix "$PREFIX" --benchmark bm100 --state "$LEGO_REVIEW_STATE" \
  --require-complete
```

For an API run, substitute its prefix and served model alias in these commands.
The pooled result is `outputs/eval/scores/<prefix>-bm100_clean_inclusive_micro_metrics.json`.
Precision, recall, and F1 pool TP, FP, and FN over tasks and repetitions,
including failed outcomes. Every finding on a clean task contributes a false
positive. Clean Rate measures valid reports without high-priority findings on
clean tasks.

## Quick evaluation (two tasks)

After installation and dataset download, set these API variables:

| Variable | Purpose |
| --- | --- |
| `REVIEW_BASE_URL`, `REVIEW_API_KEY`, `REVIEW_MODEL` | Reviewer endpoint and model alias |
| `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL` | Finding-matching judge endpoint and model alias |

Prepare one defect and one clean task, then build their images:

```bash
: "${REVIEW_BASE_URL:?Set the review API root}"
: "${REVIEW_API_KEY:?Set the review API key}"
: "${REVIEW_MODEL:?Set the served review model}"
: "${JUDGE_BASE_URL:?Set the judge API root}"
: "${JUDGE_API_KEY:?Set the judge API key}"
: "${JUDGE_MODEL:?Set the served judge model}"

.venv/bin/python -m benchmark_eval.smoke \
  --dataset data/legoreview-bench --output outputs/eval-smoke

export LEGO_REVIEW_STATE="$PWD/outputs/eval-smoke"
export JOBS_DIR="$LEGO_REVIEW_STATE/jobs"
export PREFIX=onboarding-smoke-001
export JUDGE_KEY_ENV=JUDGE_API_KEY

.venv/bin/python -m benchmark_eval.martian_bench.scripts.prebuild_images \
  --tasks "$LEGO_REVIEW_STATE/tasks_review_lego_review" --workers 1 \
  --report "$LEGO_REVIEW_STATE/prebuild.json"
```

Run the reviewer, then score the resulting findings:

```bash
.external/harbor/.venv/bin/python -m benchmark_eval.martian_bench.runners.mixed \
  --smoke --concurrency 1 --model "$REVIEW_MODEL" --prefix "$PREFIX" \
  --api-base-url-env REVIEW_BASE_URL --api-key-env REVIEW_API_KEY \
  --benchmarks bm100 --pool "$LEGO_REVIEW_STATE/smoke_pool" \
  --proxy-port 4003 --jobs-dir "$JOBS_DIR"
```

```bash
.venv/bin/python -m benchmark_eval.martian_bench.scripts.verify_trial_weights \
  --job "$PREFIX-bm100-s1" --expect "$REVIEW_MODEL" --jobs-dir "$JOBS_DIR"

.venv/bin/python -m benchmark_eval.martian_bench.scripts.score_parallel \
  --job "$PREFIX-bm100-s1" --benchmark bm100 --shards 1 \
  --smoke-pool "$LEGO_REVIEW_STATE/smoke_pool"
```

This subset uses one repetition and one active task slot, with the same per-task
budget as full evaluation. Ports 4003 and 4004 are used by the proxy and transport.
The outputs under `outputs/eval-smoke/scores/` include the collected reviews,
`*_smoke_metrics.json`, and `*_smoke_receipt.json`. The receipt's
`acceptance_passed` field records whether valid reviews and at least one semantic
judgment were produced. A review with no findings leaves semantic judging
unexercised. Subset metrics are separate from the full benchmark results.

## Resume and troubleshooting

- **Judge connection failure:** rerun the scoring command to reuse successful
  judgments for matching inputs.
- **Inference interruption:** retain the job and use an explicit `--resume-plan`
  for infrastructure failures. Model context, iteration, and time limits are
  terminal outcomes.
- **Changed dataset or evaluation setting:** use a new workspace and prefix.
- **Port conflict:** choose another `--proxy-port`; the next port is also needed
  unless `--api-stream-port` is supplied.

The evaluator reads its source and protocol locks from
`benchmark_eval/martian_bench/config/`. Its preparation output keeps references
on the host and supplies only review inputs to task containers.
