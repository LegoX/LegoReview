# Generate review trajectories

Start with [installation](installation.md) and download the pinned
[Tasks dataset](data.md#download). This example runs one defect and one clean
task, then converts and verifies their teacher trajectories.
Run all commands from the repository root.

## 1. Build teacher tasks

```bash
.venv/bin/python scripts/pipeline/prepare_rollout_hf_tasks.py \
  --input-parquet data/legoreview-task/data/defect/*.parquet \
  --shards 1 --output-root outputs/example/teacher-tasks --limit 1 --workers 1
.venv/bin/python scripts/pipeline/prepare_rollout_hf_tasks.py \
  --input-parquet data/legoreview-task/data/clean/*.parquet \
  --shards 2 --output-root outputs/example/teacher-tasks --limit 1 --workers 1
.venv/bin/python scripts/pipeline/prepare_rollout_reference_inputs.py \
  --input-parquet data/legoreview-task/data/defect/*.parquet data/legoreview-task/data/clean/*.parquet \
  --task-index outputs/example/teacher-tasks/shard1.jsonl outputs/example/teacher-tasks/shard2.jsonl \
  --source-repo Lego-X/LegoReview-Task \
  --source-revision abb5bc51bb55a62b77e081a2328926eb616e939a \
  --output-dir outputs/example/reference-inputs
.venv/bin/python scripts/pipeline/prepare_rollout_staging.py \
  --tasks-root outputs/example/teacher-tasks --shard 1 \
  --staging /tmp/lego-review-defect-example
.venv/bin/python scripts/pipeline/prepare_rollout_staging.py \
  --tasks-root outputs/example/teacher-tasks --shard 2 \
  --staging /tmp/lego-review-clean-example
```

The task indexes select the exact instances used by reference preparation.
Keep `reference-inputs/` on the host, outside the teacher tasks and staging
directories. Each teacher sees the code snapshot and PR description.

For locally constructed instances, replace the input Parquet paths with
`outputs/example/instances-complete/_parquet/defect.parquet` and
`_parquet/clean.parquet` from the [construction guide](pipeline.md).
Supply your dataset's repository and revision when preparing its references.

## 2. Run the teacher

Start the [teacher proxy](installation.md#model-proxy), then configure its model
and the host address reachable from task containers:

```bash
export CR_DS_MODEL=YOUR_TEACHER_MODEL
export OH_LITELLM_PORT=4002
export OH_LLM_HOST=YOUR_CONTAINER_REACHABLE_HOST
export OH_EXTRA_BODY_JSON='{"reasoning_effort":"max","chat_template_kwargs":{"clear_thinking":false}}'
export OH_SEND_REASONING_MODELS=YOUR_TEACHER_MODEL
bash scripts/pipeline/run_rollout.sh /tmp/lego-review-defect-example rollout-defect-example 1
bash scripts/pipeline/run_rollout.sh /tmp/lego-review-clean-example rollout-clean-example 1
```

The example preserves the GLM teacher's reasoning history. Set the model alias
and provider-specific reasoning fields for your endpoint. Keep the task and
staging directories until collection completes.

## 3. Convert and export

Merge the jobs, collect their reports, and convert the conversations:

```bash
export OH_TASK_INDEX_FILES="$PWD/outputs/example/teacher-tasks/shard1.jsonl:$PWD/outputs/example/teacher-tasks/shard2.jsonl"
.venv/bin/python scripts/pipeline/oh_max_merge_jobs.py \
  --jobs-dir outputs/rollout-jobs --out outputs/example/merged \
  --job rollout-defect-example:example --job rollout-clean-example:example --min-reviews 1
.venv/bin/python scripts/pipeline/oh_max_collect.py \
  --merged outputs/example/merged --output outputs/example/collected.jsonl \
  --reference-inputs outputs/example/reference-inputs
.venv/bin/python scripts/pipeline/oh_max_convert.py \
  --merged outputs/example/merged --out-dir outputs/example/convert
.venv/bin/python scripts/pipeline/oh_max_crafter_process.py \
  --im outputs/example/convert/im.jsonl --out-dir outputs/example/convert --allow-download
```

Export the collected trajectories as Parquet:

```bash
.venv/bin/python scripts/pipeline/oh_max_publish.py \
  --im outputs/example/convert/im.jsonl --lf outputs/example/convert/lf.jsonl \
  --traj outputs/example/collected.jsonl \
  --convert-status outputs/example/convert/convert_status.jsonl \
  --tqs-scores outputs/example/convert/tqs_scores.jsonl \
  --out-dir outputs/example/raw --teacher YOUR_TEACHER_MODEL --no-upload
```

The outputs include review reports, IM and LLaMA-Factory conversation records,
conversion status, and raw trajectory Parquet files.

## 4. Verify and select training trajectories

Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` for the judge, then run:

```bash
.venv/bin/python scripts/pipeline/gate_trajectories.py \
  --traj-dir outputs/example/raw/data --reference-inputs outputs/example/reference-inputs \
  --output-dir outputs/example/gates
.venv/bin/python scripts/pipeline/trajectory_judge.py \
  --traj-dir outputs/example/raw/data \
  --reference-inputs outputs/example/reference-inputs \
  --model YOUR_JUDGE_MODEL --workers 1 --output-dir outputs/example/judged
.venv/bin/python scripts/pipeline/admit_trajectories.py \
  --judgements outputs/example/judged/judgements.jsonl \
  --gates outputs/example/gates/gates.jsonl --output-dir outputs/example/admitted
```

Defect trajectories require format/conversion checks and a judge score of at
least 8. Major-defect reports must reject the patch; minor-defect reports may
accept or reject it. Clean trajectories use deterministic checks and must accept
the change without high-priority findings.

Selected trials are written to `defect_pass.jsonl` and `clean_pass.jsonl` under
`outputs/example/admitted/`. The raw export retains the full collected population.

## Resume

Repeat the judge command to reuse successful judgments for matching inputs.
Keep the judge output directory intact: the journal, selection receipt and
`manifest.json` bind the selected scores. `requests.jsonl` records model attempts
and usage. Use a new directory when
changing the task selection or judge settings. To apply a new admission policy,
generate new gates and admission outputs. Scores must match the report,
snapshot and reference bundle; rerunning the judge reuses identical requests.
