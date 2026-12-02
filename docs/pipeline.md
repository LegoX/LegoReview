# Construct review tasks from PR histories

This workflow collects PR histories, curates reference findings, and reconstructs
the code snapshots used as review tasks. Complete [installation](installation.md)
before running these commands from the repository root.
For teacher rollouts from the published Tasks dataset, use the
[trajectory guide](trajectories.md).

## 1. Collect and filter PR histories

Set `GITHUB_TOKEN` in the environment. Collect a small pool, filter it, and
prepare the context and commit indexes:

```bash
.venv/bin/lego-review mine --bot 'coderabbitai[bot]' --since 2025-01-01 --until 2025-12-31 \
  --limit 100 --output outputs/example/mined.jsonl
.venv/bin/lego-review-pr-filter run --input outputs/example/mined.jsonl \
  --policy-version pr_episode_instance_filter.complete-evidence-quorum --output outputs/example/filter
.venv/bin/lego-review-pr-filter verify --output outputs/example/filter
.venv/bin/python scripts/pipeline/prepare_pool.py \
  --filter-dir outputs/example/filter --output-dir outputs/example/bound-pool
```

The outputs are the selected PRs in `filter/accepted.jsonl` and the handoff,
context, and commit indexes in `bound-pool/`.

## 2. Gather code and post-merge evidence

The collectors accept a UTF-8 token file with one raw GitHub token per line.
Use a file outside the repository with permissions set to `600`.

```bash
.venv/bin/python scripts/pipeline/enrich_pr_review_context.py \
  --input outputs/example/filter/accepted.jsonl \
  --handoff outputs/example/bound-pool/handoff.json \
  --output-dir outputs/example/review-context --token-file /path/to/github-tokens
.venv/bin/python scripts/pipeline/enrich_pr_commit_patches.py \
  --input outputs/example/filter/accepted.jsonl \
  --handoff outputs/example/bound-pool/handoff.json \
  --output-dir outputs/example/commit-patches --token-file /path/to/github-tokens
```

These collectors store review context and commit patches in resumable SQLite
sidecars. For clean candidates, also collect post-merge callbacks and reverts:

```bash
.venv/bin/python scripts/pipeline/enrich_post_merge_issue_callbacks.py \
  --input outputs/example/filter/accepted.jsonl --output outputs/example/clean-pool.jsonl \
  --decisions outputs/example/filter/decisions.jsonl --routes clean_quorum,both \
  --token-file /path/to/github-tokens --horizon-days 180
```

Collection coverage is recorded separately from the observed events, including
when the 180-day horizon is incomplete.

## 3. Build classifier tasks and verify their output

Build the defect corpus and classifier tasks:

```bash
.venv/bin/python scripts/pipeline/prepare_classifier_corpus.py \
  --pool outputs/example/filter/accepted.jsonl \
  --decisions outputs/example/filter/decisions.jsonl \
  --handoff outputs/example/bound-pool/handoff.json \
  --review-context outputs/example/review-context \
  --commit-patches outputs/example/commit-patches \
  --route defect --output-dir outputs/example/defect-corpus
.venv/bin/python scripts/pipeline/build_classifier_tasks.py \
  --corpus outputs/example/defect-corpus --output-dir outputs/example/classifier-tasks
```

Build the [classifier image](installation.md#classifier-runtime), then set
`LLM_BASE_URL` to a container-reachable API root and `LLM_API_KEY` in the environment.
For an OpenAI-compatible API, use an `openai/` prefix on the served model alias:

```bash
# For an OpenAI-compatible endpoint, prefix the served alias with openai/.
export LLM_MODEL=openai/YOUR_SERVED_CLASSIFIER_MODEL
# Export LLM_BASE_URL and LLM_API_KEY for that endpoint in the shell.
bash scripts/pipeline/run_classifier.sh outputs/example/classifier-tasks classify-example 1
.venv/bin/python scripts/pipeline/verify_classifier_output.py \
  --job outputs/classifier-jobs/classify-example --corpus outputs/example/defect-corpus \
  --output outputs/example/verified.jsonl
.venv/bin/python scripts/pipeline/bind_defect_snapshots.py \
  --verified outputs/example/verified.jsonl --pool outputs/example/filter/accepted.jsonl \
  --corpus outputs/example/defect-corpus --output-dir outputs/example/bound-defects
```

The classifier consolidates findings and cites review decisions, quotations, and
code edits. The checker validates those citations and assigns reference labels.
Defect references bind to the first reviewed snapshot; later findings qualify
when the problem was already present there.

For clean candidates, run the clean corpus and classifier:

```bash
.venv/bin/python scripts/pipeline/prepare_classifier_corpus.py \
  --pool outputs/example/clean-pool.jsonl \
  --decisions outputs/example/filter/decisions.jsonl \
  --handoff outputs/example/bound-pool/handoff.json \
  --review-context outputs/example/review-context \
  --commit-patches outputs/example/commit-patches \
  --route clean --output-dir outputs/example/clean-corpus
.venv/bin/python scripts/pipeline/build_classifier_tasks.py \
  --corpus outputs/example/clean-corpus --output-dir outputs/example/clean-classifier-tasks
bash scripts/pipeline/run_classifier.sh outputs/example/clean-classifier-tasks classify-clean-example 1
.venv/bin/python scripts/pipeline/verify_classifier_output.py \
  --job outputs/classifier-jobs/classify-clean-example --corpus outputs/example/clean-corpus \
  --output outputs/example/verified-clean.jsonl
```

Clean tasks use the approved final head after checking how prior concerns were
handled and examining collected post-merge feedback.

## 4. Assemble complete instances

Assemble the selected defect and clean routes, then fetch their code comparisons:

```bash
.venv/bin/python scripts/pipeline/build_instance_set.py \
  --routes defect clean --teacher-eligible outputs/example/bound-defects/teacher_eligible.jsonl \
  --clean-verified outputs/example/verified-clean.jsonl \
  --clean-corpus-index outputs/example/clean-corpus/documents.jsonl \
  --context-index outputs/example/bound-pool/context.jsonl \
  --commits-index outputs/example/bound-pool/commits.jsonl \
  --output-dir outputs/example/instances-pending
.venv/bin/python scripts/pipeline/fetch_instance_patches.py \
  --instances outputs/example/instances-pending/defect.jsonl outputs/example/instances-pending/clean.jsonl \
  --store outputs/example/patches.sqlite3 --tokens /path/to/github-tokens \
  --concurrency 2
```

Build the complete instance set:

```bash
.venv/bin/python scripts/pipeline/build_instance_set.py \
  --routes defect clean --teacher-eligible outputs/example/bound-defects/teacher_eligible.jsonl \
  --clean-verified outputs/example/verified-clean.jsonl \
  --clean-corpus-index outputs/example/clean-corpus/documents.jsonl \
  --context-index outputs/example/bound-pool/context.jsonl \
  --commits-index outputs/example/bound-pool/commits.jsonl \
  --patch-store outputs/example/patches.sqlite3 --require-patch \
  --output-dir outputs/example/instances-complete
```

`base_commit` is the merge base, and each patch reconstructs its review snapshot.
For a single-route campaign, set `--routes defect` or `--routes clean` and omit
the other route's inputs. The repository exclusion list is
`configs/benchmark_repos_exclude.json`.

Package the instance set as Parquet with a local dry run:

```bash
.venv/bin/python scripts/pipeline/publish_instance_set.py \
  --instance-dir outputs/example/instances-complete --configs defect clean \
  --repo YOUR_ORG/YOUR_DATASET --private --dry-run
```

Remove `--dry-run` to upload to your specified Hugging Face repository.
For local rollouts, pass the generated `_parquet/defect.parquet` and
`_parquet/clean.parquet` to the [trajectory task builder](trajectories.md#1-build-teacher-tasks).

## Resume

Collectors resume from their SQLite checkpoints, and task builders reuse identical
inputs and outputs. Use a new output directory after changing data, instructions,
or templates. Classifier jobs use a new job name for each attempt.
