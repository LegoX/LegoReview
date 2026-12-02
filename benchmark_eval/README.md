# LegoReview-Bench evaluation

The [evaluation guide](../docs/evaluation.md) covers dataset preparation,
API and local reviewers, scoring, and resuming runs.

```bash
.venv/bin/python -m benchmark_eval.prepare \
  --dataset data/legoreview-bench --output outputs/eval
```

The evaluator reports finding-level precision, recall, F1, and Clean Rate over
75 tasks and three repetitions. The published benchmark uses the internal key
`bm100` in commands and result filenames.
