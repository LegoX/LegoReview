# Scripts

| Workflow | Guide | Entry points |
| --- | --- | --- |
| Install dependencies and runtimes | [Installation](../docs/installation.md) | `setup/bootstrap_crafter.py`, `setup/bootstrap_harbor.sh` |
| Construct review tasks from PR histories | [Task construction](../docs/pipeline.md) | `pipeline/prepare_pool.py`, `prepare_classifier_corpus.py`, `build_classifier_tasks.py`, `run_classifier.sh`, `verify_classifier_output.py`, `bind_defect_snapshots.py`, `build_instance_set.py` |
| Generate and verify teacher trajectories | [Trajectories](../docs/trajectories.md) | `pipeline/prepare_rollout_hf_tasks.py`, `run_rollout.sh`, `oh_max_merge_jobs.py`, `oh_max_collect.py`, `oh_max_convert.py`, `oh_max_crafter_process.py`, `oh_max_publish.py`, `gate_trajectories.py`, `trajectory_judge.py`, `admit_trajectories.py` |
| Evaluate a reviewer | [Evaluation](../docs/evaluation.md) | `python -m benchmark_eval.prepare`, `python -m benchmark_eval.martian_bench.runners.mixed`, `python -m benchmark_eval.martian_bench.scripts.score_parallel` |

The pipeline directory also contains the GitHub evidence collectors, patch
fetching and replay tools, and helpers imported by these entry points.
`trajectory/attach_judge_to_hf.py` attaches existing judgments to a dataset.

Run tests with `.venv/bin/python -m pytest -q` and the offline integration smoke
with `.venv/bin/python tests/smoke_pipeline.py`.
