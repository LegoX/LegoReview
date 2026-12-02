# Datasets and model

The [LegoReview Collection](https://huggingface.co/collections/Lego-X/legoreview-6ae3817be62c45404407dfdb)
contains the tasks, trajectories, benchmark, and reviewer model.

| Resource | Contents |
| --- | --- |
| [LegoReview-Task](https://huggingface.co/datasets/Lego-X/LegoReview-Task) | 167,960 tasks, with `defect` and `clean` splits |
| [LegoReview-Traj](https://huggingface.co/datasets/Lego-X/LegoReview-Traj) | 154,412 trajectories, including 59,338 verified trajectories |
| [LegoReview-Bench](https://huggingface.co/datasets/Lego-X/LegoReview-Bench) | 75 review tasks, including 11 clean tasks, with 430 reference defects |
| [LegoReview-35B-A3B](https://huggingface.co/Lego-X/LegoReview-35B-A3B) | Reviewer fine-tuned on verified code-review trajectories |

## Download

The commands below use the fixed revisions in [configs/artifacts.json](../configs/artifacts.json).
Download the resources needed for your workflow:

```bash
.venv/bin/hf download Lego-X/LegoReview-Task --repo-type dataset \
  --revision 6afe3c0d881b3e8ef369264c98e0d9b283e7ce96 \
  --local-dir data/legoreview-task

.venv/bin/hf download Lego-X/LegoReview-Traj --repo-type dataset \
  --revision 3cfe949804445e15f40946407e17ca386c27020a \
  --local-dir data/legoreview-traj

.venv/bin/hf download Lego-X/LegoReview-Bench --repo-type dataset \
  --revision 131944ee4b53d0728d2257351baa54d5d972675c \
  --local-dir data/legoreview-bench

.venv/bin/hf download Lego-X/LegoReview-35B-A3B \
  --revision 3049fcd75136b3e2e23cd54243fc148fcd7f689f \
  --local-dir models/legoreview-35b-a3b
```

The model download is 70.2 GB. Its inference files are at the repository root.

## Review tasks

Each task contains PR context, a merge base, a review snapshot, the patch, and
reference findings. The labels `supported`, `opposed`, and `uncertain` describe
how a finding was handled in the PR history.

See [task construction](pipeline.md) to curate new tasks, or
[trajectory generation](trajectories.md) to use the published tasks directly.

## Review trajectories

The `trainable` and `non_trainable` configurations each have `defect` and `clean`
splits. They contain teacher interactions, review reports, and verification outcomes.
Use `trainable` for reviewer training (59,338 trajectories).

## Benchmark

The `default` configuration has one `test` split in `data/test.parquet`. Each
of its 75 rows pairs a review task with its reference findings. The download
includes source bundles and `protocol/instruction.md` to restore each task. See the [schema](https://huggingface.co/datasets/Lego-X/LegoReview-Bench/blob/131944ee4b53d0728d2257351baa54d5d972675c/SCHEMA.md)
and [evaluation guide](evaluation.md) for details.
