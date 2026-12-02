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
  --revision abb5bc51bb55a62b77e081a2328926eb616e939a \
  --local-dir data/legoreview-task

.venv/bin/hf download Lego-X/LegoReview-Traj --repo-type dataset \
  --revision c212107379a2d4b7d9eb00cd034e17e660a1bb23 \
  --local-dir data/legoreview-traj

.venv/bin/hf download Lego-X/LegoReview-Bench --repo-type dataset \
  --revision b8cc5924d9da851e9f2975515cd452d062f3058d \
  --local-dir data/legoreview-bench

.venv/bin/hf download Lego-X/LegoReview-35B-A3B \
  --revision 958cdba43a29f7c12b8a30d3ed09dc66819bbfbe \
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
includes source bundles and `protocol/instruction.md` to restore each task. See the [schema](https://huggingface.co/datasets/Lego-X/LegoReview-Bench/blob/b8cc5924d9da851e9f2975515cd452d062f3058d/SCHEMA.md)
and [evaluation guide](evaluation.md) for details.
