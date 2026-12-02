<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-wordmark-dark.svg?sha=363ef85977ea">
    <img src="assets/logo-wordmark-light.svg?sha=fa72edd35780" width="360" alt="LegoReview">
  </picture>
</p>

<p align="center">Scaling Code Review Data with Verification from Pull Request Histories</p>

<p align="center"><a href="https://arxiv.org/abs/2612.00862"><img src="assets/badges/btn-paper.svg?sha=8ffcc6a9e7c9" height="28" alt="Paper"></a> <a href="https://intellegox.net"><img src="assets/badges/btn-blog.svg" height="28" alt="Blog"></a> <a href="https://huggingface.co/collections/Lego-X/legoreview-6ae3817be62c45404407dfdb"><img src="assets/badges/btn-data-models.svg" height="28" alt="Data &amp; Models"></a> <a href="https://huggingface.co/datasets/Lego-X/LegoReview-Bench"><img src="assets/badges/btn-benchmark.svg" height="28" alt="Benchmark"></a> <a href="#citation"><img src="assets/badges/btn-citation.svg" height="28" alt="Citation"></a></p>

<p align="center">
  <img src="assets/teaser.png" width="1000" alt="LegoReview overview: verification from PR histories, review data at scale, and training gains for review and coding.">
</p>

## About

**LegoReview** turns real pull-request histories into verifiable training data for repository-level code review agents.

- **PR histories provide finding-level verification.** The verifier checks teacher reviews against reference findings curated from PR discussions and code revisions, crediting recovery of supported high-priority findings and penalizing opposed ones.
- **Review data at scale.** From 556k merged PRs, LegoReview constructs 168k review tasks across eight languages and 60k verified trajectories for reviewer training.
- **Review capability scales with verified data.** Increasing training data from 1k to 60k verified trajectories raises LegoReview-Bench F1 from 43.1 to 56.1.
- **Verifying findings improves training beyond checking decisions.** At 8k training trajectories, finding-level verification reaches 49.7 F1 on LegoReview-Bench, compared with 46.5 for decision-level verification.
- **Clean examples reduce false alarms.** At the 1k training scale, replacing 20% of defect trajectories with clean ones raises Clean Rate from 75.8% to 90.9% while maintaining defect detection.

## Resources

| Resource | Contents | Use it to |
| --- | --- | --- |
| [LegoReview-Task](https://huggingface.co/datasets/Lego-X/LegoReview-Task) | 167,960 review tasks, with code snapshots, PR context, and references | Generate reviews with your own teacher |
| [LegoReview-Traj](https://huggingface.co/datasets/Lego-X/LegoReview-Traj) | 154,412 trajectories, including 59,338 verified trajectories | Study review behavior and train reviewers |
| [LegoReview-35B-A3B](https://huggingface.co/Lego-X/LegoReview-35B-A3B) | Reviewer fine-tuned on verified code-review trajectories | Serve a reviewer locally |
| [LegoReview-Bench](https://huggingface.co/datasets/Lego-X/LegoReview-Bench) | 75 review tasks, including 11 clean tasks, with 430 reference defects | Evaluate finding precision and recall |

See the [data guide](docs/data.md) for formats and downloads.

## Quick start

### Install

Start with Git, [uv](https://docs.astral.sh/uv/), and Python 3.12:

```bash
git clone https://github.com/LegoX/LegoReview.git
cd LegoReview
UV_PROJECT_ENVIRONMENT=.venv uv sync --locked --python 3.12
```

This installs the core data tools into `.venv`. For live agent runs, follow the [installation guide](docs/installation.md) to set up Linux, Docker Engine and Compose, Harbor, and the model proxy. The guide also covers trajectory conversion dependencies and offline checks.

### Explore a review task

Download the task dataset:

```bash
.venv/bin/hf download Lego-X/LegoReview-Task --repo-type dataset \
  --revision 6afe3c0d881b3e8ef369264c98e0d9b283e7ce96 \
  --local-dir data/legoreview-task
```

Inspect a review task:

```python
# Run with .venv/bin/python from the repository root.
from pathlib import Path

import pyarrow.parquet as pq

shard = sorted(Path("data/legoreview-task/data/defect").glob("*.parquet"))[0]
batch = next(pq.ParquetFile(shard).iter_batches(batch_size=1))
task = batch.to_pylist()[0]

print("Task:", task["instance_id"])
print("Repository:", task["repo"])
print("Merge base:", task["base_commit"])
print("Review snapshot:", task["review_commit"])
print(task["patch"])
```

### Generate review trajectories

After the runtime setup in the [installation guide](docs/installation.md), build one defect task from the downloaded data:

```bash
.venv/bin/python scripts/pipeline/prepare_rollout_hf_tasks.py \
  --input-parquet data/legoreview-task/data/defect/*.parquet \
  --shards 1 --output-root outputs/example/teacher-tasks --limit 1 --workers 1
```

Continue with [the two-task rollout recipe](docs/trajectories.md#1-build-teacher-tasks) to run a teacher, verify its reviews, and export training trajectories.

### Evaluate a reviewer

The [evaluation guide](docs/evaluation.md) supports an OpenAI-compatible API or a locally served checkpoint. After installing its runtime dependencies, download the benchmark and prepare a two-task example:

```bash
.venv/bin/hf download Lego-X/LegoReview-Bench --repo-type dataset \
  --revision 131944ee4b53d0728d2257351baa54d5d972675c \
  --local-dir data/legoreview-bench

.venv/bin/python -m benchmark_eval.smoke \
  --dataset data/legoreview-bench --output outputs/eval-smoke
```

This prepares one defect and one clean task. Follow [the live API example](docs/evaluation.md#quick-evaluation-two-tasks) to run and score a reviewer.

For a full evaluation, use [all 75 tasks with three repetitions](docs/evaluation.md#prepare-the-full-benchmark).

## How the data is built

<p align="center">
  <img src="assets/pipeline.png" width="1000" alt="Fig. 2: LegoReview pipeline for task construction, reference curation, teacher rollout, and verification.">
</p>

1. **Reconstruct the review task.** Collect and filter PR histories, then restore the first reviewed snapshot for defect tasks or the approved final head for clean tasks. Apply the PR diff to its merge base.
2. **Curate reference findings.** Consolidate concerns, assign priorities, and cite the discussion and code evidence behind `supported`, `opposed`, or `uncertain` labels. A deterministic checker validates the citations.
3. **Generate independent reviews.** Run a teacher against the task's code and PR description, recording its repository exploration, reasoning, tool interactions, and final report.
4. **Verify and export trajectories.** Check snapshot alignment and report structure, evaluate defect findings against the references, and apply the separate clean-task rule before exporting training data.

To construct a new dataset from PR histories, start at [pipeline step 1](docs/pipeline.md#1-collect-and-filter-pr-histories). To generate trajectories from the provided Tasks dataset, use the [trajectory guide](docs/trajectories.md).

## Repository layout

```text
src/lego_review/       GitHub collection, PR filtering, and evidence contracts
scripts/pipeline/      Reference curation, task construction, and trajectory processing
instructions/          Reference curation instructions
templates/             Teacher task environments and review instructions
harbor/                Classifier runtime and rollout proxy callbacks
benchmark_eval/        LegoReview-Bench preparation, execution, and scoring
docs/                  Installation, data, pipeline, and evaluation guides
tests/                 Unit and integration tests
```

See [the script map](scripts/README.md) for individual entry points.

## Citation

If you use LegoReview, please cite [LegoReview](https://arxiv.org/abs/2612.00862) and [SWE-Review](https://arxiv.org/abs/2607.06065):

```bibtex
@misc{wang2026legoreviewscalingcodereview,
  title={LegoReview: Scaling Code Review Data with Verification from Pull Request Histories},
  author={Ruoyu Wang and Jierun Chen and Yuxin Jiang and Chaofan Tao and Shaowei Wang and Sidi Yang and Conghao Xiong and Yiming Du and Tiezheng Yu and Kim-Hui Yap and Lifeng Shang and Xiao-Hui Li and Haoli Bai},
  year={2026},
  eprint={2612.00862},
  archivePrefix={arXiv},
  primaryClass={cs.SE},
  url={https://arxiv.org/abs/2612.00862},
}

@misc{wang2026swereview,
  title = {SWE-Review: Closing the Loop on Issue Resolution with Agentic Code Review},
  author = {Ruoyu Wang and Jierun Chen and Shaowei Wang and Chaofan Tao and Sidi Yang and Yuxin Jiang and Kim-Hui Yap and Lifeng Shang and Xiaohui Li and Haoli Bai},
  year = {2026},
  eprint = {2607.06065},
  archivePrefix = {arXiv},
  primaryClass = {cs.SE},
  url = {https://arxiv.org/abs/2607.06065}
}
```

## Acknowledgements

Built with [SWE-Review](https://github.com/LegoX/SWE-Review), [OpenHands](https://github.com/OpenHands/OpenHands),
[Harbor](https://github.com/LegoX/harbor), [LegoFlow](https://github.com/LegoX/LegoFlow),
and [Martian Code Review Benchmark](https://github.com/withmartian/code-review-benchmark).

## License

[Apache-2.0](LICENSE).
