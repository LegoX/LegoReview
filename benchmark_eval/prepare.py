"""Prepare the released LegoReview-Bench snapshot for independent evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .martian_bench.bm100 import build_tasks, golden
from .martian_bench.runners.mixed_pool import load_pool


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def make_pool(tasks: Path, output: Path) -> dict:
    """Bind all 75 tasks and three repetitions, without historical job inputs."""
    task_dirs = sorted(p for p in tasks.iterdir() if (p / "task.toml").is_file())
    if len(task_dirs) != 75:
        raise ValueError(f"LegoReview-Bench requires 75 tasks, found {len(task_dirs)}")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    # Stable task order; no historical runtime estimates are silently assumed.
    for task in task_dirs:
        bound = {
            str(p.relative_to(task)): sha256(p)
            for p in sorted(task.rglob("*")) if p.is_file()
        }
        for repeat in (1, 2, 3):
            rows.append({
                "logical_job_suffix": f"-bm100-s{repeat}",
                "instance_id": task.name,
                "queue_position": len(rows) + 1,
                "task_path": str(task.resolve()),
                "task_files_sha256": bound,
                "predecessor_jobs": [],
                "eligible_from_start": True,
            })
    pool = output / "pool.jsonl"
    pool.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    manifest = {
        "schema_version": "lego-review-eval-pool",
        "benchmarks": ["bm100"],
        "tasks": 75,
        "repeats": 3,
        "identities": 225,
        "ordering": "instance-id-then-repeat; no historical duration estimates",
        "sha256": {"pool.jsonl": sha256(pool)},
    }
    write_json(output / "manifest.json", manifest)
    load_pool(output)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path,
                        help="Downloaded, revision-pinned HF snapshot")
    parser.add_argument("--output", required=True, type=Path,
                        help="New evaluation workspace (must not exist)")
    args = parser.parse_args(argv)
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    if not (dataset / "data/test.parquet").is_file():
        raise ValueError("Snapshot lacks data/test.parquet")
    if output.exists():
        raise FileExistsError("Use a new output directory; existing runs are immutable")
    output.mkdir(parents=True)
    tasks = output / "tasks_review_lego_review"
    build_tasks.main(["--dataset", str(dataset), "--out-dir", str(tasks),
                      "--contract", "review"])
    golden.main(["--dataset", str(dataset), "--out-dir", str(output / "bm100_golden"),
                 "--rendering", "claim", "--selection", "all"])
    pool = make_pool(tasks, output / "release_pool")
    gold_path = output / "bm100_golden/benchmark_data_claim_all.json"
    entries = json.loads(gold_path.read_text())
    if len(entries) != 75:
        raise ValueError("Golden must cover the full 75-instance benchmark")
    task_manifest = json.loads((tasks / "build_manifest.json").read_text())
    task_ids = {r["instance_id"] for r in task_manifest}
    if task_ids != {r["instance_id"] for r in entries.values()}:
        raise ValueError("Task and golden identities differ")
    write_json(output / "preparation.json", {
        "schema_version": "lego-review-eval-preparation",
        "source_snapshot": str(dataset),
        "source_parquet_sha256": sha256(dataset / "data/test.parquet"),
        "build_manifest_sha256": sha256(tasks / "build_manifest.json"),
        "golden_sha256": sha256(gold_path),
        "pool_manifest_sha256": sha256(output / "release_pool/manifest.json"),
        "pool": pool,
        "note": ("Source files and built task contents are hash-bound; "
                 "HF revision is supplied by the download receipt."),
    })
    print(json.dumps({"workspace": str(output), "tasks": 75, "repeats": 3}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
