"""Prepare a bounded live API smoke; scores are never full benchmark results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .martian_bench.bm100 import build_tasks, golden
from .martian_bench.runners.mixed_pool import SMOKE_SCHEMA, SMOKE_SCOPE, load_pool
from .prepare import sha256, write_json


def prepare(dataset: Path, output: Path, instances: list[str] | None) -> dict:
    dataset, output = dataset.resolve(), output.resolve()
    all_goldens, _ = golden.build(dataset, "claim", "all")
    index = {entry["instance_id"]: entry for entry in all_goldens.values()}
    if len(index) != len(all_goldens) or len(index) != 75:
        raise ValueError("Smoke source must be the complete 75-task benchmark")
    automatic = instances is None
    if automatic:
        # Deterministic selection before model output; never select by score.
        defect = min(key for key, entry in index.items() if entry["golden_comments"])
        clean = min(key for key, entry in index.items() if not entry["golden_comments"])
        instances = [defect, clean]
    if not 1 <= len(instances) <= 2 or len(set(instances)) != len(instances):
        raise ValueError("Select one or two distinct smoke instance IDs")
    if set(instances) - index.keys():
        raise ValueError("Unknown smoke instance ID")
    if not any(index[key]["golden_comments"] for key in instances):
        raise ValueError("Include a defect task so semantic judging can run")
    output.mkdir(parents=True, exist_ok=False)
    ids = output / "instances.txt"
    ids.write_text("\n".join(sorted(instances)) + "\n")
    tasks = output / "tasks_review_lego_review"
    build_tasks.main(["--dataset", str(dataset), "--out-dir", str(tasks),
                      "--contract", "review", "--instances", str(ids)])
    golden.main(["--dataset", str(dataset), "--out-dir", str(output / "bm100_golden"),
                 "--rendering", "claim", "--selection", "all",
                 "--instances", str(ids)])
    gold_path = output / "bm100_golden/benchmark_data_claim_all.json"
    selected = json.loads(gold_path.read_text())
    if {v["instance_id"] for v in selected.values()} != set(instances):
        raise ValueError("Smoke task and golden identities differ")
    directory = output / "smoke_pool"
    directory.mkdir()
    rows = []
    for instance in sorted(instances):
        task = tasks / instance
        rows.append({
            "logical_job_suffix": "-bm100-s1", "instance_id": instance,
            "queue_position": len(rows) + 1, "task_path": str(task),
            "task_files_sha256": {
                str(p.relative_to(task)): sha256(p)
                for p in sorted(task.rglob("*")) if p.is_file()
            },
            "predecessor_jobs": [], "eligible_from_start": True,
        })
    pool = directory / "pool.jsonl"
    pool.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    manifest = {
        "schema_version": SMOKE_SCHEMA, "scope": SMOKE_SCOPE, "benchmarks": ["bm100"],
        "tasks": len(instances), "repeats": 1, "identities": len(instances),
        "instance_ids": sorted(instances), "repeat_ids": [1], "concurrency": 1,
        "source_population_size": 75,
        "source_snapshot": str(dataset),
        "source_parquet_sha256": sha256(dataset / "data/test.parquet"),
        "golden_path": str(gold_path), "golden_sha256": sha256(gold_path),
        "build_manifest_path": str(tasks / "build_manifest.json"),
        "build_manifest_sha256": sha256(tasks / "build_manifest.json"),
        "selection": "first defect and first clean in instance-ID order"
        if automatic else "explicit IDs",
        "sha256": {"pool.jsonl": sha256(pool)},
        "note": "Subset diagnostic only; not comparable to 75 tasks x 3 repeats.",
    }
    write_json(directory / "manifest.json", manifest)
    load_pool(directory, allow_smoke=True)
    write_json(output / "preparation.json", {
        "scope": SMOKE_SCOPE, "pool": manifest,
        "pool_manifest_sha256": sha256(directory / "manifest.json"),
    })
    print(json.dumps({"workspace": str(output), "instance_ids": sorted(instances),
                      "repeats": 1, "scope": SMOKE_SCOPE}))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Complete revision-pinned benchmark snapshot")
    parser.add_argument("--output", type=Path, required=True,
                        help="New, separate smoke workspace; must not exist")
    parser.add_argument("--instances", nargs="+",
                        help="One or two IDs; default: first defect and first clean")
    args = parser.parse_args(argv)
    prepare(args.dataset, args.output, args.instances)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
