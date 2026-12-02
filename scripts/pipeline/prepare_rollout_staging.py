#!/usr/bin/env python3
"""Create local staging links for a teacher-task shard.

Select the shard explicitly and keep the staging directory on the execution
host. See docs/trajectories.md for the rollout workflow.

    python scripts/pipeline/prepare_rollout_staging.py \
        --tasks-root outputs/teacher-tasks --shard 1 \
        --staging /tmp/lego-review-defect-example
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "outputs/teacher-tasks"


def names_in_dir(path: Path) -> set[str]:
    if not path.is_dir():
        return set()
    return {p.name for p in path.iterdir() if p.is_dir() or p.is_symlink()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--tasks-root", type=Path, default=TASKS,
                    help="The task builder's --output-root")
    ap.add_argument("--staging", type=str)
    ap.add_argument("--exclude-dir", action="append", default=[])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    shard = args.shard
    staging = Path(args.staging or f"/tmp/lego-review-shard{shard}")
    tasks_root = args.tasks_root.resolve()
    jsonl = tasks_root / f"shard{shard}.jsonl"
    if not jsonl.is_file():
        raise SystemExit(f"✗ 缺 {jsonl} —— 先跑 prepare_rollout_hf_tasks.py")

    exclude: set[str] = set()
    for raw in args.exclude_dir:
        exclude |= names_in_dir(Path(raw))
    rows = []
    n_source = 0
    excluded = set()
    with jsonl.open() as f:
        for line in f:
            rec = json.loads(line)
            n_source += 1
            name = rec["task_name"]
            if name in exclude:
                excluded.add(name)
                continue
            target = Path(rec["task_dir"])
            rows.append((name, target, rec.get("instance_id", name),
                         rec.get("task_type", "")))

    if len({name for name, *_ in rows}) != len(rows):
        raise SystemExit("Duplicate task names in task index")
    if any(not target.is_dir() for _, target, *_ in rows):
        raise SystemExit("Task index contains missing task directories")

    if staging.exists() and not args.force:
        existing = names_in_dir(staging)
        want = {n for n, _, _, _ in rows}
        if existing == want and all(
            (staging / name).resolve() == target.resolve()
            for name, target, *_ in rows
        ):
            print(f"staging 已齐 {len(existing)} → {staging}", file=sys.stderr)
            return
        print(
            f"staging 已有 {len(existing)} 期望 {len(want)}, 加 --force 重建",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    missing = 0
    for name, target, _iid, _tt in rows:
        if not target.is_dir():
            missing += 1
            continue
        os.symlink(target, staging / name)
    n_links = sum(1 for p in staging.iterdir() if p.is_symlink() or p.is_dir())
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "shard": shard,
        "task_jsonl": str(jsonl),
        "task_root": str(tasks_root / f"shard{shard}"),
        "staging": str(staging),
        "n_source": n_source,
        "n_excluded": len(excluded),
        "excluded": sorted(excluded),
        "n_staged": n_links,
        "n_missing_target": missing,
        "harbor_path": str(staging),
    }
    man_path = Path(f"{staging}.manifest.json")
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if missing:
        raise SystemExit(f"✗ {missing} 条 target 目录不存在")
    if n_links != len(rows):
        raise SystemExit(f"✗ staged {n_links} != planned {len(rows)}")


if __name__ == "__main__":
    main()
