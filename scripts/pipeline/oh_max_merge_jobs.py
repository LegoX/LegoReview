#!/usr/bin/env python3
"""Merge explicitly selected Harbor jobs, retaining every trial identity.

Only trials with verifier/review.json enter this raw collection.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path


def has_review(trial: Path) -> bool:
    return (trial / "verifier" / "review.json").is_file() or (
        trial / "review.json"
    ).is_file()


def parse_job_spec(raw: str) -> tuple[str, str]:
    if ":" in raw:
        job_name, batch = raw.split(":", 1)
        return job_name.strip(), batch.strip() or job_name.strip()
    return raw.strip(), raw.strip()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--jobs-dir",
        type=Path,
        required=True,
        help="Harbor job directory",
    )
    ap.add_argument(
        "--job",
        action="append",
        required=True,
        dest="jobs",
        help="Job name or job_name:batch; repeat for each explicit input job",
    )
    ap.add_argument(
        "--min-reviews",
        type=int,
        default=0,
        help="Minimum reviews per job (default: 0)",
    )
    args = ap.parse_args()
    # Symlink targets must remain valid when both CLI paths are relative.
    out: Path = args.out.resolve()
    jobs_root: Path = args.jobs_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    index: list[dict] = []
    names_used: set[str] = set()
    per_job: dict[str, int] = {}
    collided = 0
    skipped_small: list[str] = []

    pairs = [
        (batch, job_name) for job_name, batch in (parse_job_spec(x) for x in args.jobs)
    ]

    for batch, job_name in pairs:
        job = jobs_root / job_name
        if not job.is_dir():
            print(f"MISSING {job_name}", flush=True)
            continue
        n_preview = 0
        with os.scandir(job) as it:
            for e in it:
                if not e.is_dir(follow_symlinks=False) or e.name.startswith("."):
                    continue
                if has_review(Path(e.path)):
                    n_preview += 1
        if args.min_reviews and n_preview < args.min_reviews:
            skipped_small.append(f"{job_name}:{n_preview}")
            print(
                f"SKIP {job_name} reviews={n_preview} < {args.min_reviews}", flush=True
            )
            continue
        n = 0
        with os.scandir(job) as it:
            for e in it:
                if not e.is_dir(follow_symlinks=False) or e.name.startswith("."):
                    continue
                src = Path(e.path)
                if not has_review(src):
                    continue
                dest_name = e.name
                if dest_name in names_used:
                    dest_name = f"{job_name}__{e.name}"
                    collided += 1
                dest = out / dest_name
                if dest.exists() or dest.is_symlink():
                    dest.unlink()
                os.symlink(src, dest)
                names_used.add(dest_name)
                n += 1
                index.append(
                    {
                        "merged_name": dest_name,
                        "source_job": job_name,
                        "batch": batch,
                        "trial_dir": str(src),
                    }
                )
        per_job[job_name] = n
        print(f"{job_name}: {n}", flush=True)

    # Trace-Crafter 读 result.json 的 reward=1.0 列表
    result = {
        "id": "oh-max-merged",
        "started_at": None,
        "finished_at": None,
        "n_total_trials": len(index),
        "stats": {
            "n_trials": len(index),
            "n_errors": 0,
            "evals": {
                "oh_max_merged": {
                    "reward_stats": {
                        "reward": {"1.0": [row["merged_name"] for row in index]}
                    }
                }
            },
        },
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False))
    with (out / "index.jsonl").open("w") as f:
        for row in index:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "out": str(out),
        "n_trials": len(index),
        "n_name_collisions": collided,
        "per_job": per_job,
        "skipped_small": skipped_small,
        "qualify": pairs,
        "note": "symlinks only; source remains jobs-dir. Use --job for a new rollout.",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps({"n_trials": len(index), "collisions": collided}, indent=2))


if __name__ == "__main__":
    main()
