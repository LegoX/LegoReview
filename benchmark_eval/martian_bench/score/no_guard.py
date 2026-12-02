#!/usr/bin/env python3
"""Normalize collected score records for pooled metrics.

Preserve judge matches and write the report fields consumed by aggregation.
Rejected first finishes in job logs are counted as no-output trials.
This script does not make judge calls.

Usage:
    python -m benchmark_eval.martian_bench.score.no_guard \
        --job-dir outputs/eval/jobs/JOB --score path/to/score.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .score_job import aggregate


def trial_first_finish_rejected(trial: Path) -> bool:
    sdk = trial / "agent" / "openhands_sdk.txt"
    if not sdk.is_file():
        return False
    with sdk.open(errors="ignore") as handle:
        for line in handle:
            if "guard rejected finish (1/" in line:
                return True
    return False


def trial_golden_url(trial: Path) -> str | None:
    """Join a Harbor trial back to the score-file key (`golden_url`)."""
    for source in (trial / "config.json", trial / "result.json"):
        if not source.is_file():
            continue
        try:
            payload = json.loads(source.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        task_path = (payload.get("task") or {}).get("path")
        if not task_path:
            continue
        meta = Path(task_path) / "metadata.json"
        if not meta.is_file():
            continue
        try:
            return json.loads(meta.read_text())["golden_url"]
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    return None


def rejected_golden_urls(job_dir: Path) -> set[str]:
    rejected: set[str] = set()
    for trial in sorted(p for p in job_dir.iterdir() if p.is_dir()):
        if not (trial / "agent").is_dir():
            continue
        if not trial_first_finish_rejected(trial):
            continue
        url = trial_golden_url(trial)
        if url:
            rejected.add(url)
    return rejected


def no_guard_evaluations(
    evaluations: dict[str, dict],
    rejected: set[str],
) -> dict[str, dict]:
    rebuilt: dict[str, dict] = {}
    for url, result in evaluations.items():
        if result.get("skipped"):
            rebuilt[url] = result
            continue
        if url not in rejected:
            rebuilt[url] = result
            continue
        golden = int(result.get("total_golden", 0))
        rebuilt[url] = {
            **result,
            "tp": 0,
            "fp": 0,
            "fn": golden,
            "total_candidates": 0,
            "no_guard": True,
        }
    return rebuilt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job-dir", required=True, type=Path)
    parser.add_argument("--score", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="optional rewritten score JSON")
    args = parser.parse_args(argv)

    job_dir = args.job_dir.expanduser().resolve()
    score_path = args.score.expanduser().resolve()
    if not job_dir.is_dir():
        print(f"no job dir {job_dir}", file=sys.stderr)
        return 2
    payload = json.loads(score_path.read_text())
    evaluations = payload.get("evaluations") or {}
    rejected = rejected_golden_urls(job_dir)
    rebuilt = no_guard_evaluations(evaluations, rejected)
    guarded = payload.get("summary") or aggregate(evaluations)
    unguarded = aggregate(rebuilt)
    print(f"job            {job_dir.name}")
    print(f"score          {score_path}")
    print(f"first-finish rejected PRs: {len(rejected)}")
    print(
        f"collected      P={guarded['precision']*100:.2f}%  "
        f"R={guarded['recall']*100:.2f}%  F1={guarded['f1']*100:.2f}%  "
        f"cand={guarded['total_candidates']}  errors={guarded.get('errors', 0)}"
    )
    print(
        f"normalized     P={unguarded['precision']*100:.2f}%  "
        f"R={unguarded['recall']*100:.2f}%  F1={unguarded['f1']*100:.2f}%  "
        f"cand={unguarded['total_candidates']}  errors={unguarded.get('errors', 0)}"
    )
    print("Pooled metrics consume the normalized score report.")
    if unguarded.get("errors"):
        print(
            "Judge errors remain; rerun scoring before reporting metrics.",
            file=sys.stderr,
        )
        return 1
    if args.output:
        out = dict(payload)
        out["summary"] = unguarded
        out["summary_with_guard"] = guarded
        out["evaluations"] = rebuilt
        out["no_guard"] = {
            "rejected_golden_urls": sorted(rejected),
            "n_rejected": len(rejected),
        }
        args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
