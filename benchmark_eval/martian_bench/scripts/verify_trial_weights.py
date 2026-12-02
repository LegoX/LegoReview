#!/usr/bin/env python3
"""Check that every trial records the expected served model identity.

Reads request model names from each trial log. The run manifest records the
checkpoint and endpoint used for evaluation."""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import sys

JOBS = pathlib.Path(os.environ.get(
    "JOBS_DIR", pathlib.Path(__file__).resolve().parents[1] / "results/harbor_jobs"
))


def trial_models(trial: pathlib.Path) -> set[str]:
    """Every served name that answered a request of this trial.

    All requests are read, not just the first: a box redeployed mid-trial
    leaves the rest of that trial on the new weights.
    """
    path = trial / "agent" / "litellm-trajectory.jsonl"
    models: set[str] = set()
    if not path.exists():
        return models
    with path.open() as fh:
        for line in fh:
            try:
                blob = json.loads(line)
            except json.JSONDecodeError:
                continue
            model = (blob.get("request_body") or {}).get("model")
            if model:
                models.add(str(model))
    return models


def trial_model(trial: pathlib.Path) -> str | None:
    """One served name; "<mixed>" if the trial switched; None if unrecorded."""
    models = trial_models(trial)
    if not models:
        return None
    return models.pop() if len(models) == 1 else "<mixed>"


def audit(job_dir: pathlib.Path) -> dict[str, list[str]]:
    by_model: dict[str, list[str]] = collections.defaultdict(list)
    for trial in sorted(job_dir.iterdir()):
        if not trial.is_dir() or trial.name.startswith("_"):
            continue
        if not (trial / "result.json").exists():
            continue
        by_model[trial_model(trial) or "unrecorded"].append(trial.name)
    return dict(by_model)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--expect", default=None,
                    help="served name every trial must have used")
    ap.add_argument("--jobs-dir", type=pathlib.Path, default=JOBS)
    args = ap.parse_args(argv)

    job_dir = args.jobs_dir / args.job
    if not job_dir.is_dir():
        print(f"no job dir {job_dir}", file=sys.stderr)
        return 2

    by_model = audit(job_dir)
    for model, trials in sorted(by_model.items(), key=lambda kv: -len(kv[1])):
        print(f"{args.job}: {len(trials):3d} trials <- {model}")

    served = [m for m in by_model if m != "unrecorded"]
    bad = len(served) > 1 or "<mixed>" in by_model
    if args.expect:
        # With an expectation, a trial that recorded nothing is a gap, not a
        # pass: this is the gate scoring stands behind.
        bad = bad or served != [args.expect] or "unrecorded" in by_model
    if bad:
        print(f"MIXED: {args.job} was not answered by one checkpoint", file=sys.stderr)
        for model, trials in by_model.items():
            if args.expect and model != args.expect:
                print(f"  {model}: {', '.join(trials[:5])}"
                      f"{' ...' if len(trials) > 5 else ''}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
