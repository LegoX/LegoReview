#!/usr/bin/env python3
"""Collect OpenHands Harbor jobs into review records."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from .review_normalize import load_review, review_to_candidates
from .trajectory_adapters import infer_scaffold, load_trajectory_summary


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text(errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _task_path(config: Mapping[str, Any], result: Mapping[str, Any]) -> Path | None:
    value = (
        _mapping(config.get("task")).get("path")
        or config.get("task_path")
        or _mapping(result.get("task_id")).get("path")
        or _mapping(_mapping(result.get("config")).get("task")).get("path")
    )
    return Path(str(value)) if value else None


def _read_metadata(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return _load_json(path / "metadata.json")


def _load_run_manifest(job_dir: Path) -> dict[str, Any] | None:
    candidates = [
        job_dir / "run_manifest.json",
        job_dir.parent / "manifests" / f"{job_dir.name}.run.json",
    ]
    return next((value for path in candidates if (value := _load_json(path))), None)


def _metadata_index(manifest: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not manifest:
        return {}
    task_dir = manifest.get("task_dir")
    if not task_dir or not Path(str(task_dir)).is_dir():
        return {}
    index: dict[str, dict[str, Any]] = {}
    for metadata_path in Path(str(task_dir)).glob("*/metadata.json"):
        metadata = _load_json(metadata_path)
        if not metadata:
            continue
        for key in (
            metadata_path.parent.name,
            metadata.get("task_id"),
            metadata.get("instance_id"),
        ):
            if key:
                index[str(key)] = metadata
    return index


def _resolve_metadata(
    trial_dir: Path,
    config: Mapping[str, Any],
    result: Mapping[str, Any],
    index: Mapping[str, dict[str, Any]],
) -> dict[str, Any] | None:
    direct = _read_metadata(_task_path(config, result))
    if direct:
        return direct
    candidates = [
        result.get("task_name"),
        _mapping(config.get("task")).get("name"),
        trial_dir.name.rsplit("__", 1)[0],
    ]
    return next(
        (index[str(key)] for key in candidates if key and str(key) in index), None
    )


def _reward(trial_dir: Path, result: Mapping[str, Any]) -> float | None:
    verifier_result = _mapping(result.get("verifier_result"))
    rewards = _mapping(verifier_result.get("rewards"))
    value = rewards.get("reward")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    payload = _load_json(trial_dir / "verifier/reward.json") or {}
    value = payload.get("reward")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        return float(
            (trial_dir / "verifier/reward.txt").read_text(errors="replace").strip()
        )
    except (OSError, ValueError):
        return None


def _exception(result: Mapping[str, Any]) -> dict[str, Any] | None:
    value = result.get("exception_info")
    if not isinstance(value, Mapping):
        return None
    exception_type = value.get("exception_type")
    message = value.get("exception_message")
    if not exception_type and not message:
        return None
    # Harbor exception messages may embed the complete prompt and command.
    # Keep the diagnosis useful without ballooning a compact trajectory row.
    return {
        "type": exception_type,
        "message": str(message)[:1000] if message else None,
        "occurred_at": value.get("occurred_at"),
    }


def _model_info(config: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    agent = config.get("agent") if isinstance(config.get("agent"), Mapping) else {}
    result_agent = (
        result.get("agent_info")
        if isinstance(result.get("agent_info"), Mapping)
        else {}
    )
    return {
        "model": agent.get("model_name"),
        "agent_import_path": agent.get("import_path"),
        "agent_name": result_agent.get("name"),
        "agent_version": result_agent.get("version"),
    }


def _status(
    review: Any,
    diagnostics: Mapping[str, Any],
    exception: Mapping[str, Any] | None,
) -> str:
    if diagnostics.get("error") == "unparseable_json":
        return "invalid_review"
    if diagnostics.get("empty_object"):
        return "failed" if exception else "no_review"
    if isinstance(review, dict) and diagnostics.get("valid_schema"):
        return "completed_with_exception" if exception else "completed"
    if isinstance(review, dict) and review:
        return "invalid_review"
    if exception:
        return "failed"
    return "no_review"


def collect_trial(
    trial_dir: Path,
    *,
    metadata_index: Mapping[str, dict[str, Any]] | None = None,
    run_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect one trial without dropping failures or malformed reviews."""

    config = _load_json(trial_dir / "config.json") or {}
    result = _load_json(trial_dir / "result.json") or {}
    metadata = _resolve_metadata(trial_dir, config, result, metadata_index or {}) or {}
    review, diagnostics = load_review(trial_dir / "verifier/review.json")
    exception = _exception(result)
    trajectory = load_trajectory_summary(trial_dir)
    scaffold = infer_scaffold(trial_dir, config)
    if scaffold is None and run_manifest:
        scaffold = run_manifest.get("scaffold")  # type: ignore[assignment]

    instance_id = metadata.get("instance_id") or metadata.get("task_id")
    if not instance_id:
        instance_id = result.get("task_name") or trial_dir.name.rsplit("__", 1)[0]
    record = {
        "schema_version": 1,
        "instance_id": instance_id,
        "task_id": metadata.get("task_id") or instance_id,
        "golden_url": metadata.get("golden_url"),
        "repo": metadata.get("repo"),
        "ref": metadata.get("ref") or metadata.get("number"),
        "pr_number": metadata.get("number") or metadata.get("ref"),
        "task_type": metadata.get("task_type", "martian"),
        "trial_name": trial_dir.name,
        "trial_dir": str(trial_dir),
        "scaffold": scaffold,
        **_model_info(config, result),
        "status": _status(review, diagnostics, exception),
        "reward": _reward(trial_dir, result),
        "review": review,
        "review_diagnostics": diagnostics,
        "trajectory": trajectory,
        "n_iterations": trajectory.get("n_iterations"),
        "exception": exception,
        "started_at": result.get("started_at"),
        "finished_at": result.get("finished_at"),
    }
    return record


def _trial_dirs(job_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in job_dir.iterdir()
        if path.is_dir()
        and ((path / "config.json").is_file() or (path / "result.json").is_file())
    )


def collect_job(job_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect a whole Harbor job and return records plus a summary."""

    job_dir = job_dir.expanduser().resolve()
    if not job_dir.is_dir():
        raise ValueError(f"job directory does not exist: {job_dir}")
    manifest = _load_run_manifest(job_dir)
    index = _metadata_index(manifest)
    records = [
        collect_trial(
            trial_dir,
            metadata_index=index,
            run_manifest=manifest,
        )
        for trial_dir in _trial_dirs(job_dir)
    ]
    status = Counter(record["status"] for record in records)
    scaffold = Counter(str(record["scaffold"]) for record in records)
    repairs = sum(
        bool(record["review_diagnostics"].get("repaired")) for record in records
    )
    summary = {
        "schema_version": 1,
        "job_dir": str(job_dir),
        "n_trials": len(records),
        "n_unique_instances": len({record["instance_id"] for record in records}),
        "status": dict(status),
        "scaffold": dict(scaffold),
        "repaired_reviews": repairs,
        "manifest_found": manifest is not None,
    }
    return records, summary


def _selection_key(record: Mapping[str, Any]) -> tuple[int, float, str]:
    valid = int(record.get("status") in {"completed", "completed_with_exception"})
    reward = record.get("reward")
    numeric_reward = float(reward) if isinstance(reward, (int, float)) else -1.0
    return valid, numeric_reward, str(record.get("finished_at") or "")


def selected_records(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Select the best completed attempt for each golden URL."""

    selected: dict[str, dict[str, Any]] = {}
    for record in records:
        golden_url = record.get("golden_url")
        if not golden_url:
            continue
        previous = selected.get(str(golden_url))
        if previous is None or _selection_key(record) > _selection_key(previous):
            selected[str(golden_url)] = record
    return selected


def load_job_candidates(job_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load normalized, structured candidates keyed by Martian golden URL."""

    records, _ = collect_job(job_dir)
    return {
        golden_url: review_to_candidates(record.get("review"))
        for golden_url, record in selected_records(records).items()
    }


def collect_completed_job(
    job_dir: Path, *, golden_urls: set[str] | None = None,
    cache: dict | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Snapshot only terminal trials, rejecting duplicate or changing inputs."""
    job_dir = job_dir.resolve()
    manifest = _load_run_manifest(job_dir)
    index = _metadata_index(manifest)
    records, receipts, seen = [], {}, set()
    cache = {} if cache is None else cache
    names = ("result.json", "config.json", "verifier/review.json")

    def receipt(trial):
        return {
            name: hashlib.sha256((trial / name).read_bytes()).hexdigest()
            if (trial / name).is_file() else None
            for name in names
        }

    for trial in _trial_dirs(job_dir):
        result = _load_json(trial / "result.json")
        if not result or not result.get("finished_at"):
            continue
        metadata = _resolve_metadata(trial, {}, result, index) or {}
        if golden_urls is not None and metadata.get("golden_url") not in golden_urls:
            continue
        before = receipt(trial)
        if trial.name in cache:
            old_receipt, record = cache[trial.name]
            if old_receipt != before:
                raise ValueError(f"Previously terminal judge inputs changed: {trial}")
        else:
            record = collect_trial(trial, metadata_index=index, run_manifest=manifest)
        if before != receipt(trial) or not record.get("finished_at"):
            raise ValueError(f"Terminal trial changed during collection: {trial}")
        key = record.get("golden_url")
        if not key or key in seen:
            raise ValueError(f"Missing or duplicate terminal golden URL: {trial}")
        seen.add(key)
        cache[trial.name] = (before, record)
        records.append(record)
        receipts[key] = {"trial_dir": str(trial), "sha256": before}
    return records, {
        "job_dir": str(job_dir), "n_trials": len(records),
        "status": dict(Counter(record["status"] for record in records)),
        "terminal_only": True, "input_receipts": receipts,
    }


def _write_jsonl(records: Iterable[Mapping[str, Any]], output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--reviews-only",
        action="store_true",
        help="omit failed/no-review rows (default keeps every trial)",
    )
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    try:
        records, summary = collect_job(args.job_dir)
        if args.reviews_only:
            records = [
                record
                for record in records
                if record["status"] in {"completed", "completed_with_exception"}
            ]
        written = _write_jsonl(records, args.output)
        summary["n_written"] = written
        summary_path = args.summary or Path(str(args.output) + ".summary.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), file=sys.stderr)
        print(f"output: {args.output}\nsummary: {summary_path}", file=sys.stderr)
        return 0
    except (OSError, ValueError) as exc:
        print(f"collect: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "collect_job",
    "collect_trial",
    "load_job_candidates",
    "selected_records",
]
