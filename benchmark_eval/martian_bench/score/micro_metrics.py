"""Defect micro arithmetic used by the clean-inclusive scoring policy.

The Python functions preserve the original clean-skip calculation for audit
and retry correction. The CLI exports clean-inclusive metrics.
No model calls are made.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import pr_metrics as pm
from .score_job import aggregate

POLICY = "pooled-micro-defect-retry-no-output"
# Identification of frozen evidence supplied explicitly by its caller.
RETRY_INPUT_POLICY = "pooled-micro-v1-defect-retry-no-output-20260923"
REPORT_STEM = "defect_micro_metrics"
def load_retry_exclusions(job: str, manifest_path: Path | None) -> tuple[dict, list]:
    if manifest_path is None:
        return {}, []
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("policy") != RETRY_INPUT_POLICY or not manifest.get(
        "user_directed"
    ):
        raise ValueError("Invalid retry correction policy")
    entry = manifest["jobs"][job]  # Missing evidence must not imply no retries.
    sources = [{"path": str(manifest_path), "sha256": pm.digest(manifest_path)}]
    for source in entry["sources"]:
        if pm.digest(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"Retry evidence changed: {source['path']}")
        sources.append(source)
    rows = entry["no_output"]
    excluded = {r["golden_url"]: r for r in rows}
    if len(excluded) != len(rows):
        raise ValueError("Duplicate retry exclusion")
    return excluded, sources


def derive_trials(golden, score, records, pairs, exclusions=None):
    """Keep exact original counts, except user-directed no-output trials."""
    exclusions = exclusions or {}
    if not set(exclusions) <= set(golden):
        raise ValueError("Retry exclusion outside golden cohort")
    rows = pm.derive_trials(golden, score, records, pairs)
    old = aggregate(score["evaluations"])
    for key in ("tp", "fp", "fn", "errors"):
        if old[key] != score["summary"][key]:
            raise ValueError(f"Original score summary mismatch: {key}")
    by_url = {r["golden_url"]: r for r in records}
    for row in rows:
        url = row["golden_url"]
        raw = score["evaluations"][url]
        row["original_valid_output"] = row["valid_output"]
        row["original_counts"] = {
            k: raw[k] if row["golden_count"] else 0 for k in ("tp", "fp", "fn")
        }
        row.update(row["original_counts"])
        row["retry_as_no_output"] = url in exclusions
        if url in exclusions:
            evidence = exclusions[url]
            if by_url[url].get("task_id") != evidence["task"]:
                raise ValueError(f"Retry task identity mismatch: {url}")
            row.update(
                tp=0, fp=0, fn=row["golden_count"], valid_output=False,
                tp_p01=0, fp_p01=0, fn_p01=row["p01_golden_count"],
                candidate_count=0, p01_audit_issue=None,
                clean_pass_rate_p1=0.0 if not row["golden_count"] else None,
            )
            row["retry_evidence"] = evidence
        # These PR-average fields describe a different historical policy.
        # Do not carry stale, pre-exclusion per-PR scores into this report.
        for key in list(row):
            if key.startswith(("pr_", "defect_")):
                del row[key]
    return rows


def summarize(rows):
    if not rows:
        raise ValueError("No trials")
    jobs = {r["job"] for r in rows}
    models = {r["model"] for r in rows}
    by_pr = {}
    for row in rows:
        group = by_pr.setdefault(row["golden_url"], {})
        if row["job"] in group:
            raise ValueError("Duplicate trial identity")
        group[row["job"]] = row
    if len(models) != 1 or any(set(g) != jobs for g in by_pr.values()):
        raise ValueError("Incomplete repeats or mixed models")
    if any(len({(r["golden_count"], r["p01_golden_count"])
                for r in g.values()}) != 1 for g in by_pr.values()):
        raise ValueError("Golden counts changed between repeats")
    defect = [r for r in rows if r["golden_count"]]
    clean = [r for r in rows if not r["golden_count"]]
    counts = {k: sum(r[k] for r in defect) for k in ("tp", "fp", "fn")}
    precision, recall, f1 = pm.rates(**counts)
    ht = sum(r["tp_p01"] for r in defect)
    hf = sum(r["fn_p01"] for r in defect)
    missing = sum(r["fp_p01"] is None for r in defect)
    hp = None if missing else sum(r["fp_p01"] for r in defect)
    p01_p, p01_r, p01_f = pm.rates(ht, hp or 0, hf)
    return {
        "model": next(iter(models)), "n_pr": len(by_pr),
        "n_defect_pr": sum(next(iter(g.values()))["golden_count"] > 0
                           for g in by_pr.values()),
        "n_clean_pr": len(clean) // len(jobs),
        "n_trials": len(rows), "n_repeats": len(jobs),
        "valid_outputs": sum(r["valid_output"] for r in rows),
        "failed_outputs": sum(not r["valid_output"] for r in rows),
        "original_failed_outputs": sum(not r["original_valid_output"] for r in rows),
        "retry_no_output_trials": sum(r["retry_as_no_output"] for r in rows),
        "newly_no_output_trials": sum(r["retry_as_no_output"]
                                      and r["original_valid_output"] for r in rows),
        **counts, "precision": precision, "recall": recall, "f1": f1,
        "tp_p01": ht, "fp_p01": hp, "fn_p01": hf,
        "precision_p01": None if missing else p01_p,
        "recall_p01": p01_r, "f1_p01": None if missing else p01_f,
        "p01_audit_missing_trials": missing,
        "clean_pass_rate_p1": sum(r["clean_pass_rate_p1"] for r in clean)
        / len(clean) if clean else None,
    }


def write_report(*, golden_path, inputs, output, subset=False,
                 retry_manifest=None, require_complete=False):
    if subset:
        raise ValueError("Primary micro reports require a complete golden cohort")
    paths = {golden_path.resolve(), Path(__file__).resolve(),
             Path(pm.__file__).resolve(), Path(pm.__file__).with_name("score_job.py"),
             Path(pm.__file__).parents[1] / "collect/review_normalize.py"}
    for score_path, collection_path, pairs_path in inputs:
        paths.update((score_path.resolve(), collection_path.resolve()))
        if pairs_path.exists():
            paths.add(pairs_path.resolve())
    sources = {str(p): pm.digest(p) for p in paths}
    golden = json.loads(golden_path.read_text())
    rows, old = [], []
    for score_path, collection_path, pairs_path in inputs:
        score = json.loads(score_path.read_text())
        records = [json.loads(line) for line in collection_path.read_text().splitlines()
                   if line.strip()]
        pairs = json.loads(pairs_path.read_text()) if pairs_path.exists() else {}
        exclusions, evidence = load_retry_exclusions(score["job"], retry_manifest)
        sources.update((s["path"], s["sha256"]) for s in evidence)
        rows.extend(derive_trials(golden, score, records, pairs, exclusions))
        old.append({"job": score["job"], "summary": score["summary"]})
    summary = summarize(rows)
    if require_complete and summary["p01_audit_missing_trials"]:
        raise ValueError("Missing P0/P1 pair evidence")
    payload = {
        "policy": POLICY, "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "complete_golden_cohort", "jobs": [s["job"] for s in old],
        "summary": summary, "per_trial": rows, "original_micro_by_job": old,
        "sources": [{"path": p, "sha256": h} for p, h in sorted(sources.items())],
        "aggregation_rule": {
            "primary": "Pool original TP/FP/FN across PRs and repeats, then P/R/F1",
            "clean": "Skip zero-golden PRs, including their FP; report CPR separately",
            "p01": "Pool high-priority counts on defect PRs; any-golden FP exemption",
            "retry": "Explicitly logged retried identity is no output",
            "evidence_limit": "Deleted first attempts are not reconstructed",
        },
    }
    if str(output.resolve()) in sources:
        raise ValueError("Output cannot overwrite an input")
    for p, h in sources.items():
        if pm.digest(Path(p)) != h:
            raise ValueError(f"Source changed while deriving metrics: {p}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(output)
    return payload


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    from .clean_inclusive_micro import main as current_main

    return current_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
