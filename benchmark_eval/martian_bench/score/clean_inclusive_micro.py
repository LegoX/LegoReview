"""Default pooled micro metrics, including clean-PR false positives.

Derive from existing judge inputs or convert a verified legacy micro report.
Never rejudge findings or revisit the user's historical retry exclusions.
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import micro_metrics as mm
from .pr_metrics import digest, rates

POLICY = "pooled-micro-clean-fp-defect-retry-no-output"
REPORT_STEM = "clean_inclusive_micro_metrics"


def derive(baseline: dict) -> dict:
    """Add clean candidates to FP while preserving all other trial decisions."""
    if baseline.get("policy") != mm.POLICY:
        raise ValueError("Expected the registered legacy micro policy")
    old = baseline["summary"]
    if mm.summarize(baseline["per_trial"]) != old:
        raise ValueError("Baseline summary does not match its trials")
    rows = copy.deepcopy(baseline["per_trial"])
    clean = [r for r in rows if r["golden_count"] == 0]
    for row in clean:
        if any(row[k] != 0 for k in
               ("tp", "fp", "fn", "tp_p01", "fn_p01", "p01_golden_count")):
            raise ValueError("Unexpected counts on a legacy clean trial")
        count, high = row["candidate_count"], row["fp_p01"]
        if (type(count) is not int or type(high) is not int
                or not 0 <= high <= count):
            raise ValueError("Missing or invalid clean candidate counts")
        if (not row["valid_output"] or row["retry_as_no_output"]) and count:
            raise ValueError("A no-output trial cannot contribute candidates")
        if row["retry_as_no_output"] and row["valid_output"]:
            raise ValueError("Historical retry exclusion was not applied")
        row["fp"] = count

    clean_fp = sum(r["fp"] for r in clean)
    clean_high_fp = sum(r["fp_p01"] for r in clean)
    summary = copy.deepcopy(old)
    summary["fp"] = old["fp"] + clean_fp
    summary["precision"], summary["recall"], summary["f1"] = rates(
        old["tp"], summary["fp"], old["fn"],
    )
    if old["fp_p01"] is not None:
        summary["fp_p01"] = old["fp_p01"] + clean_high_fp
        (summary["precision_p01"], summary["recall_p01"],
         summary["f1_p01"]) = rates(
            old["tp_p01"], summary["fp_p01"], old["fn_p01"],
        )
    # Missing defect pair evidence stays missing even when clean FP is known.
    summary.update(
        clean_fp_added=clean_fp,
        clean_fp_p01_added=clean_high_fp,
        clean_trial_count=len(clean),
        clean_valid_outputs=sum(r["valid_output"] for r in clean),
        clean_failed_outputs=sum(not r["valid_output"] for r in clean),
        clean_trials_with_findings=sum(r["fp"] > 0 for r in clean),
        clean_trials_with_p01_findings=sum(r["fp_p01"] > 0 for r in clean),
    )
    return {
        "policy": POLICY,
        "baseline_policy": baseline["policy"],
        "scope": baseline["scope"],
        "jobs": baseline["jobs"],
        "baseline_summary": copy.deepcopy(old),
        "summary": summary,
        "per_trial": rows,
        "aggregation_rule": {
            **baseline["aggregation_rule"],
            "primary": "Pool TP/FP/FN across all PRs and repeats, then P/R/F1",
            "clean": "Zero-golden PR: every valid-output candidate is an FP",
            "p01": "Any-golden FP exemption; include clean P0/P1 candidates as FP",
            "no_output": "Preserve baseline; clean no-output has zero FP, fails CPR",
        },
    }


def write_report(*, baseline_path: Path, expected_sha256: str, output: Path) -> dict:
    if digest(baseline_path) != expected_sha256:
        raise ValueError("Baseline artifact hash changed")
    if output.exists() or output.resolve() == baseline_path.resolve():
        raise ValueError("Comparison output must be a new file")
    baseline = json.loads(baseline_path.read_text())
    report = derive(baseline)
    report["created_at"] = datetime.now(timezone.utc).isoformat()
    paths = (baseline_path, Path(__file__), Path(mm.__file__),
             Path(mm.pm.__file__))
    report["sources"] = [
        {"path": str(p.resolve()), "sha256": digest(p)} for p in paths
    ]
    report["baseline_sources"] = baseline["sources"]
    if digest(baseline_path) != expected_sha256:
        raise ValueError("Baseline changed during derivation")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def write_from_inputs(*, golden_path, inputs, output, subset=False,
                      retry_manifest=None, require_complete=False):
    """Export the default policy without overwriting any legacy report."""
    if subset:
        raise ValueError("Primary micro reports require a complete golden cohort")
    output = Path(output)
    if output.name.endswith("_defect_micro_metrics.json"):
        raise ValueError("Legacy report paths cannot hold the new policy")
    protected = {Path(golden_path).resolve()}
    if retry_manifest is not None:
        protected.add(Path(retry_manifest).resolve())
    protected.update(Path(p).resolve() for triple in inputs for p in triple)
    if output.resolve() in protected:
        raise ValueError("Output cannot overwrite an input")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Compute defect counts first, then include clean-trial false positives.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".micro-") as tmp:
        baseline = mm.write_report(
            golden_path=golden_path, inputs=inputs,
            output=Path(tmp) / "legacy.json", retry_manifest=retry_manifest,
            require_complete=require_complete,
        )
        report = derive(baseline)
        report.update(
            created_at=datetime.now(timezone.utc).isoformat(),
            original_micro_by_job=baseline["original_micro_by_job"],
            sources=baseline["sources"] + [{
                "path": str(Path(__file__).resolve()),
                "sha256": digest(Path(__file__)),
            }],
        )
        for source in report["sources"]:
            if digest(Path(source["path"])) != source["sha256"]:
                raise ValueError(f"Source changed: {source['path']}")
        if output.exists():
            previous = json.loads(output.read_text())
            if previous.get("policy") != POLICY:
                raise ValueError("Cannot replace an artifact from another policy")
            def stable(data):
                return {k: v for k, v in data.items() if k != "created_at"}

            if stable(previous) == stable(report):
                return previous
            # Resume can update input hashes or add recovered outputs. Preserve
            # the prior derived report before publishing its replacement.
            archive = output.parent / ".history" / output.name / digest(output)
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                with archive.open("xb") as handle:
                    handle.write(output.read_bytes())
        temp = Path(tmp) / "current.json"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--baseline", type=Path)
    group.add_argument("--job")
    group.add_argument("--prefix")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--benchmark", choices=["bm100", "martian"], default="bm100")
    parser.add_argument("--repeats", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--state", type=Path, default=mm.pm.DEFAULT_STATE)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    if args.baseline:
        if not args.expected_sha256 or not args.output:
            parser.error("--baseline requires --expected-sha256 and --output")
        result = write_report(
            baseline_path=args.baseline, expected_sha256=args.expected_sha256,
            output=args.output,
        )
        print(json.dumps({"output": str(args.output), "summary": result["summary"]}))
        return 0
    if args.expected_sha256:
        parser.error("--expected-sha256 is only used with --baseline")
    if len(set(args.repeats)) != len(args.repeats) or any(i < 1 for i in args.repeats):
        parser.error("Repeat IDs must be distinct positive integers")
    bm = args.benchmark == "bm100"
    golden = args.golden or (
        args.state / "bm100_golden/benchmark_data_claim_all.json" if bm
        else mm.pm.ROOT / "benchmark_eval/martian_bench/repo"
        / "offline/results/benchmark_data.json"
    )
    jobs = [args.job] if args.job else [
        f"{args.prefix}{'-bm100' if bm else ''}-s{i}" for i in args.repeats
    ]
    inputs = [(
        args.state / "scores" / f"{job}{suffix}",
        args.state / "scores" / f"{job}_openhands.jsonl",
        args.state / "scores" / f"{job}{pairs}",
    ) for job in jobs for suffix, pairs in [(
        "_claim_all_noguard.json" if bm else "_gpt56_noguard.json",
        "__claim_all_gpt56_pairs.json" if bm else "_gpt56_pairs.json",
    )]]
    label = args.job or f"{args.prefix}-{args.benchmark}"
    output = args.output or args.state / "scores" / f"{label}_{REPORT_STEM}.json"
    result = write_from_inputs(
        golden_path=golden, inputs=inputs, output=output,
        require_complete=args.require_complete,
    )
    print(json.dumps({"output": str(output), "summary": result["summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
