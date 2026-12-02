"""Derive PR-equal metrics from one existing judge pass; never call a model.

The original micro score and pair decisions remain immutable inputs. P0/P1
TPs are golden defects; only unmatched, self-labelled P0/P1 candidates are
FPs. A match to a lower-priority golden is neutral for these counts.
All primary P/R/F1 average the same PR cohort. With no target goldens, a
valid output has R=1 and P=F1=1 only if it has no false-positive findings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from ..collect.review_normalize import review_to_candidates
from .score_job import _input_sha256, _pairwise_audit_is_complete

POLICY = "pr-equal-clean-recall-one-p01-golden-tp-any-golden-fp"
REPORT_STEM = "pr_equal_metrics"
HIGH_SEVERITIES = {"Critical", "High"}
SEVERITIES = HIGH_SEVERITIES | {"Medium", "Low"}
HIGH_PRIORITIES = {"P0", "P1"}
OUTPUT_STATUSES = {"completed", "completed_with_exception"}
TERMINAL_STATUSES = OUTPUT_STATUSES | {"failed", "no_review", "invalid_review"}
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STATE = ROOT / "benchmark_eval/martian_bench/results/eval_runs"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rates(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    return (
        tp / (tp + fp) if tp + fp else 0.0,
        tp / (tp + fn) if tp + fn else 0.0,
        2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    )


def derive_trials(golden: dict, score: dict, records: list, pairs: dict) -> list:
    """Validate exact inputs and retain every terminal PR, including failures."""
    evaluations = score.get("evaluations") or {}
    if set(evaluations) != set(golden):
        raise ValueError("Score does not cover the exact golden PR set")
    if "no_guard" not in score or score.get("summary", {}).get("errors") != 0:
        raise ValueError("Need a no-guard score with zero judge errors")
    by_url = {r["golden_url"]: r for r in records}
    if len(by_url) != len(records) or set(by_url) != set(golden):
        raise ValueError("Collection must contain exactly one row per golden PR")
    rejected = set(score["no_guard"].get("rejected_golden_urls", []))
    audits = pairs.get("evaluations", pairs)
    rows = []
    for url, entry in golden.items():
        row, evaluation = by_url[url], evaluations[url]
        if row.get("status") not in TERMINAL_STATUSES or not row.get("finished_at"):
            raise ValueError(f"Nonterminal collection row: {url}")
        if not isinstance(row.get("model"), str) or not row["model"]:
            raise ValueError(f"Missing collection model identity: {url}")
        comments = entry.get("golden_comments") or []
        if any(c.get("severity") not in SEVERITIES for c in comments):
            raise ValueError(f"Unknown golden severity: {url}")
        candidates = review_to_candidates(row.get("review"))
        texts = [c["text"] for c in candidates]
        fingerprint = _input_sha256(comments, texts)
        if evaluation.get("input_sha256") != fingerprint:
            raise ValueError(f"Score/collection/golden fingerprint mismatch: {url}")
        if evaluation.get("errors_count", 0) or evaluation.get("errors"):
            raise ValueError(f"Unresolved judge errors: {url}")
        valid = row["status"] in OUTPUT_STATUSES and url not in rejected
        if valid and any(c.get("priority") not in {"P0", "P1", "P2", "P3"}
                         for c in candidates):
            raise ValueError(f"Unknown candidate priority: {url}")
        n_golden = len(comments)
        n_high = sum(c["severity"] in HIGH_SEVERITIES for c in comments)
        high_candidates = {
            i for i, c in enumerate(candidates) if c.get("priority") in HIGH_PRIORITIES
        } if valid else set()
        tp = fp = fn = high_tp = 0
        if n_golden:
            if evaluation.get("skipped"):
                raise ValueError(f"Defect PR was skipped: {url}")
            tp, fp, fn = (evaluation.get(k) for k in ("tp", "fp", "fn"))
            if any(type(v) is not int or v < 0 for v in (tp, fp, fn)):
                raise ValueError(f"Invalid counts: {url}")
            if tp + fn != n_golden or evaluation.get("total_golden") != n_golden:
                raise ValueError(f"Golden count mismatch: {url}")
            if valid:
                hits = evaluation.get("true_positives") or []
                if len(hits) != tp:
                    raise ValueError(f"Missing selected golden matches: {url}")
                known = {(c["comment"], c["severity"]) for c in comments}
                selected = {(h.get("golden_comment"), h.get("severity")) for h in hits}
                if len(selected) != tp or not selected <= known:
                    raise ValueError(f"Selected golden matches changed: {url}")
                high_tp = sum(h["severity"] in HIGH_SEVERITIES for h in hits)
            else:
                tp, fp, fn = 0, 0, n_golden
            precision, recall, f1 = rates(tp, fp, fn)
        else:
            if not evaluation.get("skipped"):
                raise ValueError(f"Expected the legacy clean-PR skip: {url}")
            precision = recall = None
            f1 = float(valid and not candidates)
        pr_precision = precision if n_golden else float(valid and not candidates)
        pr_recall = recall if n_golden else float(valid)

        # TP and R come from the already selected golden matches. FP needs ALL
        # comparisons, not just the selected best match or legacy FP list.
        # The legacy matcher may list a lower-confidence matching candidate as
        # FP; the user's P0/P1 policy explicitly exempts any real golden match.
        high_fn = n_high - high_tp
        high_fp = None
        audit_issue = None
        if not valid or not high_candidates:
            high_fp = 0
        elif not comments:
            high_fp = len(high_candidates)
        elif _pairwise_audit_is_complete(
            audits.get(url), golden_comments=comments, candidates=texts,
            input_sha256=fingerprint,
        ):
            matched = {
                c["candidate_index"] for c in audits[url]["comparisons"]
                if c["response"]["match"]
            }
            high_fp = len(high_candidates - matched)
        else:
            audit_issue = "Missing or invalid complete golden/candidate matrix"
        high_recall = high_tp / n_high if n_high else None
        high_precision = high_f1 = None
        if high_fp is not None:
            high_precision, _, high_f1 = rates(high_tp, high_fp, high_fn)
            if not n_high:
                high_precision = None
                high_f1 = float(valid and high_fp == 0)
        pr_high_precision = high_precision if n_high else high_f1
        pr_high_recall = high_recall if n_high else float(valid)
        rows.append({
            "job": score["job"], "golden_url": url,
            "model": row["model"],
            "status": row["status"], "valid_output": valid,
            "golden_count": n_golden, "p01_golden_count": n_high,
            "candidate_count": len(candidates) if valid else 0,
            "tp": tp, "fp": fp, "fn": fn,
            "pr_f1": f1, "pr_precision": pr_precision, "pr_recall": pr_recall,
            "defect_precision": precision, "defect_recall": recall,
            "clean_pass_rate_p1": float(valid and not high_candidates)
            if not n_golden else None,
            "tp_p01": high_tp, "fp_p01": high_fp, "fn_p01": high_fn,
            "pr_f1_p01": high_f1,
            "pr_precision_p01": pr_high_precision,
            "pr_recall_p01": pr_high_recall,
            "defect_precision_p01": high_precision,
            "defect_recall_p01": high_recall,
            "p01_audit_issue": audit_issue,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    """Average repeats within each PR, then give each PR one equal weight."""
    if not rows:
        raise ValueError("No trials to summarize")
    models = {r["model"] for r in rows}
    if len(models) != 1:
        raise ValueError("Cannot combine different model identities")
    by_pr = defaultdict(list)
    seen = set()
    for row in rows:
        identity = row["job"], row["golden_url"]
        if identity in seen:
            raise ValueError(f"Duplicate trial identity: {identity}")
        seen.add(identity)
        by_pr[row["golden_url"]].append(row)
    jobs = {r["job"] for r in rows}
    for group in by_pr.values():
        if {r["job"] for r in group} != jobs:
            raise ValueError("Incomplete repeat coverage across PRs")
        if len({(r["golden_count"], r["p01_golden_count"]) for r in group}) != 1:
            raise ValueError("Golden severity/count changed across repeats")

    def macro(key, select):
        groups = [g for g in by_pr.values() if select(g[0])]
        if not groups or any(r[key] is None for g in groups for r in g):
            return None
        return mean(mean(r[key] for r in g) for g in groups)

    return {
        "model": next(iter(models)),
        "n_pr": len(by_pr), "n_trials": len(rows), "n_repeats": len(jobs),
        "n_defect_pr": sum(g[0]["golden_count"] > 0 for g in by_pr.values()),
        "n_clean_pr": sum(g[0]["golden_count"] == 0 for g in by_pr.values()),
        "n_p01_pr": sum(g[0]["p01_golden_count"] > 0 for g in by_pr.values()),
        "valid_outputs": sum(r["valid_output"] for r in rows),
        "clean_pass_count_p1": sum(r["clean_pass_rate_p1"] or 0 for r in rows),
        "clean_trial_count": sum(r["golden_count"] == 0 for r in rows),
        "p01_audit_complete": not any(r["p01_audit_issue"] for r in rows),
        "p01_audit_missing_trials": sum(bool(r["p01_audit_issue"]) for r in rows),
        "pr_f1": macro("pr_f1", lambda r: True),
        "pr_precision": macro("pr_precision", lambda r: True),
        "pr_recall": macro("pr_recall", lambda r: True),
        "defect_precision": macro("defect_precision", lambda r: r["golden_count"] > 0),
        "defect_recall": macro("defect_recall", lambda r: r["golden_count"] > 0),
        "clean_pass_rate_p1": macro(
            "clean_pass_rate_p1", lambda r: r["golden_count"] == 0,
        ),
        "pr_f1_p01": macro("pr_f1_p01", lambda r: True),
        "pr_precision_p01": macro("pr_precision_p01", lambda r: True),
        "pr_recall_p01": macro("pr_recall_p01", lambda r: True),
        "defect_precision_p01": macro(
            "defect_precision_p01", lambda r: r["p01_golden_count"] > 0,
        ),
        "defect_recall_p01": macro(
            "defect_recall_p01", lambda r: r["p01_golden_count"] > 0,
        ),
    }


def write_report(
    *, golden_path: Path, inputs: list[tuple[Path, Path, Path]], output: Path,
    require_complete: bool = True, subset: bool = False,
) -> dict:
    """Read score/collection/pairs triples and write a separate derived artifact."""
    implementation = Path(__file__).resolve()
    paths = {
        golden_path.resolve(), implementation,
        implementation.with_name("score_job.py"),
        implementation.parents[1] / "collect/review_normalize.py",
    }
    for score_path, collection_path, pairs_path in inputs:
        paths.update([score_path.resolve(), collection_path.resolve()])
        if pairs_path.exists():
            paths.add(pairs_path.resolve())
    sources = [{"path": str(p), "sha256": digest(p)} for p in sorted(paths)]
    if output.resolve() in paths:
        raise ValueError("A derived report cannot overwrite an input")
    golden = json.loads(golden_path.read_text())
    trials = []
    legacy = []
    for score_path, collection_path, pairs_path in inputs:
        score = json.loads(score_path.read_text())
        records = [json.loads(line) for line in collection_path.read_text().splitlines()
                   if line.strip()]
        if subset:
            records = [r for r in records if r["golden_url"] in golden]
        pairs = json.loads(pairs_path.read_text()) if pairs_path.exists() else {}
        trials.extend(derive_trials(golden, score, records, pairs))
        legacy.append({"job": score["job"], "summary": score["summary"]})
    summary = summarize(trials)
    if require_complete and not summary["p01_audit_complete"]:
        raise ValueError(
            f"{summary['p01_audit_missing_trials']} trials lack a complete pair "
            "audit; do not guess unmatched P0/P1 candidates or re-judge old runs"
        )
    payload = {
        "policy": POLICY, "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "explicit_subset" if subset else "complete_golden_cohort",
        "jobs": [s["job"] for s in legacy],
        "sources": sources, "summary": summary, "per_trial": trials,
        "legacy_micro_by_job": legacy,
        "aggregation_rule": {
            "primary_scope": "All PRs for both all-severity and P0/P1 P/R/F1",
            "order": "Mean repeats within each PR, then equal mean across PRs",
            "clean": "Valid output: R=1; P=F1=1 iff no findings, else 0",
            "invalid_output": "P=R=F1=0, including clean PRs",
            "defect_fields": "Unchanged defect-only diagnostics; not primary P/R",
        },
        "p01_rule": {
            "tp": "Matched Critical/High goldens, regardless of predicted priority",
            "fp": "P0/P1 candidates with no match to ANY golden severity",
            "fn": "Unmatched Critical/High goldens",
            "lower_golden_matches": "Neither high-priority TP nor FP",
            "no_p01_golden_f1": "1 iff valid output and no P0/P1 FP; otherwise 0",
            "no_p01_golden_p_r": "Valid output: R=1; P=1 iff FP_01=0, else 0",
            "p_r_scope": "All PRs, including those without Critical/High goldens",
        },
    }
    for source in sources:
        if digest(Path(source["path"])) != source["sha256"]:
            raise ValueError("An input changed while deriving metrics")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    return payload


def report_current(output: Path, expected_jobs: list[str], golden: Path) -> bool:
    try:
        report = json.loads(output.read_text())
        sources = report["sources"]
        return (
            report["policy"] == POLICY and report["jobs"] == expected_jobs
            and report["summary"]["p01_audit_complete"]
            and str(golden.resolve()) in {s["path"] for s in sources}
            and str(Path(__file__).resolve()) in {s["path"] for s in sources}
            and all(digest(Path(s["path"])) == s["sha256"] for s in sources)
        )
    except (OSError, ValueError, KeyError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--job")
    group.add_argument("--prefix")
    parser.add_argument("--benchmark", choices=["bm100", "martian"], default="bm100")
    parser.add_argument("--repeats", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-incomplete-audit", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.repeats)) != len(args.repeats) or any(i < 1 for i in args.repeats):
        parser.error("Repeat ids must be distinct positive integers")
    bm100 = args.benchmark == "bm100"
    golden = args.golden or (
        args.state / "bm100_golden/benchmark_data_claim_all.json" if bm100
        else ROOT / "benchmark_eval/martian_bench/repo/offline/results"
        / "benchmark_data.json"
    )
    jobs = [args.job] if args.job else [
        f"{args.prefix}{'-bm100' if bm100 else ''}-s{i}" for i in args.repeats
    ]
    label = args.job or f"{args.prefix}-{args.benchmark}"
    output = args.output or args.state / "scores" / f"{label}_{REPORT_STEM}.json"
    if args.check:
        return 0 if report_current(output, jobs, golden) else 1
    if report_current(output, jobs, golden):
        payload = json.loads(output.read_text())
    else:
        score_suffix = "_claim_all_noguard.json" if bm100 else "_gpt56_noguard.json"
        pairs_suffix = "__claim_all_gpt56_pairs.json" if bm100 else "_gpt56_pairs.json"
        inputs = [(
            args.state / "scores" / f"{job}{score_suffix}",
            args.state / "scores" / f"{job}_openhands.jsonl",
            args.state / "scores" / f"{job}{pairs_suffix}",
        ) for job in jobs]
        payload = write_report(
            golden_path=golden, inputs=inputs, output=output,
            require_complete=not args.allow_incomplete_audit,
        )
    values = {}
    for key in ("pr_f1", "pr_precision", "pr_recall", "clean_pass_rate_p1",
                "pr_f1_p01", "pr_precision_p01", "pr_recall_p01"):
        value = payload["summary"][key]
        if value is not None and not math.isfinite(value):
            raise ValueError(f"Nonfinite metric: {key}")
        values[key] = round(100 * value, 2) if value is not None else None
    print(json.dumps({"output": str(output), "percent": values,
                      "p01_audit_complete": payload["summary"]["p01_audit_complete"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
