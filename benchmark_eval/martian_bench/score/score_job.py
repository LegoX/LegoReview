#!/usr/bin/env python3
"""Score one normalized Harbor job in one canonical Martian judge pass.

Re-running with the same output resumes missing PRs by fingerprint. A separate
independent re-judge is outside the canonical evaluation policy.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from ..collect.collect import collect_completed_job, collect_job, load_job_candidates
from ..collect.review_normalize import review_to_candidates
from ..config import PROJECT_ROOT

OFFLINE = PROJECT_ROOT / "benchmark_eval/martian_bench/repo/offline"
BENCHMARK_DATA = OFFLINE / "results/benchmark_data.json"
CANONICAL_JUDGE_RUNS = 1
DEFAULT_JUDGE_TIMEOUT_SECONDS = "300"


def _configure_judge_timeout() -> int:
    """Apply the per-call judge timeout to the vendored evaluator.

    The vendored ``step3_judge_comments`` hardcodes ``LLM_CALL_TIMEOUT = 30``
    as a module constant and never reads the environment, so setting an
    environment variable alone changes nothing (that was the previous, silent
    bug: slow gateway replies failed as ``Timed out after 30s``). The value is
    written onto the imported module instead; ``LLM_CALL_TIMEOUT`` in the
    environment overrides the default.
    """

    seconds = int(os.environ.get("LLM_CALL_TIMEOUT", DEFAULT_JUDGE_TIMEOUT_SECONDS))
    if str(OFFLINE) not in sys.path:
        sys.path.insert(0, str(OFFLINE))
    import code_review_benchmark.step3_judge_comments as step3  # noqa: PLC0415

    step3.LLM_CALL_TIMEOUT = seconds
    return seconds


class _PairwiseAuditJudge:
    """Record every judge response without changing the judge result.

    Martian's vendored evaluator only retains the reasoning for the selected
    true-positive match.  This transparent wrapper preserves the response for
    every golden/candidate pair, including non-matches and judge errors, while
    returning the delegate's value unchanged to the official evaluator.
    """

    def __init__(
        self,
        judge: Any,
        golden_comments: list[dict[str, Any]],
        candidates: list[str],
        prior_comparisons: list[Mapping[str, Any]] | None = None,
        checkpoint=None,
    ) -> None:
        self._judge = judge
        self._expected = [
            {
                "golden_index": golden_index,
                "candidate_index": candidate_index,
                "golden_comment": golden.get("comment"),
                "golden_severity": golden.get("severity"),
                "candidate": candidate,
            }
            for golden_index, golden in enumerate(golden_comments)
            for candidate_index, candidate in enumerate(candidates)
        ]
        self._prior_responses = self._valid_prior_responses(prior_comparisons or [])
        self._comparisons: list[dict[str, Any]] = []
        self._checkpoint = checkpoint

    def _valid_prior_responses(
        self, prior_comparisons: list[Mapping[str, Any]]
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """Reuse only responses proven to belong to the current input matrix."""

        expected_by_pair = {
            (entry["golden_index"], entry["candidate_index"]): entry
            for entry in self._expected
        }
        responses: dict[tuple[int, int], dict[str, Any]] = {}
        duplicates: set[tuple[int, int]] = set()
        for comparison in prior_comparisons:
            golden_index = comparison.get("golden_index")
            candidate_index = comparison.get("candidate_index")
            if not isinstance(golden_index, int) or not isinstance(
                candidate_index, int
            ):
                continue
            key = (golden_index, candidate_index)
            expected = expected_by_pair.get(key)
            response = comparison.get("response")
            if (
                expected is None
                or comparison.get("golden_comment") != expected["golden_comment"]
                or comparison.get("golden_severity") != expected["golden_severity"]
                or comparison.get("candidate") != expected["candidate"]
                or not _is_valid_judge_response(response)
            ):
                continue
            if key in responses:
                duplicates.add(key)
                continue
            responses[key] = dict(response)
        for key in duplicates:
            responses.pop(key, None)
        return responses

    async def match_comment(self, golden_comment: str, candidate: str) -> dict:
        sequence = len(self._comparisons)
        expected = (
            self._expected[sequence]
            if sequence < len(self._expected)
            else {
                "golden_index": None,
                "candidate_index": None,
                "golden_comment": golden_comment,
                "golden_severity": None,
                "candidate": candidate,
            }
        )
        comparison = {
            "sequence": sequence,
            **expected,
        }
        prior_response = self._prior_responses.get(
            (expected.get("golden_index"), expected.get("candidate_index"))
        )
        if prior_response is not None:
            comparison["response"] = prior_response
            self._comparisons.append(comparison)
            return dict(prior_response)
        # Store before awaiting so concurrent calls retain the evaluator's
        # deterministic golden-major/candidate-minor ordering.
        self._comparisons.append(comparison)
        try:
            response = await self._judge.match_comment(golden_comment, candidate)
        except Exception as exc:
            comparison["response"] = {
                "error": str(exc),
                "exception_type": type(exc).__name__,
            }
            if self._checkpoint is not None:
                self._checkpoint(comparison)
            raise
        comparison["response"] = (
            dict(response)
            if isinstance(response, Mapping)
            else {"invalid_response": repr(response)}
        )
        if self._checkpoint is not None:
            self._checkpoint(comparison)
        return response

    @property
    def comparisons(self) -> list[dict[str, Any]]:
        return self._comparisons


def _is_valid_judge_response(response: Any) -> bool:
    if not isinstance(response, Mapping) or response.get("error") is not None:
        return False
    confidence = response.get("confidence")
    return (
        isinstance(response.get("match"), bool)
        and isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and 0 <= float(confidence) <= 1
    )


def _pairwise_audit_summary(
    evaluations: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    expected_pairs = matches = non_matches = errors = invalid = total_pairs = 0
    complete_prs = 0
    matched_goldens = matched_candidates = 0
    goldens_with_multiple_matches = candidates_with_multiple_matches = 0
    maximum_one_to_one_matches = 0
    total_golden = total_candidates = 0
    for evaluation in evaluations.values():
        expected = int(evaluation.get("expected_pairs", 0))
        comparisons = evaluation.get("comparisons") or []
        total_golden += int(evaluation.get("total_golden", 0))
        total_candidates += int(evaluation.get("total_candidates", 0))
        expected_pairs += expected
        total_pairs += len(comparisons)
        complete_prs += int(len(comparisons) == expected)
        match_edges: list[tuple[int, int]] = []
        for comparison in comparisons:
            response = comparison.get("response") or {}
            if response.get("error") is not None:
                errors += 1
            elif response.get("match") is True:
                matches += 1
                golden_index = comparison.get("golden_index")
                candidate_index = comparison.get("candidate_index")
                if isinstance(golden_index, int) and isinstance(candidate_index, int):
                    match_edges.append((golden_index, candidate_index))
            elif response.get("match") is False:
                non_matches += 1
            else:
                invalid += 1
        golden_counts = Counter(golden for golden, _candidate in match_edges)
        candidate_counts = Counter(candidate for _golden, candidate in match_edges)
        matched_goldens += len(golden_counts)
        matched_candidates += len(candidate_counts)
        goldens_with_multiple_matches += sum(
            count > 1 for count in golden_counts.values()
        )
        candidates_with_multiple_matches += sum(
            count > 1 for count in candidate_counts.values()
        )
        maximum_one_to_one_matches += _maximum_one_to_one_matches(match_edges)
    one_to_one_tp = maximum_one_to_one_matches
    one_to_one_fp = total_candidates - one_to_one_tp
    one_to_one_fn = total_golden - one_to_one_tp
    one_to_one_precision = one_to_one_tp / total_candidates if total_candidates else 0.0
    one_to_one_recall = one_to_one_tp / total_golden if total_golden else 0.0
    one_to_one_f1 = (
        2
        * one_to_one_precision
        * one_to_one_recall
        / (one_to_one_precision + one_to_one_recall)
        if one_to_one_precision + one_to_one_recall
        else 0.0
    )
    return {
        "n_pr": len(evaluations),
        "n_complete_pr": complete_prs,
        "expected_pairs": expected_pairs,
        "total_pairs": total_pairs,
        "matches": matches,
        "non_matches": non_matches,
        "errors": errors,
        "invalid_responses": invalid,
        # These are diagnostics only. Martian's official evaluator permits
        # many-to-many semantic matches and its precision/recall remains
        # unchanged. The topology makes judge overmatching visible instead of
        # silently folding it into the headline score.
        "matched_goldens": matched_goldens,
        "matched_candidates": matched_candidates,
        "goldens_with_multiple_matches": goldens_with_multiple_matches,
        "candidates_with_multiple_matches": candidates_with_multiple_matches,
        "maximum_one_to_one_matches": maximum_one_to_one_matches,
        # Stable supplement derived only from the complete boolean match
        # graph.  Keep this separate from Martian's official score: the
        # vendored evaluator may choose a different many-to-many assignment
        # when judge confidence/order changes, even if every match boolean is
        # unchanged.
        "one_to_one_tp": one_to_one_tp,
        "one_to_one_fp": one_to_one_fp,
        "one_to_one_fn": one_to_one_fn,
        "one_to_one_precision": one_to_one_precision,
        "one_to_one_recall": one_to_one_recall,
        "one_to_one_f1": one_to_one_f1,
    }


def _maximum_one_to_one_matches(edges: list[tuple[int, int]]) -> int:
    """Return maximum bipartite cardinality for diagnostic comparison only."""

    adjacency: dict[int, set[int]] = {}
    for golden_index, candidate_index in edges:
        adjacency.setdefault(golden_index, set()).add(candidate_index)

    candidate_owner: dict[int, int] = {}

    def augment(golden_index: int, seen: set[int]) -> bool:
        for candidate_index in sorted(adjacency.get(golden_index, ())):
            if candidate_index in seen:
                continue
            seen.add(candidate_index)
            owner = candidate_owner.get(candidate_index)
            if owner is None or augment(owner, seen):
                candidate_owner[candidate_index] = golden_index
                return True
        return False

    return sum(augment(golden_index, set()) for golden_index in sorted(adjacency))


def aggregate(evaluations: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Compute the official micro-averaged precision, recall, and F1."""

    tp = fp = fn = errors = candidates = golden = 0
    n_with_output = 0
    n_scored = 0
    for result in evaluations.values():
        if result.get("skipped"):
            continue
        n_scored += 1
        tp += int(result.get("tp", 0))
        fp += int(result.get("fp", 0))
        fn += int(result.get("fn", 0))
        errors += int(result.get("errors_count", 0))
        candidate_count = int(result.get("total_candidates", 0))
        candidates += candidate_count
        golden += int(result.get("total_golden", 0))
        n_with_output += int(candidate_count > 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n_pr": n_scored,
        "n_with_output": n_with_output,
        "total_candidates": candidates,
        "total_golden": golden,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "errors": errors,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _input_sha256(golden_comments: list[dict[str, Any]], candidates: list[str]) -> str:
    """Fingerprint exactly the ordered values consumed by evaluate_review."""

    payload = {
        "golden_comments": [
            {
                "comment": comment.get("comment"),
                "severity": comment.get("severity"),
            }
            for comment in golden_comments
        ],
        "candidates": candidates,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _resume_header_matches(
    previous: Mapping[str, Any],
    *,
    job_dir: Path,
    judge_metadata: Mapping[str, Any],
) -> bool:
    return previous.get("job_dir") == str(job_dir) and previous.get("judge") == dict(
        judge_metadata
    )


def _evaluation_is_reusable(
    result: Mapping[str, Any] | None,
    *,
    input_sha256: str,
    total_golden: int,
    total_candidates: int,
    allow_legacy_fingerprint: bool = False,
) -> bool:
    if not result or result.get("errors_count", 0) != 0:
        return False
    recorded_fingerprint = result.get("input_sha256")
    if recorded_fingerprint is None and not allow_legacy_fingerprint:
        return False
    return (
        recorded_fingerprint in {None, input_sha256}
        and int(result.get("total_golden", -1)) == total_golden
        and int(result.get("total_candidates", -1)) == total_candidates
    )


def _pairwise_audit_is_complete(
    audit: Mapping[str, Any] | None,
    *,
    golden_comments: list[dict[str, Any]],
    candidates: list[str],
    input_sha256: str,
) -> bool:
    """Require an exact, valid response for every current golden/candidate pair."""

    if not audit:
        return False
    recorded_fingerprint = audit.get("input_sha256")
    if recorded_fingerprint not in {None, input_sha256}:
        return False
    expected_pairs = len(golden_comments) * len(candidates)
    comparisons = audit.get("comparisons")
    if (
        audit.get("total_golden") != len(golden_comments)
        or audit.get("total_candidates") != len(candidates)
        or audit.get("expected_pairs") != expected_pairs
        or not isinstance(comparisons, list)
        or len(comparisons) != expected_pairs
    ):
        return False

    for sequence, comparison in enumerate(comparisons):
        if not isinstance(comparison, Mapping):
            return False
        candidate_index = sequence % len(candidates) if candidates else 0
        golden_index = sequence // len(candidates) if candidates else 0
        if (
            comparison.get("sequence") != sequence
            or comparison.get("golden_index") != golden_index
            or comparison.get("candidate_index") != candidate_index
            or comparison.get("golden_comment")
            != golden_comments[golden_index].get("comment")
            or comparison.get("golden_severity")
            != golden_comments[golden_index].get("severity")
            or comparison.get("candidate") != candidates[candidate_index]
        ):
            return False
        if not _is_valid_judge_response(comparison.get("response")):
            return False
    return True


def _pairwise_audit_ok(summary: Mapping[str, Any] | None) -> bool:
    if not summary:
        return False
    return (
        summary.get("n_complete_pr") == summary.get("n_pr")
        and summary.get("total_pairs") == summary.get("expected_pairs")
        and summary.get("errors") == 0
        and summary.get("invalid_responses") == 0
    )


def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def _manifest(job_dir: Path) -> dict[str, Any] | None:
    candidates = [
        job_dir / "run_manifest.json",
        job_dir.parent / "manifests" / f"{job_dir.name}.run.json",
    ]
    for path in candidates:
        try:
            value = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            return value
    return None


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-base-url")
    parser.add_argument("--judge-api-key-env", default="MARTIAN_API_KEY")
    parser.add_argument("--structured-output", action="store_true")
    parser.add_argument(
        "--pairwise-audit-output",
        type=Path,
        help=(
            "optional JSON output retaining every golden/candidate judge "
            "response, including non-matches"
        ),
    )
    parser.add_argument(
        "--benchmark-data",
        type=Path,
        default=BENCHMARK_DATA,
        help=(
            "golden file to score against. Defaults to Martian's. Point it at a "
            "benchmark100 golden file (see bm100/golden.py) to score that "
            "benchmark; the judge, the matching and the metrics are unchanged, "
            "only the goldens and their keys differ."
        ),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--watch-completed", action="store_true",
                        help="judge terminal trials as they finish; reuse pair cache")
    parser.add_argument("--poll-seconds", type=float, default=30)
    return parser.parse_args(argv)


async def score(args: argparse.Namespace) -> dict[str, Any]:
    job_dir = args.job_dir.expanduser().resolve()
    if not job_dir.is_dir():
        raise ValueError(f"job directory does not exist: {job_dir}")
    benchmark_data = Path(args.benchmark_data).expanduser().resolve()
    if not benchmark_data.is_file():
        raise ValueError(f"benchmark data does not exist: {benchmark_data}")

    api_key = os.environ.get(args.judge_api_key_env)
    if not api_key:
        raise ValueError(
            f"judge API key environment variable is unset: {args.judge_api_key_env}"
        )
    os.environ["MARTIAN_API_KEY"] = api_key
    if args.judge_model:
        os.environ["MARTIAN_MODEL"] = args.judge_model
    if args.judge_base_url:
        os.environ["MARTIAN_BASE_URL"] = args.judge_base_url

    judge_timeout = _configure_judge_timeout()
    print(f"judge call timeout: {judge_timeout}s per call", file=sys.stderr)

    from code_review_benchmark.step3_judge_comments import (  # noqa: PLC0415
        LLMJudge,
        evaluate_review,
    )

    benchmark = json.loads(benchmark_data.read_text())
    if getattr(args, "watch_completed", False):
        if not hasattr(args, "_completed_cache"):
            args._completed_cache = {}
        records, collection_summary = collect_completed_job(
            job_dir, golden_urls=set(benchmark), cache=args._completed_cache,
        )
        structured_candidates = {
            record["golden_url"]: review_to_candidates(record.get("review"))
            for record in records
        }
    else:
        structured_candidates = load_job_candidates(job_dir)
        records, collection_summary = collect_job(job_dir)
    candidates = {
        url: [candidate["text"] for candidate in items if candidate.get("text")]
        for url, items in structured_candidates.items()
    }
    expected_urls = set(benchmark)
    if getattr(args, "watch_completed", False):
        benchmark = {url: entry for url, entry in benchmark.items()
                     if url in structured_candidates}

    judge_metadata = {
        "model": os.environ.get("MARTIAN_MODEL", "openai/gpt-4o-mini"),
        "base_url": os.environ.get(
            "MARTIAN_BASE_URL", "https://api.withmartian.com/v1"
        ),
        "structured_output": args.structured_output,
    }

    evaluations: dict[str, dict[str, Any]] = {}
    if args.output.exists() and not args.force:
        try:
            previous = json.loads(args.output.read_text())
            if _resume_header_matches(
                previous,
                job_dir=job_dir,
                judge_metadata=judge_metadata,
            ):
                evaluations = previous.get("evaluations", {})
                if getattr(args, "watch_completed", False):
                    old = previous.get("collection", {}).get("input_receipts", {})
                    new = collection_summary["input_receipts"]
                    if any(new.get(url) != value for url, value in old.items()):
                        raise ValueError("Previously terminal judge inputs changed")
        except (OSError, json.JSONDecodeError):
            pass

    pairwise_evaluations: dict[str, dict[str, Any]] = {}
    if (
        args.pairwise_audit_output
        and args.pairwise_audit_output.exists()
        and not args.force
    ):
        try:
            previous_audit = json.loads(args.pairwise_audit_output.read_text())
            if _resume_header_matches(
                previous_audit,
                job_dir=job_dir,
                judge_metadata=judge_metadata,
            ):
                pairwise_evaluations = previous_audit.get("evaluations", {})
        except (OSError, json.JSONDecodeError):
            pass

    from ..runners.mixed_pool import SMOKE_REASON
    from .judge_http import RecordedJudgeClient
    from .judge_runtime import LimitedJudge, PairJournal

    run_manifest = _manifest(job_dir)
    smoke = isinstance(run_manifest, Mapping) and run_manifest.get(
        "nonstandard_reason"
    ) == SMOKE_REASON
    request_receipts = args.output.with_suffix(".requests.jsonl")
    judge = LimitedJudge(
        LLMJudge(structured_output=args.structured_output,
                 http_client=RecordedJudgeClient(request_receipts)),
        Path(os.environ.get("LEGO_REVIEW_STATE", PROJECT_ROOT /
                            "benchmark_eval/martian_bench/results/eval_runs"))
        / ".judge_requests",
        per_shard=1 if smoke else 2,
    )
    journal = None
    if args.pairwise_audit_output:
        journal = PairJournal(
            args.pairwise_audit_output.with_suffix(".progress.jsonl"),
            {"job_dir": str(job_dir), "judge": judge_metadata},
        )
    manifest_judge = (
        run_manifest.get("judge") if isinstance(run_manifest, Mapping) else None
    )
    if isinstance(manifest_judge, Mapping) and manifest_judge.get("runs", 1) != 1:
        raise ValueError("run manifest violates single-pass judge policy")

    def payload() -> dict[str, Any]:
        audit_summary = (
            _pairwise_audit_summary(pairwise_evaluations)
            if args.pairwise_audit_output
            else None
        )
        return {
            "schema_version": 2,
            "job": job_dir.name,
            "job_dir": str(job_dir),
            "run_manifest": run_manifest,
            "collection": collection_summary,
            # Which goldens produced this score. A job can be scored against
            # several golden files (Martian's, or benchmark100 under each
            # rendering and selection), and the resulting score files are
            # otherwise indistinguishable.
            "benchmark_data": {
                "path": str(benchmark_data),
                "sha256": hashlib.sha256(benchmark_data.read_bytes()).hexdigest(),
                "n_entries": len(benchmark),
                "n_goldens": sum(
                    len(entry.get("golden_comments") or [])
                    for entry in benchmark.values()
                ),
            },
            "judge": judge_metadata,
            "request_receipts": [{
                "path": str(request_receipts),
                "sha256": hashlib.sha256(request_receipts.read_bytes()).hexdigest()
                if request_receipts.exists() else None,
            }],
            "judge_policy": {
                "runs": CANONICAL_JUDGE_RUNS,
                "pairwise_audit_reuses_same_pass": True,
            },
            "summary": aggregate(evaluations),
            "pairwise_audit": audit_summary,
            "evaluations": evaluations,
            "incremental": {
                "enabled": bool(getattr(args, "watch_completed", False)),
                "ready_prs": len(benchmark), "expected_prs": len(expected_urls),
                "complete": set(benchmark) == expected_urls,
            },
        }

    def pairwise_payload() -> dict[str, Any]:
        return {
            "schema_version": 2,
            "job": job_dir.name,
            "job_dir": str(job_dir),
            "score_output": str(args.output),
            "judge": judge_metadata,
            "judge_policy": {
                "runs": CANONICAL_JUDGE_RUNS,
                "pairwise_audit_reuses_same_pass": True,
            },
            "summary": _pairwise_audit_summary(pairwise_evaluations),
            "evaluations": pairwise_evaluations,
        }

    for index, (golden_url, entry) in enumerate(benchmark.items(), 1):
        prior = evaluations.get(golden_url)
        prior_audit = pairwise_evaluations.get(golden_url)
        golden_comments = entry.get("golden_comments") or []
        review_candidates = candidates.get(golden_url, [])
        input_sha256 = _input_sha256(golden_comments, review_candidates)
        audit_complete = (
            _pairwise_audit_is_complete(
                prior_audit,
                golden_comments=golden_comments,
                candidates=review_candidates,
                input_sha256=input_sha256,
            )
            if args.pairwise_audit_output
            else False
        )
        if _evaluation_is_reusable(
            prior,
            input_sha256=input_sha256,
            total_golden=len(golden_comments),
            total_candidates=len(review_candidates),
            # A complete pair audit proves the exact legacy inputs even when
            # old score files predate stored fingerprints.
            allow_legacy_fingerprint=audit_complete,
        ) and (not args.pairwise_audit_output or audit_complete):
            prior["input_sha256"] = input_sha256
            if prior_audit is not None:
                prior_audit["input_sha256"] = input_sha256
            continue
        audit_judge = None
        evaluation_judge = judge
        if args.pairwise_audit_output:
            prior_comparisons = (
                prior_audit.get("comparisons")
                if isinstance(prior_audit, Mapping)
                and prior_audit.get("input_sha256") in {None, input_sha256}
                and prior_audit.get("total_golden") == len(golden_comments)
                and prior_audit.get("total_candidates") == len(review_candidates)
                and isinstance(prior_audit.get("comparisons"), list)
                else []
            )
            prior_comparisons = journal.prior(
                golden_url, input_sha256, golden_comments, review_candidates,
                prior_comparisons,
            )
            audit_judge = _PairwiseAuditJudge(
                judge,
                golden_comments,
                review_candidates,
                prior_comparisons,
                checkpoint=lambda comparison: journal.checkpoint(
                    golden_url, input_sha256, comparison,
                ),
            )
            evaluation_judge = audit_judge
        result = await evaluate_review(
            evaluation_judge,
            golden_comments,
            review_candidates,
        )
        result["input_sha256"] = input_sha256
        evaluations[golden_url] = result
        _atomic_write(args.output, payload())
        if args.pairwise_audit_output and audit_judge is not None:
            pairwise_evaluations[golden_url] = {
                "total_golden": len(golden_comments),
                "total_candidates": len(review_candidates),
                "expected_pairs": len(golden_comments) * len(review_candidates),
                "comparisons": audit_judge.comparisons,
                "input_sha256": input_sha256,
            }
            _atomic_write(args.pairwise_audit_output, pairwise_payload())
        print(
            f"[{index}/{len(benchmark)}] {golden_url} "
            f"candidates={len(review_candidates)}",
            file=sys.stderr,
        )

    final = payload()
    _atomic_write(args.output, final)
    if args.pairwise_audit_output:
        _atomic_write(args.pairwise_audit_output, pairwise_payload())
    return final


async def watch_score(args: argparse.Namespace) -> dict[str, Any]:
    """Poll completed inputs; successful pair decisions survive every pass."""
    if not 1 <= args.poll_seconds <= 300:
        raise ValueError("poll-seconds must be between 1 and 300")
    last_progress = time.monotonic()
    previous = None
    while True:
        result = await score(args)
        progress = result["incremental"]
        audit = result.get("pairwise_audit") or {}
        signature = (progress["ready_prs"], audit.get("matches", 0),
                     audit.get("non_matches", 0))
        if signature != previous:
            previous, last_progress = signature, time.monotonic()
        elif time.monotonic() - last_progress >= 3 * 3600:
            raise ValueError("Incremental judge made no progress for three hours")
        print(f"incremental judge: {progress['ready_prs']}/"
              f"{progress['expected_prs']} ready; "
              f"errors={result['summary']['errors']}", flush=True)
        if progress["complete"]:
            return result
        await asyncio.sleep(args.poll_seconds)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = asyncio.run(watch_score(args) if args.watch_completed else score(args))
    except (OSError, ValueError) as exc:
        print(f"score_job: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    if result["summary"]["errors"]:
        print(
            "score_job: judge comparisons failed; metrics are incomplete and "
            "must not be reported",
            file=sys.stderr,
        )
        return 3
    if args.pairwise_audit_output and not _pairwise_audit_ok(
        result.get("pairwise_audit")
    ):
        print(
            "score_job: pairwise audit is incomplete or contains invalid responses",
            file=sys.stderr,
        )
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
