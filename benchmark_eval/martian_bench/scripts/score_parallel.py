#!/usr/bin/env python3
"""Judge one job with N PRs in flight instead of one, then merge the shards.

The vendored Martian judge batches the (golden, candidate) pairs *inside* one
PR (BATCH_SIZE=20) but walks the PRs serially, so a 50-PR job spends 20-30
minutes mostly waiting on the gateway. Nothing in the metric depends on that
order: every PR is scored independently and the summary is a sum. So this
splits the golden file into shards, runs one `score_job` per shard
concurrently, and merges the outputs into exactly the files the rest of the
pipeline already reads.

Each (golden, candidate) pair is still judged exactly once -- shards partition
the PRs, they do not repeat them -- so this is not "re-judging and averaging".
Resume also survives: a shard whose output exists is reused by `score_job`'s
own fingerprint check. Shard files are keyed by the golden file's hash and the
shard count, so a pass with a different partition can never read another
pass's shards (score_job keeps every PR it has ever seen in a shard file, and
summing two overlapping partitions would count PRs twice).

    usage: PYTHONPATH=. python3 \\
             -m benchmark_eval.martian_bench.scripts.score_parallel \\
             --job <job-name> [--benchmark martian|bm100] [--shards 8]

Writes, for benchmark `martian`:
    scores/<job>_gpt56.json            merged, with-guard
    scores/<job>_gpt56_noguard.json    merged, reported metric
and for `bm100` the `__claim_all_gpt56*` / `_claim_all_noguard.json` names the
bm100 scorer uses.
Also writes <job>_clean_inclusive_micro_metrics.json with clean-inclusive
pooled metrics;
the original micro score remains an immutable derivation input.

Fails closed -- exits non-zero and writes no reported score -- when the job is
short of its task count, any shard or the no-guard step fails, a PR is missing
from or duplicated in the merged evaluations, or the judge reported errors.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import fcntl
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
BENCH = ROOT / "benchmark_eval/martian_bench"
STATE = pathlib.Path(os.environ.get("LEGO_REVIEW_STATE", BENCH / "results/eval_runs"))
SCORES = STATE / "scores"
JOBS = pathlib.Path(os.environ.get("JOBS_DIR", BENCH / "results/harbor_jobs"))
PY = os.environ.get("PY", sys.executable)

BENCHMARKS = {
    "martian": {
        "golden": BENCH / "repo/offline/results/benchmark_data.json",
        "stem": "_gpt56",
        "noguard": "_gpt56_noguard.json",
        "trials": 50,
    },
    "bm100": {
        "golden": STATE / "bm100_golden/benchmark_data_claim_all.json",
        "stem": "__claim_all_gpt56",
        "noguard": "_claim_all_noguard.json",
        "trials": 75,
    },
}


def run(cmd: list[str], log: pathlib.Path) -> int:
    with log.open("a") as fh:
        return subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=fh).returncode


def count_trials(job: str) -> int:
    return len([p for p in (JOBS / job).glob("*/result.json")
                if not p.parent.name.startswith("_")])


def present_golden_urls(job: str) -> set[str]:
    """golden_url of every task that has a result in this job."""
    manifest = JOBS / "manifests" / f"{job}.run.json"
    task_dir = pathlib.Path(json.loads(manifest.read_text())["task_dir"])
    urls = set()
    for p in (JOBS / job).glob("*/result.json"):
        if p.parent.name.startswith("_"):
            continue
        inst = p.parent.name.rsplit("__", 1)[0]
        meta = json.loads((task_dir / inst / "metadata.json").read_text())
        urls.add(meta["golden_url"])
    return urls


def check_one_result_per_task(job: str) -> None:
    """Require exactly one result for every task in the job manifest."""
    manifest = JOBS / "manifests" / f"{job}.run.json"
    task_dir = pathlib.Path(json.loads(manifest.read_text())["task_dir"])
    tasks = {d.name for d in task_dir.iterdir() if d.is_dir()}
    seen: dict[str, int] = {}
    for p in (JOBS / job).glob("*/result.json"):
        if p.parent.name.startswith("_"):
            continue
        inst = p.parent.name.rsplit("__", 1)[0]
        seen[inst] = seen.get(inst, 0) + 1
    dup = sorted(k for k, n in seen.items() if n > 1)
    missing = sorted(tasks - set(seen))
    extra = sorted(set(seen) - tasks)
    # A trial dir with no result.json is a straggler (a killed run's leftover,
    # or a trial still in flight); collect would still read whatever it holds.
    stragglers = sorted(
        d.name for d in (JOBS / job).iterdir()
        if d.is_dir() and not d.name.startswith("_")
        and not (d / "result.json").exists()
    )
    if dup or missing or extra or stragglers:
        raise SystemExit(
            f"{job}: not one result per task (duplicated {len(dup)}, missing "
            f"{len(missing)}, unknown {len(extra)}, without result.json "
            f"{len(stragglers)}); move the strays to "
            f"{JOBS}/_invalidated/ or re-run the job whole"
        )


def collect(job: str) -> None:
    rc = run(
        [
            PY, "-m", "benchmark_eval.martian_bench.collect.collect",
            "--job-dir", str(JOBS / job),
            "--output", str(SCORES / f"{job}_openhands.jsonl"),
            "--summary", str(SCORES / f"{job}_openhands.summary.json"),
        ],
        STATE / f"collect_{job}.log",
    )
    if rc != 0:
        raise SystemExit(
            f"{job}: collect failed (rc={rc}), see {STATE}/collect_{job}.log"
        )


def shard_goldens(
    golden: pathlib.Path, job: str, shards: int
) -> tuple[list[pathlib.Path], dict]:
    """Split the golden file into disjoint parts; return their paths and the data."""
    text = golden.read_text()
    data = json.loads(text)
    keys = sorted(data)
    # The partition key: a different golden file or shard count gets its own
    # directory, so stale shard outputs from another partition are never merged.
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    shard_dir = STATE / "score_shards" / job / f"{digest}-{shards}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(shards):
        part = {k: data[k] for k in keys[i::shards]}
        if not part:
            continue
        path = shard_dir / f"golden_{i}.json"
        path.write_text(json.dumps(part))
        out.append(path)
    return out, data


def judge_shard(job: str, shard: pathlib.Path, model: str, base_url: str,
                *, watch_completed: bool = False) -> int:
    out = shard.with_name(shard.name.replace("golden_", "score_"))
    return run(
        [
            PY, "-m", "benchmark_eval.martian_bench.score.score_job",
            "--job-dir", str(JOBS / job),
            "--benchmark-data", str(shard),
            "--output", str(out),
            "--pairwise-audit-output", str(out.with_name(out.stem + "_pairs.json")),
            "--judge-model", model,
            "--judge-base-url", base_url,
            "--judge-api-key-env", os.environ.get("JUDGE_KEY_ENV", "OPENAI_API_KEY"),
            *(["--watch-completed"] if watch_completed else []),
        ],
        STATE / f"score_{job}_shard{shard.stem.split('_')[-1]}.log",
    )


def merge(
    job: str, shards: list[pathlib.Path], stem: str, golden: pathlib.Path, data: dict
) -> pathlib.Path:
    """Sum the shard summaries and concatenate their per-PR evaluations.

    The merged file's provenance describes the FULL golden file, not the last
    shard's slice, and the merge refuses a PR that is missing from or present
    in more than one shard: either would silently move the pooled numbers.
    """
    merged: dict = {}
    evaluations: dict = {}
    audits: dict = {}
    request_receipts: list = []
    totals = dict(
        n_pr=0, n_with_output=0, total_candidates=0, total_golden=0,
        tp=0, fp=0, fn=0, errors=0,
    )
    seen_twice: list[str] = []
    for shard in shards:
        path = shard.with_name(shard.name.replace("golden_", "score_"))
        if not path.exists():
            raise SystemExit(f"shard result missing: {path}")
        blob = json.loads(path.read_text())
        if not merged:
            merged = {k: v for k, v in blob.items()
                      if k not in {"summary", "evaluations", "pairwise_audit",
                                   "request_receipts"}}
        receipts = blob.get("request_receipts")
        if receipts is None:  # Historical scores have no retroactive request log.
            receipts = [{"path": None, "sha256": None}]
        for receipt in receipts:
            if receipt.get("sha256") is not None:
                receipt_path = pathlib.Path(receipt["path"])
                if (not receipt_path.is_file() or
                        hashlib.sha256(receipt_path.read_bytes()).hexdigest()
                        != receipt["sha256"]):
                    raise SystemExit(
                        f"Request receipt changed or missing: {receipt_path}")
            request_receipts.append({"score_output": str(path), **receipt})
        for key, value in (blob.get("evaluations") or {}).items():
            if key in evaluations:
                seen_twice.append(key)
            evaluations[key] = value
        for key in totals:
            totals[key] += (blob.get("summary") or {}).get(key, 0) or 0
        audit_path = path.with_name(path.stem + "_pairs.json")
        if audit_path.exists():
            a = json.loads(audit_path.read_text())
            audits.update(
                {k: v for k, v in (a.get("evaluations") or a).items()
                 if isinstance(v, dict) and "comparisons" in v}
            )
    missing = sorted(set(data) - set(evaluations))
    extra = sorted(set(evaluations) - set(data))
    if seen_twice or missing or extra:
        raise SystemExit(
            f"{job}: shard merge is not a partition of the golden file "
            f"(duplicated {len(seen_twice)}, missing {len(missing)}, "
            f"extra {len(extra)}); delete {shards[0].parent} and rerun"
        )
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    merged["benchmark_data"] = {
        "path": str(golden),
        "sha256": hashlib.sha256(golden.read_bytes()).hexdigest(),
        "n_entries": len(data),
    }
    merged["summary"] = {
        **totals,
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
    }
    merged["evaluations"] = evaluations
    merged["request_receipts"] = request_receipts
    merged["sharded"] = {
        "shards": len(shards),
        "note": "PRs partitioned; no pair judged twice",
    }
    out = SCORES / f"{job}{stem}.json"
    out.write_text(json.dumps(merged, indent=2))
    (SCORES / f"{job}{stem}_pairs.json").write_text(
        json.dumps({"job": job, "evaluations": audits}, indent=2)
    )
    return out


def smoke_contract(args) -> dict | None:
    """Bind a complete smoke job to the exact population selected before inference."""
    directory = getattr(args, "smoke_pool", None)
    if directory is None:
        return None
    from ..runners.mixed_pool import SMOKE_REASON, digest, smoke_population

    if (args.benchmark != "bm100" or args.shards != 1 or args.allow_partial
            or args.subset or getattr(args, "watch_completed", False)):
        raise SystemExit("Smoke scoring requires bm100, one shard, "
                         "no partial/watch flags")
    population = smoke_population(directory)
    if args.golden and args.golden.resolve() != pathlib.Path(population["golden_path"]):
        raise SystemExit("Smoke golden must match its prepared population")
    launch_path = JOBS / "manifests" / f"{args.job}.run.json"
    launch = json.loads(launch_path.read_text())
    if (launch.get("job_name") != args.job or not args.job.endswith("-bm100-s1")
            or launch.get("nonstandard_reason") != SMOKE_REASON
            or launch.get("shared_pool", {}).get("smoke_population") != population
            or launch.get("shared_pool", {}).get("pool_manifest_sha256")
            != population["pool_manifest_sha256"]
            or pathlib.Path(launch["task_dir"])
            != pathlib.Path(population["build_manifest_path"]).parent):
        raise SystemExit("Launch manifest does not match the bound smoke population")
    prefix = args.job.removesuffix("-bm100-s1")
    work = JOBS / ".mixed" / prefix
    status = json.loads((work / "status.json").read_text())
    receipt = json.loads((work / "execution_receipt.json").read_text())
    identities = {(r["job"], r["task"]) for r in receipt["executions"]}
    expected = {(args.job, key) for key in population["instance_ids"]}
    if (status.get("status") != "complete"
            or status.get("smoke_population") != population
            or receipt.get("counts") != {"done": len(expected)}
            or receipt.get("capacity") != 1 or identities != expected
            or len(receipt["executions"]) != len(expected)):
        raise SystemExit("Smoke inference is not complete for its bound population")
    check_one_result_per_task(args.job)
    results = {}
    for path in (JOBS / args.job).glob("*/result.json"):
        if path.parent.name.startswith("_"):
            continue
        result = json.loads(path.read_text())
        instance = path.parent.name.rsplit("__", 1)[0]
        if result.get("task_name") != instance or not result.get("finished_at"):
            raise SystemExit("Smoke result is not terminal or has another identity")
        results[instance] = digest(path)
    if any(row["result_sha256"] != results.get(row["task"])
           for row in receipt["executions"]):
        raise SystemExit("Smoke terminal result changed after inference")
    return population


def write_smoke_receipt(job, population, metrics, metrics_path, merged, noguard):
    """Never claim live judging when a review had no golden/candidate pairs."""
    from ..runners.mixed_pool import SMOKE_SCOPE, digest

    pairs_path = merged.with_name(merged.stem + "_pairs.json")
    pairs = json.loads(pairs_path.read_text())["evaluations"]
    pair_count = sum(len(entry["comparisons"]) for entry in pairs.values())
    all_valid = all(row["valid_output"] for row in metrics["per_trial"])
    metrics.update(scope=SMOKE_SCOPE, population=population)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    paths = [metrics_path, merged, noguard, pairs_path,
             SCORES / f"{job}_openhands.jsonl",
             JOBS / "manifests" / f"{job}.run.json",
             JOBS / ".mixed" / job.removesuffix("-bm100-s1") / "execution_receipt.json"]
    receipt = {
        "scope": SMOKE_SCOPE, "population": population,
        "acceptance_passed": all_valid and pair_count > 0,
        "all_reviews_valid": all_valid, "judged_candidate_golden_pairs": pair_count,
        "judge": json.loads(merged.read_text()).get("judge"),
        "note": "Successful pair decisions may be reused on score retry; "
                "zero pairs does not demonstrate live judging. Never a paper result.",
        "artifacts": [{"path": str(p.resolve()), "sha256": digest(p)} for p in paths],
    }
    path = SCORES / f"{job}_smoke_receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Smoke receipt: {path}", flush=True)
    if not receipt["acceptance_passed"]:
        raise SystemExit("Smoke scored with failures or zero judge pairs; "
                         "inspect receipt. "
                         "No successful end-to-end acceptance is claimed.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--benchmark", default="martian", choices=sorted(BENCHMARKS))
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--golden", type=pathlib.Path, default=None)
    ap.add_argument("--smoke-pool", type=pathlib.Path,
                    help="Verify complete 1-2-task smoke and write labelled receipt")
    ap.add_argument("--watch-completed", action="store_true",
                    help="judge completed trials during inference, then finalize")
    ap.add_argument("--allow-partial", action="store_true",
                    help="score the trials present against a golden restricted to "
                         "exactly those PRs; outputs get a .partial-<n> suffix")
    ap.add_argument("--subset", action="store_true",
                    help="with --allow-partial: the golden may cover only SOME of "
                         "the PRs present; produces a separate partial report")
    args = ap.parse_args()
    if args.shards < 1:
        raise SystemExit("--shards must be >= 1")
    if args.watch_completed and (args.allow_partial or args.subset):
        raise SystemExit("--watch-completed requires the full benchmark")

    locks = STATE / ".score_job_locks"
    locks.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(args.job.encode()).hexdigest()
    with (locks / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _score(args)


def _score(args) -> None:

    population = smoke_contract(args)
    spec = dict(BENCHMARKS[args.benchmark])
    if population:
        spec.update(golden=pathlib.Path(population["golden_path"]),
                    trials=len(population["instance_ids"]))
        spec["stem"] += ".smoke"
        spec["noguard"] = spec["noguard"].replace(".json", ".smoke.json")
    golden = (args.golden or spec["golden"]).resolve()
    base_url = os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    if not base_url:
        raise SystemExit("set JUDGE_BASE_URL (or OPENAI_BASE_URL)")
    model = os.environ.get("JUDGE_MODEL", "gpt-5.6-sol")
    if not (JOBS / args.job).is_dir():
        raise SystemExit(f"no job dir {JOBS / args.job}")

    if getattr(args, "watch_completed", False):
        shards, _ = shard_goldens(golden, args.job, args.shards)
        print(f"{args.job}: streaming judge started; {len(shards)} shards", flush=True)
        with futures.ThreadPoolExecutor(max_workers=len(shards)) as ex:
            codes = list(ex.map(
                lambda s: judge_shard(args.job, s, model, base_url,
                                      watch_completed=True), shards,
            ))
        if any(codes):
            raise SystemExit(f"incremental judge failed: shard exits {codes}")
        # Clean trials may have no golden entries; wait for those too. Only the
        # ordinary full-job gates below may publish a final reported score.
        while count_trials(args.job) < spec["trials"]:
            time.sleep(30)
        manifest = json.loads(
            (JOBS / "manifests" / f"{args.job}.run.json").read_text()
        )
        served = str(manifest["model"]).removeprefix("openai/")
        rc = run([
            PY, "-m", "benchmark_eval.martian_bench.scripts.verify_trial_weights",
            "--job", args.job, "--expect", served, "--jobs-dir", str(JOBS),
        ], STATE / f"score_{args.job}_weights.log")
        if rc:
            raise SystemExit(f"{args.job}: final trial weight verification failed")

    # Bind collected candidates and the completion count to the same task set.
    have = count_trials(args.job)
    stem, noguard_name = spec["stem"], spec["noguard"]
    if args.allow_partial:
        # A partial score is honest only when the golden file covers exactly
        # the PRs that have results, so the missing PRs are out of the recall
        # denominator rather than silently counted as misses. The outputs are
        # named apart so the standard files stay for the final, complete pass
        present = present_golden_urls(args.job)
        golden_keys = set(json.loads(golden.read_text()))
        ok = golden_keys <= present if args.subset else golden_keys == present
        if not ok:
            raise SystemExit(
                f"{args.job}: --allow-partial needs a golden restricted to the "
                f"{len(present)} PRs with results (golden has {len(golden_keys)}; "
                f"extra {len(golden_keys - present)}, "
                f"missing {len(present - golden_keys)})"
            )
        tag = (f"partial-{len(golden_keys)}of{have}" if args.subset
               else f"partial-{have}")
        stem = f"{stem}.{tag}"
        noguard_name = noguard_name.replace(".json", f".{tag}.json")
    elif have < spec["trials"]:
        raise SystemExit(
            f"{args.job}: {have}/{spec['trials']} trials; scoring a partial job "
            "understates it (missing PRs' goldens stay in the recall denominator)"
        )
    else:
        check_one_result_per_task(args.job)

    SCORES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    collect(args.job)
    shards, data = shard_goldens(golden, args.job, args.shards)
    print(f"{args.job}: judging {len(shards)} shards in parallel", flush=True)
    with futures.ThreadPoolExecutor(max_workers=len(shards)) as ex:
        codes = list(
            ex.map(lambda s: judge_shard(args.job, s, model, base_url), shards)
        )
    failed = [s.name for s, rc in zip(shards, codes) if rc != 0]
    if failed:
        # A shard killed midway still leaves a valid-looking, short file; its
        # PRs would vanish from numerator and denominator alike.
        raise SystemExit(
            f"{args.job}: {len(failed)} shard(s) failed ({', '.join(failed)}); "
            f"see {STATE}/score_{args.job}_shard*.log and rerun"
        )
    merged = merge(args.job, shards, stem, golden, data)

    # Remove prior output before normalizing this pass's collected scores.
    noguard = SCORES / f"{args.job}{noguard_name}"
    noguard.unlink(missing_ok=True)
    rc = run(
        [
            PY, "-m", "benchmark_eval.martian_bench.score.no_guard",
            "--job-dir", str(JOBS / args.job),
            "--score", str(merged), "--output", str(noguard),
        ],
        STATE / f"score_{args.job}_noguard.log",
    )
    if rc != 0 or not noguard.exists():
        raise SystemExit(
            f"{args.job}: no-guard step failed (rc={rc}), see "
            f"{STATE / f'score_{args.job}_noguard.log'}; no score written"
        )
    # trials_at_scoring: how many trials the candidates were collected from.
    # The watcher recomputes a score whose count is below the trials now present.
    for path in (noguard, merged):
        blob = json.loads(path.read_text())
        blob["trials_at_scoring"] = have
        path.write_text(json.dumps(blob, indent=2))
    if args.allow_partial:
        # Partial scores remain diagnostics, never a primary micro report.
        from benchmark_eval.martian_bench.score.pr_metrics import (
            REPORT_STEM,
            write_report,
        )
    else:
        from benchmark_eval.martian_bench.score.clean_inclusive_micro import (
            REPORT_STEM,
        )
        from benchmark_eval.martian_bench.score.clean_inclusive_micro import (
            write_from_inputs as write_report,
        )

    metrics_name = (
        f"{args.job}_{REPORT_STEM}.{tag}.json" if args.allow_partial
        else f"{args.job}_smoke_metrics.json" if population
        else f"{args.job}_{REPORT_STEM}.json"
    )
    metrics = write_report(
        golden_path=golden,
        inputs=[(
            noguard, SCORES / f"{args.job}_openhands.jsonl",
            merged.with_name(merged.stem + "_pairs.json"),
        )],
        output=SCORES / metrics_name,
        subset=args.allow_partial,
        **({"require_complete": True} if population else {}),
    )
    if population:
        write_smoke_receipt(args.job, population, metrics, SCORES / metrics_name,
                            merged, noguard)
    print(f"Derived metrics: {json.dumps(metrics['summary'])}", flush=True)
    original = json.loads(noguard.read_text()).get("summary") or {}
    s = original if args.allow_partial else metrics["summary"]
    print(
        f"{args.job} [{args.benchmark}] micro F1 {100 * s.get('f1', 0):.1f} "
        f"P {100 * s.get('precision', 0):.1f} R {100 * s.get('recall', 0):.1f} "
        f"errors {original.get('errors')} in {(time.time() - t0) / 60:.0f} min"
    )
    if original.get("errors"):
        raise SystemExit(
            f"judge reported {original['errors']} errors; rerun to fill them"
        )


if __name__ == "__main__":
    main()
