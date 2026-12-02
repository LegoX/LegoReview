"""Attach bound judgments and deterministic clean verdicts to trajectory Parquet.

Writes judge_status, judge_score, judge_pass and judge_reason.
The same admission rule is used by admit_trajectories.py. Reference and report
fingerprints must agree with the input dataset before an annotation is written.
Rows without verified supervision are counted in judge_stats.json.

Use --think-usage to partition data into with_think and no_think subsets."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from trajectory_judge_lib import (  # noqa: E402
    ADMISSION_POLICY,
    DEFECT_ADMISSION_RULE,
    clean_admitted,
    defect_admitted,
)
from trajectory_judgements import (  # noqa: E402
    load_current_judgements,
    require_matching_trial,
    trial_identity,
)

NEW = ("judge_status", "judge_score", "judge_pass", "judge_reason")
TYPES = {"judge_status": "string", "judge_score": "int64",
         "judge_pass": "bool", "judge_reason": "string"}
#: Columns the release does not carry: conversion metadata,
#: duplicate fields and per-run constants.
DROP_COLUMNS = (
    "gt_severity",
    "tqs_score",  # Crafter scores are separate from judge admission.
    "merged_name",      # == trial_id in every row
    "defect_class",     # == task_type in every row
    "source_job",       # == node in every row
    "reasoning_mode", "version", "crafter_ok",  # constants
    "crafter_skip_reason",  # always null once unconvertible rows are dropped
    "trial_dir",        # a path on a machine nobody else can reach
    "batch", "node",    # which production run: provenance, kept in judge_stats
    "meta_info",        # one constant blob per subset, plus a copy of instance_id
    "review_status",    # the exporter's validity flag; the release's is judge_status
    "n_findings",       # len(review.findings)
)
#: Rows removed from the release rather than published with a status: a
#: trajectory that reviewed a snapshot other than the one the ground truth is
#: anchored on (or one that cannot be established), and a trajectory rolled
#: out on the other route.  Neither can be judged, now or later; the pull
#: request is rolled out again on the current instance instead.
DROP_STATUSES = ("snapshot_mismatch", "snapshot_unverified", "route_mismatch",
                 "no_supervision", "outside_pool", "instance_excluded",
                 "judge_failed", "label_rejected", "label_pending")
STATUS_REASON = {
    "no_supervision": ("labelled, but the pull request carries no "
                       "behaviour-supported defect at the reviewed snapshot: "
                       "nothing to judge against"),
    "snapshot_mismatch": ("the trajectory reviewed a later snapshot than the "
                          "first reviewed one the ground truth is anchored on: "
                          "not judged; the instance is rolled out again"),
    "snapshot_unverified": ("which snapshot the trajectory reviewed cannot be "
                            "established: not judged"),
    "label_rejected": ("the classifier's label for this pull request failed "
                       "the verifier: no ground truth"),
    "label_pending": "the pull request has not been labelled yet",
    "instance_excluded": ("the instance was cut from the release (diff too large "
                          "or binary): its ground truth exists but it is not "
                          "rolled out or judged"),
    "judge_failed": "the judge call failed after its retries: re-run to fill",
    "route_mismatch": ("the trajectory was rolled out on the other route (clean "
                       "task on a defect-route pull request, or the reverse): no "
                       "ground truth of its kind"),
    "outside_pool": ("the pull request is not in the frozen episode pool: it "
                     "will never be labelled"),
}


def git_sha() -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"],
                              cwd=Path(__file__).resolve().parents[2],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def empty(status: str, gt: str) -> dict:
    return {"judge_status": status, "judge_score": None,
            "judge_pass": None, "judge_reason": STATUS_REASON[status]}


def load_judgements(paths: list[Path], threshold: int,
                    gates: dict[str, dict], gt: str,
                    failed: set[str] | None = None) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    selected: dict[str, dict] = {}
    for path in paths:
        for tid, row in load_current_judgements(path).items():
            if tid in selected and selected[tid] != row:
                raise ValueError(f"Conflicting judgement files for {tid}")
            selected[tid] = row
    for r in selected.values():
        if r.get("result") is None:
            rows.pop(r["trial_id"], None)
            if failed is not None:
                failed.add(r["trial_id"])
            continue
        if failed is not None:
            failed.discard(r["trial_id"])
        gate = gates.get(r["trial_id"]) or {}
        if not gate:
            raise ValueError(f"Missing gate for trial {r['trial_id']}")
        require_matching_trial(gate, r)
        tier = r["severity"]
        score = r["result"]["score"]
        rows[r["trial_id"]] = {
            "_trial_sha256": gate.get("trial_sha256"),
            "_slug": r["slug"],
            "judge_status": "judged",
            "judge_score": score,
            "judge_pass": defect_admitted(tier, score, gate, threshold),
            "judge_reason": str(
                r["result"].get("score_reason") or "")[:600],
        }
    return rows


def read_ids(path: Path | None) -> set[str]:
    out: set[str] = set()
    if path is None:
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.add(json.loads(line)["instance_id"] if line.startswith("{")
                    else line)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--judgements", type=Path, nargs="+", required=True)
    ap.add_argument("--gates", type=Path, required=True)
    ap.add_argument("--no-supervision", type=Path,
                    help="instance ids whose pull request was labelled but "
                         "carries no behaviour-supported defect at the reviewed "
                         "snapshot: marked no_supervision, never judged")
    ap.add_argument("--snapshot-mismatch", type=Path,
                    help="instance ids whose review_commit is not "
                         "the first reviewed snapshot: their trials are marked "
                         "snapshot_mismatch and not judged")
    ap.add_argument("--defect-route", type=Path,
                    help="instance ids the reference set puts on "
                         "the defect route (every labelled defect-route pull "
                         "request); a clean-task trial on one of them is a "
                         "route mismatch")
    ap.add_argument("--clean-route", type=Path,
                    help="instance ids on the clean route; a defect-task trial "
                         "on one of them is a route mismatch")
    ap.add_argument("--snapshot-unverified", type=Path,
                    help="instance ids whose reviewed snapshot cannot be "
                         "established: marked snapshot_unverified, not judged")
    ap.add_argument("--instance-excluded", type=Path,
                    help="instance ids the instance builder cut (diff too large "
                         "or binary): marked instance_excluded, not judged")
    ap.add_argument("--label-pending", type=Path,
                    help="instance ids not labelled yet: marked label_pending")
    ap.add_argument("--label-rejected-everywhere", type=Path,
                    help="instance ids whose label failed the verifier and that "
                         "are dropped from every subset, with_think included "
                         "(rejected labels are not repaired or relabelled)")
    ap.add_argument("--label-rejected", type=Path,
                    help="instance ids whose classifier label failed the "
                         "verifier (retry included): marked label_rejected")
    ap.add_argument("--outside-pool", type=Path,
                    help="instance ids not in the frozen episode pool: marked "
                         "outside_pool")
    ap.add_argument("--clean-gates", type=Path,
                    help="gates.jsonl built against the clean instance set; a "
                         "clean trial's verdict is that deterministic gate, not "
                         "a judge score, so it lands in judge_pass with an "
                         "empty judge_score; a clean-route trial whose instance "
                         "was not certified clean is no_supervision")
    ap.add_argument("--gt", required=True,
                    help="ground-truth build label, recorded in judge_stats.json")
    ap.add_argument("--drop-skip-reason", action="append", default=[],
                    help="drop rows whose crafter_skip_reason is this "
                         "(repeatable); their messages are unrecoverable")
    ap.add_argument("--keep-readme", action="store_true",
                    help="do not copy the local README over the repo's; use it "
                         "when someone else maintains the card")
    ap.add_argument("--think-usage", type=Path,
                    help="instance_id -> bool json; splits the output into the "
                         "`no_think` and `with_think` subsets")
    ap.add_argument("--exclude-repos", type=Path,
                    default=Path(__file__).resolve().parents[2]
                    / "configs/benchmark_repos_exclude.json",
                    help="json with `repos`: rows from these repositories are "
                         "removed from the release (benchmark isolation)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--publish-path", default="data",
                    help="Dataset-relative directory for output Parquet files")
    ap.add_argument("--stats-path", default="judge_stats.json",
                    help="where judge_stats.json goes, relative to the repo root")
    ap.add_argument("--threshold", type=int, choices=range(11), default=8)
    ap.add_argument("--repo")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    gates: dict[str, dict] = {}
    with args.gates.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["trial_id"] in gates:
                    raise ValueError(f"Duplicate gate trial: {row['trial_id']}")
                gates[row["trial_id"]] = row
    failed: set[str] = set()
    judged = load_judgements(list(args.judgements), args.threshold, gates, args.gt,
                             failed)
    print(f"{len(judged)} judged trials, {len(failed)} judge failures, "
          f"{len(gates)} gate rows")
    clean_uncertified: set[str] = set()
    clean_uncertified_rows: set[str] = set()
    if args.clean_gates:
        n = m = 0
        with args.clean_gates.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("task_type") != "clean":
                    continue
                if not row.get("clean_supported"):
                    if row.get("released_config"):  # labelled, not certified
                        judged[row["trial_id"]] = empty("no_supervision", args.gt)
                        clean_uncertified.add(row["instance_id"])
                        clean_uncertified_rows.add(row["trial_id"])
                        m += 1
                    continue
                judged[row["trial_id"]] = {
                    "_trial_sha256": row.get("trial_sha256"),
                    "_slug": row["instance_id"],
                    "judge_status": "clean_verdict",
                    "judge_score": None,
                    "judge_pass": clean_admitted(row),
                    "judge_reason": (
                        "clean route: the review raised nothing important and "
                        "called the patch correct and passed the format gates"
                        if clean_admitted(row) else
                        "clean route: report or format gates did not pass"),
                }
                n += 1
        print(f"{n} clean trials carried their deterministic verdict, "
              f"{m} clean trials on uncertified instances marked no_supervision")

    no_supervision = read_ids(args.no_supervision)
    snapshot_mismatch = read_ids(args.snapshot_mismatch)
    snapshot_unverified = read_ids(args.snapshot_unverified)
    label_pending = read_ids(args.label_pending)
    instance_excluded = read_ids(args.instance_excluded)
    label_rejected = read_ids(args.label_rejected)
    rejected_everywhere = read_ids(args.label_rejected_everywhere)
    outside_pool = read_ids(args.outside_pool)
    print(f"{len(no_supervision)} no_supervision, {len(snapshot_mismatch)} "
          f"snapshot_mismatch, {len(label_rejected)} label_rejected "
          f"({len(rejected_everywhere)} out of every subset), "
          f"{len(outside_pool)} outside_pool instance ids")
    # which route the reference set assigns to each pull request
    defect_route = ({v["_slug"] for v in judged.values() if "_slug" in v}
                    | no_supervision | snapshot_mismatch | snapshot_unverified
                    | read_ids(args.defect_route))
    clean_route = ({v["_slug"] for v in judged.values()
                    if v["judge_status"] == "clean_verdict"} | clean_uncertified
                   | read_ids(args.clean_route))
    clean_rows = {k for k, v in judged.items()
                  if v["judge_status"] == "clean_verdict"
                  or k in clean_uncertified_rows}
    blocked = ({r.lower() for r in json.loads(args.exclude_repos.read_text())["repos"]}
               if args.exclude_repos and args.exclude_repos.exists() else set())
    think = json.loads(args.think_usage.read_text()) if args.think_usage else {}
    source_root = args.dataset_dir / args.publish_path
    shards = sorted(source_root.rglob("*.parquet"))
    if not shards:
        raise SystemExit(f"no parquet under {args.dataset_dir / args.publish_path}")
    counts: Counter = Counter()
    unexplained: set[str] = set()
    drop = set(args.drop_skip_reason)
    duplicate_names = len({p.name for p in shards}) != len(shards)
    for shard_index, shard in enumerate(shards):
        table = pq.read_table(shard)
        if drop and "crafter_skip_reason" in table.column_names:
            reasons = table.column("crafter_skip_reason").to_pylist()
            keep = [i for i, r in enumerate(reasons) if r not in drop]
            counts["dropped"] += len(reasons) - len(keep)
            table = table.take(keep)
        trials = table.column("trial_id").to_pylist()
        instances = table.column("instance_id").to_pylist()
        kinds = table.column("task_type").to_pylist()
        repos = table.column("repo").to_pylist()
        columns = {name: [] for name in NEW}
        keep_rows: list[int] = []
        for idx, (trial, instance, kind, repo) in enumerate(
                zip(trials, instances, kinds, repos)):
            if str(repo or "").lower() in blocked:
                counts["dropped_benchmark_repo"] += 1
                continue
            hit = judged.get(trial)
            if hit and hit.get("_slug", instance) != instance:
                raise ValueError(f"Trajectory/judgement instance mismatch: {trial}")
            crossed = (
                (kind == "clean" and instance in defect_route
                 and trial not in clean_rows)
                or (kind == "defect" and instance in clean_route
                    and trial not in judged))
            if hit is None or instance in snapshot_mismatch \
                    or instance in snapshot_unverified \
                    or instance in rejected_everywhere:
                # a trajectory that reviewed the wrong snapshot, or whose label
                # was rejected, is out of the release whichever subset it
                # belongs to
                status = ("snapshot_mismatch" if instance in snapshot_mismatch
                          else "snapshot_unverified" if instance in snapshot_unverified
                          else "label_rejected" if instance in rejected_everywhere
                          else "no_supervision" if instance in no_supervision
                          else "label_rejected" if instance in label_rejected
                          else "outside_pool" if instance in outside_pool
                          else "route_mismatch" if crossed
                          else "label_pending" if instance in label_pending
                          else "instance_excluded" if instance in instance_excluded
                          else "judge_failed" if trial in failed
                          else None)
                if status is None:
                    unexplained.add(instance)
                    status = "label_pending"
                hit = empty(status, args.gt)
            if hit["judge_status"] in DROP_STATUSES:
                counts[f"dropped_{hit['judge_status']}"] += 1
                continue
            if (not hit.get("_trial_sha256")
                    or trial_identity(table.slice(idx, 1).to_pylist()[0])
                    != hit["_trial_sha256"]):
                raise ValueError(f"Trajectory/gate input mismatch: {trial}")
            keep_rows.append(idx)
            counts[hit["judge_status"]] += 1
            counts["pass"] += bool(hit.get("judge_pass"))
            for name in NEW:
                columns[name].append(hit.get(name))
        if len(keep_rows) != len(trials):
            table = table.take(keep_rows)
            instances = [instances[i] for i in keep_rows]
        for stale in (*DROP_COLUMNS, *NEW):
            if stale in table.column_names:
                table = table.drop([stale])
        for name in NEW:
            table = table.append_column(
                name, pa.array(columns[name], type=pa.type_for_alias(TYPES[name])))
        if think:
            mask = [bool(think.get(i, True)) for i in instances]
            for subset, keep in (("with_think", True), ("no_think", False)):
                rows = [i for i, m in enumerate(mask) if m is keep]
                if not rows:
                    continue
                out = args.out_dir / args.publish_path / subset
                out.mkdir(parents=True, exist_ok=True)
                # Repartitioned subsets are flat. Keep names unique when the
                # input contains identically named shards in different splits.
                name = (f"source-{shard_index:05d}-{shard.name}"
                        if duplicate_names else shard.name)
                pq.write_table(table.take(rows), out / name,
                               compression="zstd")
                counts[subset] += len(rows)
        else:
            out = args.out_dir / args.publish_path / shard.relative_to(source_root)
            out.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, out, compression="zstd")
            counts["no_think"] += len(table)
        print(f"  {shard.name}: {len(trials)} rows", flush=True)
    for extra in ("README.md", ".gitattributes"):
        if extra == "README.md" and args.keep_readme:
            continue  # someone else maintains the card; do not push ours over it
        source = args.dataset_dir / extra
        if source.exists():
            shutil.copyfile(source, args.out_dir / extra)
    if unexplained:
        sample = sorted(unexplained)[:10]
        raise SystemExit(f"{len(unexplained)} instances have no judgement and are "
                         f"on no status list (e.g. {sample}); every row must be "
                         "explained")
    statuses = ("judged", "judge_failed", "clean_verdict", "no_supervision",
                "label_rejected", "label_pending", "instance_excluded",
                "outside_pool")
    stats = {
        "rows": sum(counts[k] for k in statuses),
        **{k: counts[k] for k in statuses},
        "pass": counts["pass"],
        "no_think": counts["no_think"], "with_think": counts["with_think"],
        "dropped": counts["dropped"],
        **{f"dropped_{s}": counts[f"dropped_{s}"] for s in DROP_STATUSES},
        "dropped_benchmark_repo": counts["dropped_benchmark_repo"],
        "benchmark_isolation": str(args.exclude_repos),
        "dropped_reasons": sorted(drop),
        "threshold": args.threshold,
        "admission_policy": ADMISSION_POLICY,
        "rule": DEFECT_ADMISSION_RULE,
        "gt": args.gt,
        "judgements": [str(p) for p in args.judgements],
        "gates": str(args.gates),
        "git_sha": git_sha(),
    }
    stats_file = args.out_dir / args.stats_path
    stats_file.parent.mkdir(parents=True, exist_ok=True)
    stats_file.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))

    if args.push:
        if not args.repo:
            raise SystemExit("--push needs --repo")
        from huggingface_hub import HfApi
        api = HfApi()
        published = api.dataset_info(args.repo)
        api.upload_folder(repo_id=args.repo, repo_type="dataset",
                          folder_path=str(args.out_dir),
                          parent_commit=published.sha,
                          delete_patterns=[f"{args.publish_path}/**/*.parquet"],
                          commit_message=f"judge ({args.gt}): "
                                         f"{counts['judged']} trials scored, "
                                         f"{counts['label_pending']} pending")
        print(f"pushed to {args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
