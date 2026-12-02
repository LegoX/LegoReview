#!/usr/bin/env python3
"""Assemble defect and clean review tasks from verified reference findings.

Defect tasks use the first reviewed snapshot and carry a major/minor severity.
Clean tasks use the certified final head. Unqualified and held-out references
are written separately. With --patch-store, base_commit is the merge base and
the patch reconstructs review_commit."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajectory_judge_lib import (  # noqa: E402
    MAJOR_PRIORITIES,
    annotation_view,
    severity,
)

ROOT = Path(__file__).resolve().parents[2]
#: Everything the judge reads, and nothing else -- `annotation_view`'s fields:
#: the defects at the reviewed snapshot with the classifier's verdict, priority
#: and scope.  Behaviour, snapshot relation, citations and sources are how
#: those were decided, not what a consumer needs to reproduce the decision.
DEFECT_FIELDS = ("id", "claim", "category", "verdict", "priority", "scope")

#: A binary hunk in GitHub's compare diff carries no content, so `git apply`
#: cannot replay it.  Such instances are dropped rather than shipped broken.
BINARY_MARKERS = ("\nBinary files ", "\nGIT binary patch")

#: Maximum patch size for a review task.
MAX_PATCH_BYTES = 200 * 1024

#: Instances the cuts above removed, written next to the configs.
EXCLUDED: list[dict] = []


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()




def load_patches(stores: list[Path]) -> dict[str, dict]:
    """key -> {merge_base, patch} for every diff that came back whole.

    Several stores merge cleanly: they share a schema and a key, and a targeted
    run (say, only the instances that already have a trajectory, to settle the
    generated/to-generate split early) is just a subset of the same campaign.
    Later stores win, so a refetch can correct an earlier one.

    Diffs past `MAX_PATCH_BYTES` are filtered in SQL and come back as a merge
    base with no text.  They are excluded either way, and a handful of them run
    to hundreds of megabytes -- reading them only to throw them away costs more
    memory than the whole rest of the campaign.
    """
    import sqlite3

    out: dict[str, dict] = {}
    for store in stores:
        db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
        for repo, base, review, mb, size, patch in db.execute(
                "SELECT repo, base_sha, review_sha, merge_base_sha, "
                "LENGTH(CAST(patch AS BLOB)), "
                "CASE WHEN LENGTH(CAST(patch AS BLOB)) <= ? THEN patch END "
                "FROM patches WHERE status='ok' AND merge_base_sha IS NOT NULL",
                (MAX_PATCH_BYTES,)):
            out[f"{repo}@{base}..{review}"] = {
                "merge_base": mb, "patch": patch, "bytes": size}
        db.close()
    return out


def attach_patch(row: dict, patches: dict[str, dict] | None, counts: Counter,
                 require_patch: bool, drop_on_reject: bool = True) -> bool:
    """Join the diff in and move `base_commit` to the merge base.

    `require_patch` is what separates a finished config from an interim one.
    False keeps an instance whose merge base is known but whose diff has not
    been fetched yet -- `base_commit` is set, `patch` stays null, and a later
    revision fills it.  True drops anything that cannot be rebuilt: no diff at
    all, a binary hunk `git apply` cannot replay, or a diff past the size bound.

    `drop_on_reject` is False for the configs nobody rolls out.  There the value
    of a row is its ground truth, not its diff, so a rejected diff leaves the
    row in place with `patch` null rather than removing the supervision with it.
    Either way no patch above the bound is ever shipped, so a consumer can rely
    on every patch in the dataset being within it and applying cleanly.
    """
    if patches is None:
        return not require_patch
    hit = patches.get(f"{row['repo']}@{row['pr_base_sha']}..{row['review_commit']}")
    if hit is None:
        counts[f"{row['route']}_no_patch"] += 1
        return not require_patch
    row["base_commit"] = hit["merge_base"]
    reason = None
    if hit["patch"] is None:  # filtered in SQL: past the size bound
        reason = "patch_too_large"
    elif any(m in hit["patch"] for m in BINARY_MARKERS):
        reason = "binary_patch"
    elif not hit["patch"].strip():
        reason = "empty_patch"
    if reason:
        counts[f"{row['route']}_{reason}"] += 1
        EXCLUDED.append({"instance_id": row["instance_id"], "route": row["route"],
                         "repo": row["repo"], "reason": reason,
                         "patch_bytes": hit["bytes"]})
        return not drop_on_reject
    row["patch"] = hit["patch"]
    return True


def _index(path: Path, keys: tuple[str, ...]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["slug"]] = {k: r[k] for k in keys if k in r}
    return out


def build_defect(ctx: dict, counts: Counter, patches: dict[str, dict] | None,
                 require_patch: bool,
                 supervision: Path,
                 ) -> tuple[list[dict], list[dict]]:
    """Build tasks with supported defects and separate those without supervision.

    Major tasks contain a supported P0/P1 defect introduced by the PR; minor tasks
    contain supported defects without a major one."""
    sup: dict[str, dict] = {}
    with supervision.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["slug"] in sup:
                    counts["defect_duplicate_slug"] += 1
                sup[r["slug"]] = r  # last binding wins, as load_supervision does

    out: list[dict] = []
    held: list[dict] = []
    for slug, row in sup.items():
        if not row.get("defects"):
            counts["defect_no_defects"] += 1
            continue
        defects = annotation_view(row["defects"])
        tier = severity(row["defects"])
        c = ctx.get(slug, {})
        supported = [d for d in defects if d["verdict"] == "supported"]
        inst = {
            "instance_id": slug, "route": "defect",
            "repo": c.get("repo"), "pr_number": c.get("number"),
            "pr_url": f"https://github.com/{c.get('repo')}/pull/{c.get('number')}",
            "base_commit": None, "review_commit": row["review_snapshot"],
            "pr_base_sha": row["base_commit"],
            "title": c.get("title"), "body": c.get("body"), "patch": None,
            "n_defects": len(defects),
            "n_supported": len(supported),
            "n_major": sum(1 for d in supported
                           if d["priority"] in MAJOR_PRIORITIES
                           and d["scope"] != "pre_existing"),
            "defects": defects,
        }
        counts[f"defect_{tier or 'no_supervision'}"] += 1
        if tier is None:
            # Nothing was settled either way: no supervision to train or
            # evaluate against. Held back, but the ground truth is kept.
            attach_patch(inst, patches, counts, require_patch,
                         drop_on_reject=False)
            held.append(inst)
            continue
        inst["severity"] = tier
        if attach_patch(inst, patches, counts, require_patch):
            out.append(inst)
    return out, held


def gate_routes(index: Path) -> dict[str, str]:
    """slug -> the gate route the clean document was rendered for."""
    out = {}
    with index.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["slug"]] = r.get("source_route")
    return out


def build_clean(ctx: dict, commits: dict, counts: Counter, sources: list[Path],
                patches: dict[str, dict] | None, require_patch: bool,
                routes: dict[str, str]
                ) -> tuple[list[dict], list[dict], list[dict]]:
    """One instance per PR the clean projection certifies at the default
    threshold.  Later source files win, matching the verifier's own ordering."""
    seen: dict[str, dict] = {}
    for path in sources:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("clean") is None:
                    counts["clean_no_projection"] += 1
                    continue
                if r["slug"] in seen:
                    counts["clean_duplicate_slug"] += 1
                seen[r["slug"]] = r
    out: list[dict] = []
    unqualified: list[dict] = []
    both_route: list[dict] = []
    for slug, r in seen.items():
        cl = r["clean"]
        counts[f"clean_status_{cl['status']}"] += 1
        c = ctx.get(slug, {})
        cm = commits.get(slug)
        if cm is None:
            counts["clean_no_commits"] += 1
            continue
        inst = {
            "instance_id": slug, "route": "clean",
            "repo": c.get("repo"), "pr_number": c.get("number"),
            "pr_url": f"https://github.com/{c.get('repo')}/pull/{c.get('number')}",
            "base_commit": None, "review_commit": cm["head_commit"],
            "pr_base_sha": cm["base_commit"],
            "title": c.get("title"), "body": c.get("body"), "patch": None,
            "certifier_count": len(cl["certifiers"]),
            "callback_collection": cl.get("callback_collection"),
            "gate_route": routes.get(slug),
            # Record review comments alongside the clean certification.
            "n_comments": len(r.get("defects") or []),
            "has_standing_comment": any(
                d.get("behavior") in ("unclear", "accepted", "changes_requested")
                for d in r.get("defects") or []),
        }
        if cl["status"] != "clean_supported":
            inst["clean_status"] = cl["status"]
            attach_patch(inst, patches, counts, require_patch,
                         drop_on_reject=False)
            unqualified.append(inst)
            continue
        kept = attach_patch(inst, patches, counts, require_patch)
        if inst["gate_route"] == "both":
            counts["clean_both_route_supported"] += 1
            if kept:
                both_route.append(inst)
        elif kept:
            out.append(inst)
    return out, unqualified, both_route


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--routes", nargs="+", default=["defect", "clean"],
                    choices=["defect", "clean"],
                    help="build only these routes; the manifest records which "
                         "are missing so a partial set is never mistaken for "
                         "the finished one")
    ap.add_argument("--teacher-eligible", type=Path,
                    help="Bound defect references; required for --routes defect")
    ap.add_argument("--clean-verified", type=Path, nargs="+",
                    help="Verified clean results; required for --routes clean")
    ap.add_argument("--context-index", type=Path, required=True)
    ap.add_argument("--commits-index", type=Path, required=True)
    ap.add_argument("--clean-corpus-index", type=Path,
                    help="Clean corpus index; required for --routes clean")
    ap.add_argument("--require-patch", action="store_true",
                    help="drop admitted instances whose diff is missing; "
                         "without it they are kept with a null patch for a "
                         "later revision to fill")
    ap.add_argument("--exclude-repos", type=Path,
                    default=ROOT / "configs/benchmark_repos_exclude.json",
                    help="json with `repos`: owner/name of every repository "
                         "that appears in an evaluation benchmark; their pull "
                         "requests are cut from every config (reason "
                         "benchmark_repo in excluded.jsonl)")
    ap.add_argument("--patch-store", type=Path, nargs="+", default=None,
                    help="sqlite from fetch_instance_patches.py; without it "
                         "the rows carry no patch and no merge base, which is "
                         "the pass that produces the fetch list")
    args = ap.parse_args()
    if "defect" in args.routes and args.teacher_eligible is None:
        ap.error("--routes defect requires --teacher-eligible")
    if "clean" in args.routes and (
        args.clean_verified is None or args.clean_corpus_index is None
    ):
        ap.error("--routes clean requires --clean-verified and --clean-corpus-index")
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ctx = _index(args.context_index, ("repo", "number", "title", "body"))
    commits = _index(args.commits_index, ("base_commit", "head_commit"))
    counts: Counter = Counter()
    patches = load_patches(args.patch_store) if args.patch_store else None
    req = args.require_patch
    defect, defect_none = ((build_defect(ctx, counts, patches, req,
                                         args.teacher_eligible))
                           if "defect" in args.routes else ([], []))
    counts["defect_published"] = len(defect)
    routes = gate_routes(args.clean_corpus_index) if "clean" in args.routes else {}
    clean, clean_bad, clean_both = (
        build_clean(ctx, commits, counts, args.clean_verified, patches, req,
                    routes)
        if "clean" in args.routes else ([], [], []))

    # Benchmark isolation: nothing from a repository an evaluation benchmark
    # draws on is released, on any route.
    blocked = {r.lower() for r in json.loads(args.exclude_repos.read_text())["repos"]}

    def isolate(rows: list[dict]) -> list[dict]:
        kept = []
        for r in rows:
            if str(r.get("repo") or "").lower() in blocked:
                route = r.get("route", "defect")
                counts[f"{route}_benchmark_repo"] += 1
                EXCLUDED.append({"instance_id": r["instance_id"],
                                 "route": r.get("route"), "repo": r.get("repo"),
                                 "reason": "benchmark_repo"})
            else:
                kept.append(r)
        return kept
    defect, defect_none = isolate(defect), isolate(defect_none)
    clean, clean_bad = isolate(clean), isolate(clean_bad)
    clean_both = isolate(clean_both)
    counts["defect_published"] = len(defect)

    # Keep rejected and held-out groups separate from published tasks.
    groups = {
        "defect_no_supervision": defect_none, "clean_unqualified": clean_bad,
        "clean_both_route": clean_both,
    }
    groups.update({"defect": defect, "clean": clean})

    d_ids = {r["instance_id"] for r in defect}
    c_ids = {r["instance_id"] for r in clean}
    both = d_ids & c_ids

    paths = {}
    for name, rows in groups.items():
        if name.split("_")[0] not in args.routes:
            continue
        p = args.output_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in sorted(rows, key=lambda x: x["instance_id"]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        paths[name] = p

    if EXCLUDED:
        with (args.output_dir / "excluded.jsonl").open("w", encoding="utf-8") as fh:
            for r in sorted(EXCLUDED, key=lambda x: x["instance_id"]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    selected_patches_complete = bool(args.patch_store) and all(
        row.get("base_commit") and (row.get("patch") or "").strip()
        for row in defect + clean
    )
    sources = {
        "context_index": str(args.context_index),
        "commits_index": str(args.commits_index),
        "patch_store": ([str(p) for p in args.patch_store]
                        if args.patch_store else None),
    }
    if "defect" in args.routes:
        sources["defect_supervision"] = str(args.teacher_eligible)
    if "clean" in args.routes:
        sources["clean_verified"] = [str(p) for p in args.clean_verified]
        sources["clean_corpus_index"] = str(args.clean_corpus_index)
    manifest = {
        "schema_version": "pr_instance_set",
        "max_patch_bytes": MAX_PATCH_BYTES,
        "routes_built": sorted(args.routes),
        "complete": (sorted(args.routes) == ["clean", "defect"]
                     and selected_patches_complete),
        "selected_routes_patch_complete": selected_patches_complete,
        "has_patches": args.patch_store is not None,
        "patches_required": args.require_patch,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark_isolation": {
            "file": str(args.exclude_repos), "repos": len(blocked),
            "cut": {k: v for k, v in counts.items() if k.endswith("benchmark_repo")}},
        "admission": {
            "defect": "at least one behaviour-supported defect; severity=major "
                      "when one of them is P0/P1 and introduced by this pull "
                      "request, else minor",
            "clean": "project_clean status == clean_supported at the default "
                     "certifier minimum",
        },
        "sources": sources,
        "counts": {
            **{k: len(v) for k, v in groups.items()},
            "defect_admitted": len(defect), "clean_admitted": len(clean),
            "unique_prs": len(d_ids | c_ids),
            "both_routes": len(both),
            **dict(sorted(counts.items())),
        },
        "defect_severity": dict(Counter(r["severity"] for r in defect)),
        "defect_major_histogram": dict(sorted(
            Counter(min(r["n_major"], 5) for r in defect).items())),
        "clean_certifier_histogram": dict(sorted(
            Counter(min(r["certifier_count"], 5) for r in clean).items())),
        "outputs": {k: {"path": str(v), "sha256": _sha(v),
                        "lines": sum(1 for _ in v.open(encoding="utf-8"))}
                    for k, v in paths.items()},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
