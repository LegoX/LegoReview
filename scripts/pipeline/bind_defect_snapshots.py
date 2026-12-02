#!/usr/bin/env python3
"""Bind verified defect findings to the first reviewed code snapshot.

Classify references as major or minor from their priority, behavioural support
and introduction scope. Inputs are verified classifier results, the PR pool
and its rendered corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from trajectory_judge_lib import (  # noqa: E402
    MAJOR_PRIORITIES,
    annotation_view,
    at_snapshot,
    severity,
)

from lego_review.pr_classifier.contract import (  # noqa: E402
    INTRODUCED_PRE_EXISTING,
    Priority,
    Verdict,
)
from scripts.pipeline.classifier_snapshot_utils import (  # noqa: E402
    _oid,
    _slug,
    message_index,
)

RULE_VERSION = "defect_snapshot_binding"


def git_sha() -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None
SUPPORTED = Verdict.SUPPORTED.value


def bind(pr: dict[str, Any], result: dict[str, Any],
         table: list[dict[str, Any]]) -> dict[str, Any]:
    """One pull request's binding; pure given the raw row, the passed result
    and the snapshot table the classifier saw (`snapshots` in the corpus
    index: sid, sha, first_reviewed, in document order)."""

    msgs = message_index(pr)
    commits = [str(c.get("oid") or "").casefold() for c in pr.get("commits") or []]
    head = _oid(pr.get("head_commit"))
    base = _oid(pr.get("base_commit"))

    # The document is the only definition of which commits are snapshots and
    # in what order (the renderer decides who counts as a reviewer); a message
    # on a commit outside the table binds to no snapshot, as on the page.
    ordered = [str(row["sha"]).casefold() for row in table]
    rank = {sha: i for i, sha in enumerate(ordered)}
    sha_of_sid = {str(row["sid"]): str(row["sha"]).casefold() for row in table}
    first_seen = {str(row["sha"]).casefold(): row.get("first_reviewed")
                  for row in table}
    first_reviewed = ordered[0] if ordered else None

    defects: list[dict[str, Any]] = []
    for index, d in enumerate(result.get("defects") or []):
        refs = [r for r in (d.get("from") or []) if r in msgs]
        # Where the defect was raised is what the document printed (`- At: S#`)
        # and the verifier recorded as `source_snapshots`.  The frozen pool row
        # cannot answer this: its inline comments carry no `original_commit_id`
        # (that was crawled later, into the review-context sidecar the renderer
        # reads), so recomputing anchors from it falls back to the parent
        # review's commit and misplaces about 1% of the defects.
        snaps = sorted({sha_of_sid[str(s)] for s in (d.get("source_snapshots") or [])
                        if str(s) in sha_of_sid}, key=lambda s: rank.get(s, len(rank)))
        defects.append({
            "index": index,
            "claim": d.get("claim"),
            "category": d.get("category"),
            "priority": d.get("priority"),
            "introduced_in": d.get("introduced_in"),
            "scope": d.get("scope"),
            "present_at_first": d.get("present_at_first"),
            "behavior": d.get("behavior"),
            "verdict": d.get("verdict"),
            "raised_by_author": d.get("raised_by_author"),
            "sources": refs,
            "source_kinds": sorted({msgs[r]["kind"] for r in refs}),
            "source_snapshots": snaps,
            "any_bot_source": any(msgs[r]["bot"] for r in refs),
            "all_bot_sources": bool(refs) and all(msgs[r]["bot"] for r in refs),
            "any_pr_author_source": any(msgs[r]["pr_author"] for r in refs),
        })

    supported = [d for d in defects if d["verdict"] == SUPPORTED]
    for d in defects:
        if first_reviewed and first_reviewed in d["source_snapshots"]:
            relation = "raised_at"
        elif d.get("present_at_first"):
            relation = "present_at"
        elif d["source_snapshots"]:
            relation = "later"
        else:
            relation = "unbound"
        d["snapshot_relation"] = relation
        if d["verdict"] != SUPPORTED:
            tier = "none"
        elif (d["priority"] in MAJOR_PRIORITIES and at_snapshot(d)
              and d.get("scope") != INTRODUCED_PRE_EXISTING):
            tier = "major"
        else:
            tier = "minor"
        d["target_tier"] = tier

    tiers = Counter(d["target_tier"] for d in defects)
    tier = severity(defects)
    return {
        "rule_version": RULE_VERSION,
        "pr": result.get("pr"),
        "review_snapshot": first_reviewed,
        "review_snapshot_first_commented_at": first_seen.get(first_reviewed),
        "review_snapshot_is_final_head": bool(first_reviewed)
        and first_reviewed == head,
        "review_snapshot_in_commit_list": bool(first_reviewed)
        and first_reviewed in commits,
        "base_commit": base,
        "head_commit": head,
        "diff_range": [base, first_reviewed] if (base and first_reviewed) else None,
        "n_commits": len(commits),
        "n_snapshots": len(ordered),
        "n_supported_raised_later": sum(
            1 for d in supported if d["snapshot_relation"] in ("present_at", "later")),
        "counts": {"defects": len(defects), "major": tiers["major"],
                   "minor": tiers["minor"], "none": tiers["none"]},
        "severity": tier,
        "eligible": tier is not None,
        "defects": defects,
    }


def severity_row(row: dict[str, Any]) -> dict[str, Any]:
    """`severity.jsonl` row: the PR's tier and defect counts as the judge sees them."""
    ann = annotation_view(row["defects"])
    supported = [a for a in ann if a["verdict"] == SUPPORTED]
    return {
        "slug": row["slug"], "severity": row["severity"], "n_defects": len(ann),
        "n_supported": len(supported),
        "n_major": sum(1 for a in supported if a["priority"] in MAJOR_PRIORITIES
                       and a["scope"] != INTRODUCED_PRE_EXISTING),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verified", type=Path, required=True,
                        help="--output of verify_classifier_output.py; rows "
                             "that did not pass are counted, not bound")
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True,
                        help="the corpus the tasks were built from; its "
                             "documents.jsonl carries each PR's snapshot table")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    tables: dict[str, list[dict[str, Any]]] = {}
    with (args.corpus / "documents.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if "snapshots" in row:
                    tables[str(row["slug"])] = row["snapshots"]

    results: dict[str, dict[str, Any]] = {}
    skipped: Counter = Counter()
    with args.verified.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("route", "defect") != "defect":
                continue
            if row.get("problems") or row.get("status") or "defects" not in row:
                skipped[str(row.get("status") or "failed_verifier")] += 1
                continue
            for d in row["defects"]:
                Priority(str(d.get("priority")))  # fail closed on a bad row
                Verdict(str(d.get("verdict")))
            results[str(row["slug"]).casefold()] = row
    print(f"{len(results)} passed defect-route results, skipped {dict(skipped)}",
          file=sys.stderr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "teacher_eligible.jsonl"
    sev_path = args.output_dir / "severity.jsonl"
    started = time.monotonic()
    seen = bound = 0
    totals: Counter = Counter()
    relations: Counter = Counter()
    severities: Counter = Counter()
    sha = hashlib.sha256()
    with args.pool.open(encoding="utf-8") as pool, \
            out_path.open("w", encoding="utf-8") as out, \
            sev_path.open("w", encoding="utf-8") as sev_out:
        for line in pool:
            if not line.strip():
                continue
            pr = json.loads(line)
            key = f"{pr.get('repo')}#{pr.get('number')}"
            result = results.get(_slug(key).casefold())
            if result is None:
                continue
            seen += 1
            table = tables.get(_slug(key))
            if table is None:
                skipped["not_in_corpus"] += 1
                continue
            row = bind(pr, result, table)
            row["slug"] = _slug(key)
            row["source_line_sha256"] = hashlib.sha256(line.encode()).hexdigest()
            encoded = json.dumps(row, ensure_ascii=False) + "\n"
            out.write(encoded)
            sha.update(encoded.encode())
            bound += row["eligible"]
            totals.update({k: v for k, v in row["counts"].items()})
            severities[str(row["severity"])] += 1
            totals["prs_review_is_head"] += row["review_snapshot_is_final_head"]
            totals["prs_supported_raised_later"] += row["n_supported_raised_later"] > 0
            relations.update(d["snapshot_relation"] for d in row["defects"]
                             if d["verdict"] == SUPPORTED)
            if row["defects"]:
                sev_out.write(json.dumps(severity_row(row)) + "\n")
            if seen % 5000 == 0:
                print(f"  {seen} bound, {seen / (time.monotonic() - started):.0f}/s",
                      file=sys.stderr)
            if args.limit and seen >= args.limit:
                break
    manifest = {
        "schema_version": "teacher_eligible_manifest",
        "rule_version": RULE_VERSION,
        "git_sha": git_sha(),
        "verified_input": str(args.verified),
        "verified_input_sha256": hashlib.sha256(args.verified.read_bytes()).hexdigest(),
        "pool": str(args.pool),
        "corpus": str(args.corpus),
        "results_in_input": len(results),
        "results_skipped": dict(skipped),
        "prs_found_in_pool": seen,
        "prs_eligible": bound,
        "prs_severity": dict(sorted(severities.items())),
        "prs_review_snapshot_is_final_head": totals["prs_review_is_head"],
        "prs_with_supported_defect_raised_later": totals["prs_supported_raised_later"],
        "defects": {"total": totals["defects"], "major": totals["major"],
                    "minor": totals["minor"], "none": totals["none"]},
        "supported_defect_snapshot_relations": dict(relations),
        "outputs": {"teacher_eligible": str(out_path), "severity": str(sev_path)},
        "output_sha256": sha.hexdigest(),
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
