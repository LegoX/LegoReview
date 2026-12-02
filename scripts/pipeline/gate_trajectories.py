#!/usr/bin/env python3
"""Deterministic gates over a published trajectory batch: shape, and the clean rule.

Two things the LLM judge does not do.  `shape` says whether a trial is even a
review: the export succeeded, `review` parses, it has a findings list and an
overall verdict.  `clean` is the whole admission rule for clean tasks -- the
instance was certified clean upstream (`clean_supported`, which is what puts it
in the released `clean` config), and the review agrees: it raised nothing it
considers important *and* its own overall verdict says the patch is correct.
That is `clean_pass`. Findings use P0--P3 priorities. Both consumers join
scores to gates by the report, snapshot and reference bundle fingerprint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
IMPORTANT = {"P0", "P1"}
COLS = ["instance_id", "trial_id", "task_type", "batch", "crafter_ok",
        "review", "messages", "tools", "review_status", "tqs_composite_score"]


def has_valid_importance(f: dict) -> bool:
    """An unknown priority is not evidence that a finding is unimportant."""
    priority = f.get("priority")
    return isinstance(priority, str) and priority in {"P0", "P1", "P2", "P3"}


def important(f: dict) -> bool:
    return f["priority"] in IMPORTANT


sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_rollout_reference_inputs import (  # noqa: E402
    BINDING_FIELDS,
    load_bundle,
    validate_trial,
)
from trajectory_judge_lib import crafter_ok  # noqa: E402
from trajectory_judgements import trial_identity  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--traj-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--reference-inputs", type=Path, required=True,
                    help="Prepared host bundle; validate snapshot/provenance joins")
    args = ap.parse_args()
    references, bundle_sha = load_bundle(args.reference_inputs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rel = {iid: r["task_type"] for iid, r in references.items()}
    seen = set()
    counts: Counter = Counter()
    out = args.output_dir / "gates.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        shards = sorted(args.traj_dir.rglob("*.parquet"))
        if not shards:
            raise ValueError(f"No trajectory parquet under {args.traj_dir}")
        for shard in shards:
            have = set(pq.read_schema(shard).names)
            cols = [c for c in COLS if c in have]
            cols.extend(c for c in BINDING_FIELDS if c in have)
            table = pq.read_table(shard, columns=cols)
            for r in table.to_pylist():
                validate_trial(r, references)
                if r["trial_id"] in seen:
                    raise ValueError(f"Duplicate trajectory trial: {r['trial_id']}")
                seen.add(r["trial_id"])
                fingerprint = trial_identity(r)
                r.setdefault("tqs_composite_score", None)
                r["crafter_ok"] = crafter_ok(r)
                r.pop("messages", None)
                try:
                    review = (json.loads(r["review"]) if isinstance(r["review"], str)
                              else (r["review"] or {}))
                    parses = isinstance(review, dict)
                except (json.JSONDecodeError, TypeError):
                    review, parses = {}, False
                findings = review.get("findings") if parses else None
                valid_findings = (isinstance(findings, list)
                                  and all(isinstance(f, dict)
                                          and has_valid_importance(f)
                                          for f in findings))
                verdict = review.get("overall_correctness") if parses else None
                shape = (parses and valid_findings and isinstance(verdict, str)
                         and verdict in
                         {"patch is correct", "patch is incorrect"})
                n_important = (
                    sum(important(f) for f in findings) if valid_findings else 0
                )
                cfg = rel.get(r["instance_id"])
                row = {
                    "trial_id": r["trial_id"], "instance_id": r["instance_id"],
                    "task_type": r["task_type"], "batch": r.get("batch"),
                    "trial_sha256": fingerprint,
                    **{k: r[k] for k in BINDING_FIELDS},
                    "released_config": cfg, "crafter_ok": r["crafter_ok"],
                    "exporter_review_status": r.get("review_status"),
                    "shape_ok": bool(shape),
                    "overall_correctness": verdict,
                    "n_findings": len(findings) if valid_findings else 0,
                    "n_important_findings": n_important,
                    "tqs_composite_score": r["tqs_composite_score"],
                }
                if r["task_type"] == "clean":
                    row["clean_supported"] = cfg == "clean"
                    agrees = (shape and n_important == 0
                              and verdict == "patch is correct")
                    row["clean_arithmetic_score"] = 10 if agrees else 0
                    row["clean_model_score"] = row["clean_arithmetic_score"]
                    row["clean_pass"] = bool(agrees and cfg == "clean")
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts["trials"] += 1
                counts[f"shape_ok={shape}"] += 1
                counts[f"{r['task_type']}:shape_ok={shape}"] += 1
                if r["task_type"] == "clean":
                    counts[f"clean:supported={cfg == 'clean'}"] += 1
                    counts[f"clean:pass={row['clean_pass']}"] += 1
                    if shape and cfg == "clean":
                        counts[f"clean:n_important={min(n_important, 3)}"] += 1
    manifest = {
        "schema_version": "trajectory_gates",
        "traj_dir": str(args.traj_dir),
        "reference_inputs": str(args.reference_inputs),
        "reference_bundle_sha256": bundle_sha,
        "important_priorities": sorted(IMPORTANT),
        "clean_rule": "shape_ok and instance in released clean config "
                      "(clean_supported) and no finding with priority in P0/P1 "
                      "and overall_correctness == 'patch is correct'; scored 10 "
                      "else 0, model score = arithmetic score",
        "counts": dict(sorted(counts.items())),
        "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (args.output_dir / "gates_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest["counts"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
