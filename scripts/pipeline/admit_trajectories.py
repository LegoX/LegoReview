#!/usr/bin/env python3
"""Join judge scores with the deterministic gates and emit the training pools.

One rule per route, nothing else:

    defect   the instance is major or minor, the judge's score is at or above
             the threshold, and the trial passes format and export gates.
             Major reports must reject the patch; minor reports may accept or
             reject it. The existing judge scores are reused for both tiers.
    clean    the deterministic clean gate passed, and the trial is trainable.

Writes `defect_pass.jsonl`, `clean_pass.jsonl` and `admission_manifest.json`
with the score ladder over eligible defect trials, so a different threshold can
be read off without re-judging.
"""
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
    ADMISSION_POLICY,
    DEFECT_ADMISSION_RULE,
    clean_admitted,
    defect_admitted,
)
from trajectory_judgements import (  # noqa: E402
    load_current_judgements as load_judgements,
)
from trajectory_judgements import (
    require_matching_trial,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--judgements", type=Path, required=True)
    ap.add_argument("--gates", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--threshold", type=int, choices=range(11), default=8)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    gates = {}
    with args.gates.open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            if g["trial_id"] in gates:
                raise ValueError(f"Duplicate gate trial: {g['trial_id']}")
            gates[g["trial_id"]] = g
    judged = load_judgements(args.judgements)
    counts: Counter = Counter()

    eligible_defects = []
    for tid, r in judged.items():
        g = gates.get(tid)
        counts["judged"] += 1
        if r.get("result") is None:
            counts["judge_failed"] += 1
            continue
        if not g:
            raise ValueError(f"Missing gate for trial {tid}")
        require_matching_trial(g, r)
        eligible = defect_admitted(r.get("severity"), r["result"]["score"], g, 0)
        if not (g["crafter_ok"] and g["shape_ok"]):
            counts["untrainable"] += 1
            continue
        if r.get("severity") not in {"major", "minor"}:
            counts[f"severity_{r.get('severity')}"] += 1
            continue
        # Validate decision-bearing gates even below the score threshold.
        if not eligible:
            counts["defect_not_rejected"] += 1
            continue
        eligible_defects.append({
            "trial_id": tid, "instance_id": r["slug"], "task_type": "defect",
            "severity": r["severity"], "score": r["result"]["score"],
            "n_findings": r["n_findings"], "batch": g["batch"],
        })
    T = args.threshold
    defect = [d for d in eligible_defects if d["score"] >= T]
    clean = [{"trial_id": g["trial_id"], "instance_id": g["instance_id"],
              "task_type": "clean", "n_findings": g["n_findings"],
              "batch": g["batch"]}
             for g in gates.values()
             if g["task_type"] == "clean" and clean_admitted(g)]

    pools = {"defect_pass": defect, "clean_pass": clean}
    outputs = {}
    for name, rows in pools.items():
        p = args.output_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for d in sorted(rows, key=lambda x: x["trial_id"]):
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        outputs[name] = {"n": len(rows),
                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    manifest = {
        "schema_version": ADMISSION_POLICY,
        "judgements": str(args.judgements), "gates": str(args.gates),
        "threshold": T,
        "rule": {"defect": DEFECT_ADMISSION_RULE,
                 "clean": "clean_pass and crafter_ok and shape_ok"},
        "defect_trainable_major": sum(d["severity"] == "major"
                                      for d in eligible_defects),
        "defect_trainable_minor": sum(d["severity"] == "minor"
                                      for d in eligible_defects),
        "counts": dict(counts),
        "ladder": {str(t): sum(1 for d in eligible_defects if d["score"] >= t)
                   for t in range(5, 11)},
        "outputs": outputs, "elapsed_seconds": round(time.time() - t0, 1),
    }
    (args.output_dir / "admission_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in manifest.items()
                      if k in ("defect_trainable_major", "defect_trainable_minor",
                               "counts", "ladder")},
                     indent=1))
    print({k: v["n"] for k, v in outputs.items()})


if __name__ == "__main__":
    main()
