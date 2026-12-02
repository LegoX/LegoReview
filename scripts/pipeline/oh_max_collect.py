#!/usr/bin/env python3
"""从合并目录收集 review 行，补上失效 /tmp task.path 的 metadata。"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/pipeline"))

from oh_max_common import (  # noqa: E402
    bind_export_identity,
    load_metadata_json,
    load_task_index,
)
from prepare_rollout_reference_inputs import (  # noqa: E402
    BINDING_FIELDS,
    file_sha,
    load_bundle,
)

from benchmark_eval.martian_bench.collect.collect import collect_trial  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--output", type=Path,
                    required=True)
    ap.add_argument("--reference-inputs", type=Path,
                    help="Host reference bundle; enforce the reviewed task binding")
    args = ap.parse_args()
    references = (
        load_bundle(args.reference_inputs)[0] if args.reference_inputs else None
    )

    index_path = args.merged / "index.jsonl"
    if not index_path.is_file():
        raise SystemExit(f"缺少 {index_path}")

    task_index = load_task_index()
    meta_by_id: dict[str, dict] = {}
    for rec in task_index.values():
        iid = rec.get("instance_id")
        if iid and iid not in meta_by_id:
            task_dir = Path(rec["task_dir"]) if rec.get("task_dir") else None
            md = load_metadata_json(task_dir) or {}
            md.setdefault("instance_id", iid)
            md.setdefault("task_id", iid)
            if rec.get("task_type"):
                md.setdefault("task_type", rec["task_type"])
            meta_by_id[str(iid)] = md
            meta_by_id[str(rec.get("task_name") or iid)] = md

    args.output.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    status = Counter()
    types = Counter()
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    with partial.open("w") as out, index_path.open() as idx_f:
        for line in idx_f:
            row = json.loads(line)
            trial = Path(row["trial_dir"])
            rec = collect_trial(trial, metadata_index=meta_by_id)
            iid = rec.get("instance_id") or trial.name.rsplit("__", 1)[0]
            extra = task_index.get(iid) or task_index.get(trial.name.rsplit("__", 1)[0])
            rec = bind_export_identity(rec, extra)
            if references is not None:
                ref = references.get(rec["instance_id"])
                if ref is None or ref["task_type"] != rec["task_type"]:
                    raise ValueError("Trial identity/route is outside reference bundle")
                config = json.loads((trial / "config.json").read_text())
                task_path = (config.get("task") or {}).get("path")
                task_path = task_path or config.get("task_path")
                task = Path(ref["task_dir"])
                if not task_path or Path(task_path).resolve() != task.resolve():
                    raise ValueError(
                        "Trial task path differs from bound reference task"
                    )
                if file_sha(task / "task_manifest.json") != ref["task_manifest_sha256"]:
                    raise ValueError("Trial task receipt differs from reference bundle")
                receipt = json.loads((task / "task_manifest.json").read_text())
                if any(file_sha(task / name) != digest
                       for name, digest in receipt["outputs"].items()):
                    raise ValueError("Trial task outputs differ from bound receipt")
                rec.update({field: ref[field] for field in BINDING_FIELDS})
            if extra:
                rec.setdefault("pool", extra.get("pool"))
            rec["source_job"] = row.get("source_job")
            rec["batch"] = row.get("batch")
            rec["merged_name"] = row["merged_name"]
            rec["_node"] = row.get("source_job")
            rec["reasoning_mode"] = "max"
            status[rec.get("status")] += 1
            types[rec.get("task_type")] += 1
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 2000 == 0:
                print(f"  collected {n}", flush=True)

    partial.replace(args.output)
    summary = {
        "n": n,
        "status": dict(status),
        "task_type": dict(types),
        "output": str(args.output),
    }
    Path(str(args.output) + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
