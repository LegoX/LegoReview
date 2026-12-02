#!/usr/bin/env python3
"""Export collected reports and Crafter messages as raw trajectory Parquet.

This does not grant training admission. Score and gate into a new artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from oh_max_common import bind_export_identity
from prepare_rollout_reference_inputs import BINDING_FIELDS

SCHEMA = pa.schema(
    [
        (
            name,
            pa.int64()
            if name == "pr_number"
            else pa.bool_()
            if name == "crafter_ok"
            else pa.string(),
        )
        for name in (
            "instance_id",
            "repo",
            "pr_number",
            "task_type",
            "batch",
            "source_job",
            "trial_id",
            "teacher_model",
            "review",
            "review_status",
            "messages",
            "tools",
            "crafter_ok",
            "crafter_skip_reason",
            "tqs_score",
            "generation_parameters",
            *BINDING_FIELDS,
        )
    ]
)


def index_offsets(path: Path, keys: tuple[str, ...]) -> dict[str, int]:
    result = {}
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            name = next((str(row[k]) for k in keys if row.get(k)), None)
            if not name or name in result:
                raise ValueError(
                    f"Missing or duplicate trial identity in {path}: {name}"
                )
            result[name] = offset
    return result


def read_at(stream: Any, offset: int) -> dict:
    stream.seek(offset)
    return json.loads(stream.readline())


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("im", "lf", "traj", "convert-status", "out-dir"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--tqs-scores", type=Path)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--repo", help="Destination dataset; required for upload")
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()
    if not args.no_upload and not args.repo:
        parser.error("Supply --repo for upload or --no-upload for local export")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("Output directory must be new or empty")
    im = index_offsets(args.im, ("_trial_name", "trial_id"))
    lf = index_offsets(args.lf, ("_trial_name", "trial_id"))
    conversion = {
        r["merged_name"]: r
        for r in map(json.loads, args.convert_status.read_text().splitlines())
    }
    scores = (
        {
            r["_trial_name"]: r.get("_score")
            for r in map(json.loads, args.tqs_scores.read_text().splitlines())
        }
        if args.tqs_scores
        else {}
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "data").mkdir()
    seen, batch, shards = set(), [], []

    def flush() -> None:
        if not batch:
            return
        path = args.out_dir / "data" / f"train-{len(shards):05d}.parquet"
        pq.write_table(
            pa.Table.from_pylist(batch, schema=SCHEMA), path, compression="zstd"
        )
        shards.append(
            {
                "path": str(path.relative_to(args.out_dir)),
                "rows": len(batch),
                "sha256": digest(path),
            }
        )
        batch.clear()

    with (
        args.im.open("rb") as ims,
        args.lf.open("rb") as lfs,
        args.traj.open() as source,
    ):
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            trial = (
                row.get("merged_name") or row.get("trial_name") or row.get("trial_id")
            )
            if not trial or trial in seen:
                raise ValueError(f"Missing or duplicate collected trial: {trial}")
            seen.add(trial)
            row = bind_export_identity(row)
            intermediate = read_at(ims, im[trial]) if trial in im else {}
            converted = read_at(lfs, lf[trial]) if trial in lf else {}
            status = conversion.get(trial, {})
            batch.append(
                {
                    **{
                        k: row.get(k)
                        for k in (
                            "instance_id",
                            "repo",
                            "pr_number",
                            "task_type",
                            "batch",
                            "source_job",
                            *BINDING_FIELDS,
                        )
                    },
                    "trial_id": trial,
                    "teacher_model": args.teacher,
                    "review": json.dumps(row.get("review") or {}, ensure_ascii=False),
                    "review_status": row.get("status"),
                    "messages": json.dumps(
                        converted.get("messages") or [], ensure_ascii=False
                    ),
                    "tools": json.dumps(
                        intermediate.get("tools") or [], ensure_ascii=False
                    ),
                    "crafter_ok": bool(
                        status.get("crafter_ok") and converted.get("messages")
                    ),
                    "crafter_skip_reason": status.get("skip_reason"),
                    "tqs_score": json.dumps(scores.get(trial)),
                    "generation_parameters": json.dumps(
                        intermediate.get("_gen_params") or {}
                    ),
                }
            )
            if len(batch) >= 2000:
                flush()
    flush()
    inputs = {
        name: {"path": str(p.resolve()), "sha256": digest(p)}
        for name in ("im", "lf", "traj", "convert_status", "tqs_scores")
        if (p := getattr(args, name))
    }
    manifest = {
        "schema_version": "lego_review_raw_trajectories",
        "teacher_model": args.teacher,
        "rows": len(seen),
        "inputs": inputs,
        "outputs": shards,
        "training_admission_applied": False,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.out_dir / "README.md").write_text("""---
pretty_name: LegoReview raw trajectories
configs:
- config_name: default
  data_files: data/*.parquet
---
# Raw review trajectories

Collected reports and Crafter-converted messages. This is a raw export, not an
admitted training pool. Apply the report gates and trajectory judge
before selecting training examples. `manifest.json` binds all inputs and outputs.
Repository content, model outputs, and dependencies retain their respective terms.
""")
    print(json.dumps({"rows": len(seen), "shards": len(shards), "uploaded": False}))
    if not args.no_upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        if not api.dataset_info(args.repo).private:
            raise ValueError("Destination already exists and is not private")
        commit = api.upload_folder(
            repo_id=args.repo,
            repo_type="dataset",
            folder_path=args.out_dir,
            commit_message="Add raw review trajectories with input hashes",
        )
        print(json.dumps({"repo": args.repo, "revision": commit.oid, "private": True}))


if __name__ == "__main__":
    main()
