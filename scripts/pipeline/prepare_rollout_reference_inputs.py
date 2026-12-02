#!/usr/bin/env python3
"""Bind host-only judge/gate inputs to tasks built from pinned release Parquet."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

try:
    from .prepare_rollout_hf_tasks import TASK_OUTPUTS, file_sha
except ImportError:
    from prepare_rollout_hf_tasks import TASK_OUTPUTS, file_sha

SCHEMA = "lego_review_rollout_references"
FIELDS = {"id", "claim", "category", "verdict", "priority", "scope"}
BINDING_FIELDS = (
    "base_commit",
    "review_commit",
    "source_row_sha256",
    "task_manifest_sha256",
    "reference_bundle_sha256",
)


def parse_annotation(row: dict) -> tuple[list[dict], str | None]:
    """Validate the released annotation projection; never invent history fields."""
    route = row.get("task_type") or row.get("route")
    annotation = row.get("defects")
    if annotation is None and route == "clean":
        annotation = []
    if isinstance(annotation, str):
        annotation = json.loads(annotation)
    if not isinstance(annotation, list):
        raise ValueError("Released defects must be an annotation list")
    seen = set()
    for defect in annotation:
        if not isinstance(defect, dict) or set(defect) != FIELDS:
            raise ValueError("Unsupported reference fields; expected annotation_view")
        if not all(isinstance(v, str) and v for v in defect.values()):
            raise ValueError("Reference fields must be nonempty strings")
        if not re.fullmatch(r"G\d+", defect["id"]) or defect["id"] in seen:
            raise ValueError("Missing or duplicate reference id")
        seen.add(defect["id"])
        if (
            defect["verdict"] not in {"supported", "opposed", "uncertain"}
            or defect["priority"] not in {"P0", "P1", "P2", "P3"}
            or defect["scope"] not in {"introduced", "pre_existing", "unclear"}
        ):
            raise ValueError("Unsupported reference verdict/priority/scope")
    supported = [d for d in annotation if d["verdict"] == "supported"]
    tier = (
        "major"
        if any(
            d["priority"] in {"P0", "P1"} and d["scope"] != "pre_existing"
            for d in supported
        )
        else "minor"
        if supported
        else None
    )
    declared = row.get("severity")
    if route == "defect" and (
        tier is None or (declared is not None and declared != tier)
    ):
        raise ValueError("Released severity disagrees with reference projection")
    if route == "clean" and (annotation or declared is not None):
        raise ValueError("Clean release row carries defect supervision")
    return annotation, tier


@lru_cache(maxsize=1)
def _row_group(path: Path, group: int, digest: str):
    # Source hash is part of the key; retain at most one decompressed row group.
    return pq.ParquetFile(path).read_row_group(group)


def parquet_row(path: Path, offset: int, digest: str) -> dict:
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("Invalid source row offset")
    source = pq.ParquetFile(path)
    for group in range(source.num_row_groups):
        count = source.metadata.row_group(group).num_rows
        if offset < count:
            return _row_group(path, group, digest).slice(offset, 1).to_pylist()[0]
        offset -= count
    raise ValueError("Source row offset is outside Parquet")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
        encoding="utf-8",
    )


def prepare(
    paths: list[Path],
    indexes: list[Path],
    output: Path,
    source_repo: str,
    source_revision: str,
) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", source_revision):
        raise ValueError("--source-revision must be a full pinned commit SHA")
    if not source_repo or "/" not in source_repo:
        raise ValueError("--source-repo must identify the source dataset")
    if output.exists():
        raise ValueError("Use a new reference output directory")
    inputs = {str(p.resolve()): file_sha(p) for p in paths}
    by_hash = {digest: Path(path) for path, digest in inputs.items()}
    index_hashes = {str(p.resolve()): file_sha(p) for p in indexes}
    records = []
    seen = set()
    for index in indexes:
        for line in index.read_text().splitlines():
            entry = json.loads(line)
            iid = entry["instance_id"]
            if iid in seen:
                raise ValueError(f"Duplicate selected instance: {iid}")
            seen.add(iid)
            task = Path(entry["task_dir"]).resolve()
            if output.resolve().is_relative_to(task):
                raise ValueError("Reference bundle must remain outside reviewer tasks")
            receipt_path = task / "task_manifest.json"
            receipt = json.loads(receipt_path.read_text())
            if receipt["binding"]["schema_version"] != "rollout_task":
                raise ValueError(f"{iid}: unsupported task provenance")
            outputs = receipt["outputs"]
            if set(outputs) != set(TASK_OUTPUTS) or any(
                file_sha(task / name) != value for name, value in outputs.items()
            ):
                raise ValueError(f"{iid}: task outputs differ from receipt")
            source = receipt["binding"]["source"]
            if source["sha256"] not in by_hash:
                raise ValueError(f"{iid}: task source is not supplied Parquet")
            row = parquet_row(
                by_hash[source["sha256"]], source["row"], source["sha256"]
            )
            patch = row["patch"]
            if isinstance(patch, bytes):
                row["patch"] = patch.decode("utf-8")
            row_sha = hashlib.sha256(
                json.dumps(row, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
            if row_sha != source["row_sha256"]:
                raise ValueError(f"{iid}: source row hash differs from task")
            route = row.get("task_type") or row.get("route")
            if route not in {"defect", "clean"} or entry["task_type"] != route:
                raise ValueError(f"{iid}: unsupported or conflicting route")
            metadata = json.loads((task / "metadata.json").read_text())
            expected = {
                "instance_id": row["instance_id"],
                "repo": row["repo"],
                "number": row["pr_number"],
                "task_type": route,
                "base_commit": row["base_commit"],
                "review_commit": row["review_commit"],
            }
            if iid != row["instance_id"] or any(
                metadata.get(k) != v for k, v in expected.items()
            ):
                raise ValueError(f"{iid}: task identity/snapshot differs from source")
            if metadata["task_id"] != entry["task_name"]:
                raise ValueError(f"{iid}: task name differs from index")
            for name in ("base_commit", "review_commit"):
                if not re.fullmatch(r"[0-9a-f]{40}", row[name] or ""):
                    raise ValueError(f"{iid}: invalid {name}")
            annotation, tier = parse_annotation(row)
            records.append(
                {
                    **expected,
                    "slug": iid,
                    "pr_number": row["pr_number"],
                    "title": row.get("title") or "",
                    "body": row.get("body") or "",
                    "annotation": annotation,
                    "severity": tier,
                    "task_id": entry["task_name"],
                    "task_dir": str(task),
                    "source": source,
                    "source_row_sha256": row_sha,
                    "task_manifest_sha256": file_sha(receipt_path),
                }
            )
    if not records:
        raise ValueError("No tasks selected by the supplied indexes")
    # Catch concurrent input edits before materializing the host-only bundle.
    if any(file_sha(Path(p)) != h for p, h in {**inputs, **index_hashes}.items()):
        raise ValueError("Inputs changed during reference preparation")
    records.sort(key=lambda r: r["instance_id"])
    output.mkdir(parents=True)
    write_jsonl(output / "references.jsonl", records)
    write_jsonl(
        output / "context.jsonl",
        [
            {k: r[k] for k in ("slug", "repo", "number", "title", "body")}
            for r in records
        ],
    )
    for route in ("defect", "clean"):
        write_jsonl(
            output / f"{route}.jsonl",
            [
                {
                    k: r[k]
                    for k in (
                        "instance_id",
                        "task_type",
                        "base_commit",
                        "review_commit",
                        "source_row_sha256",
                    )
                }
                for r in records
                if r["task_type"] == route
            ],
        )
    manifest = {
        "schema_version": SCHEMA,
        "source_dataset": {
            "repo_id": source_repo,
            "revision": source_revision,
            "revision_attribution": "caller-declared; file hashes verified",
        },
        "input_parquet_sha256": inputs,
        "task_index_sha256": index_hashes,
        "counts": dict(Counter(r["task_type"] for r in records)),
        "outputs": {
            name: file_sha(output / name)
            for name in (
                "references.jsonl",
                "context.jsonl",
                "defect.jsonl",
                "clean.jsonl",
            )
        },
        "reference_semantics": (
            "Published annotation_view, already bound to review_commit; "
            "no history reconstructed"
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_bundle(root: Path) -> tuple[dict[str, dict], str]:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema_version"] != SCHEMA:
        raise ValueError("Unsupported reference bundle schema")
    expected = {"references.jsonl", "context.jsonl", "defect.jsonl", "clean.jsonl"}
    if set(manifest["outputs"]) != expected or any(
        file_sha(root / name) != value for name, value in manifest["outputs"].items()
    ):
        raise ValueError("Reference bundle files differ from manifest")
    rows = [
        json.loads(line)
        for line in (root / "references.jsonl").read_text().splitlines()
    ]
    records = {r["instance_id"]: r for r in rows}
    if len(records) != len(rows):
        raise ValueError("Duplicate reference bundle instance")
    digest = file_sha(manifest_path)
    for r in records.values():
        r["reference_bundle_sha256"] = digest
    return records, digest


def validate_trial(row: dict, references: dict[str, dict]) -> dict:
    iid = row.get("instance_id") or row.get("slug")
    ref = references.get(iid)
    if ref is None or row.get("task_type") != ref["task_type"]:
        raise ValueError(f"{iid}: trial is absent from the selected reference route")
    for field in BINDING_FIELDS:
        if row.get(field) != ref[field]:
            raise ValueError(f"{iid}: trial/reference binding differs: {field}")
    return ref


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-parquet", type=Path, nargs="+", required=True)
    parser.add_argument("--task-index", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    result = prepare(
        args.input_parquet,
        args.task_index,
        args.output_dir,
        args.source_repo,
        args.source_revision,
    )
    print(json.dumps(result["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
