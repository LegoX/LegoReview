#!/usr/bin/env python3
"""Publish the instance configs to a Hugging Face dataset repository.

Each config becomes `<name>/instances.parquet` (what the dataset viewer and
`load_dataset` read) next to the jsonl the builder wrote, plus the build
manifest at the root.  Uploads are per file, so a config that is not ready yet
is simply absent and a later revision fills it in without touching the rest.

Reads no credentials of its own: `HF_TOKEN` from the environment, or a cached
login.  Nothing here decides admission -- it publishes what the builder built.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.json as paj
import pyarrow.parquet as pq
from huggingface_hub import HfApi


def to_parquet(src: Path, dst: Path) -> tuple[int, int]:
    table = paj.read_json(
        src, read_options=paj.ReadOptions(block_size=1 << 28))
    pq.write_table(table, dst, compression="zstd", compression_level=9)
    return table.num_rows, dst.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--instance-dir", type=Path, required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--readme", type=Path, default=None)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--message", default="upload instance configs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    api = HfApi()
    if not args.dry_run:
        api.create_repo(args.repo, repo_type="dataset", private=args.private,
                        exist_ok=True)
    work = args.instance_dir / "_parquet"
    work.mkdir(exist_ok=True)
    report = {}
    for name in args.configs:
        src = args.instance_dir / f"{name}.jsonl"
        if not src.exists() or src.stat().st_size == 0:
            report[name] = "empty or missing -- skipped"
            continue
        dst = work / f"{name}.parquet"
        rows, size = to_parquet(src, dst)
        report[name] = {"rows": rows, "parquet_bytes": size}
        if args.dry_run:
            continue
        api.upload_file(path_or_fileobj=str(dst), repo_id=args.repo,
                        repo_type="dataset",
                        path_in_repo=f"{name}/instances.parquet",
                        commit_message=f"{args.message}: {name}")
    manifest = args.instance_dir / "manifest.json"
    if manifest.exists() and not args.dry_run:
        api.upload_file(path_or_fileobj=str(manifest), repo_id=args.repo,
                        repo_type="dataset", path_in_repo="manifest.json",
                        commit_message=f"{args.message}: manifest")
    if args.readme and args.readme.exists() and not args.dry_run:
        api.upload_file(path_or_fileobj=str(args.readme), repo_id=args.repo,
                        repo_type="dataset", path_in_repo="README.md",
                        commit_message=f"{args.message}: card")
    print(json.dumps({"repo": args.repo, "configs": report,
                      "dry_run": args.dry_run}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
