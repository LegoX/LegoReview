#!/usr/bin/env python3
"""Bind a verified PR filter result and prepare indexes for instance assembly."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lego_review.pr_filter.runner import verify_output


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    verify_output(args.filter_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = args.filter_dir / "accepted.jsonl"
    seen = set()
    paths = [args.output_dir / n for n in ("context.jsonl", "commits.jsonl")]
    with (
        source.open() as stream,
        paths[0].open("w") as context,
        paths[1].open("w") as commits,
    ):
        for line in stream:
            row = json.loads(line)
            slug = f"{row['repo'].replace('/', '__')}__{row['number']}"
            if slug in seen:
                raise ValueError(f"Duplicate PR: {slug}")
            seen.add(slug)
            context.write(
                json.dumps(
                    {
                        "slug": slug,
                        **{k: row.get(k) for k in ("repo", "number", "title", "body")},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            commits.write(
                json.dumps(
                    {
                        "slug": slug,
                        **{k: row.get(k) for k in ("base_commit", "head_commit")},
                    }
                )
                + "\n"
            )
    handoff = {
        "schema_version": "pr_episode_input_handoff",
        "status": "final",
        "source_artifact": {
            "manifest": str((args.filter_dir / "manifest.json").resolve()),
            "manifest_sha256": digest(args.filter_dir / "manifest.json"),
        },
        "canonical_pr_episode_input": {
            "path": str(source.resolve()),
            "rows": len(seen),
            "size_bytes": source.stat().st_size,
            "sha256": digest(source),
        },
        "indexes": {
            p.name: {"path": str(p.resolve()), "sha256": digest(p)} for p in paths
        },
    }
    (args.output_dir / "handoff.json").write_text(json.dumps(handoff, indent=2) + "\n")
    print(json.dumps(handoff, indent=2))


if __name__ == "__main__":
    main()
