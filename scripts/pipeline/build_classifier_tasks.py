#!/usr/bin/env python3
"""Materialise Harbor tasks from a classifier corpus (document + diffs).

The task input is a directory. `environment/input/`
receives `pr.md` and `diffs/*.diff`, every one verified against the hash the
corpus index recorded, and `task_manifest.json` binds all of them plus the
instruction. A task can therefore never be built around a diff that changed
after the corpus was signed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pipeline.classifier_task_utils import (  # noqa: E402
    _corpus_route,
    _sha256,
    _with_extra_hosts,
)

SCHEMA_VERSION = "pr_classifier_harbor_tasks"
TEMPLATES = {
    "defect": PROJECT_ROOT / "harbor/pr_classifier/template",
    "clean": PROJECT_ROOT / "harbor/pr_classifier/template",
}
INSTRUCTIONS = {
    "defect": PROJECT_ROOT / "instructions/pr_classifier/classify.md",
    "clean": PROJECT_ROOT / "instructions/pr_classifier/classify_clean.md",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image", default="lego-review-classifier:1.33.0",
                        help="runtime image (SDK effort max, no recovery "
                             "turn, sticky upstream)")
    parser.add_argument("--agent-timeout-sec", type=float, default=2700.0)
    parser.add_argument("--timeout-tiers", default="150000:2700,500000:3600,inf:5400",
                        help="input bytes (pr.md + diffs) -> agent timeout")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--route", choices=sorted(TEMPLATES))
    parser.add_argument("--template", type=Path)
    parser.add_argument("--instruction", type=Path)
    parser.add_argument("--include-slugs", type=Path, metavar="FILE")
    parser.add_argument("--extra-host", action="append", default=[],
                        metavar="HOST:IP")
    parser.add_argument("--workers", type=int, default=1,
                        help="copy/verify this many tasks concurrently (I/O bound)")
    args = parser.parse_args()

    route = args.route or _corpus_route(args.corpus)
    template = args.template or TEMPLATES[route]
    instruction_path = args.instruction or INSTRUCTIONS[route]
    instruction = instruction_path.read_text()
    compose = _with_extra_hosts((template / "docker-compose.yaml").read_text(),
                                args.extra_host)
    test_sh = (template / "test.sh").read_text()
    task_toml = (template / "task.toml.tmpl").read_text()
    include = None
    if args.include_slugs:
        include = {ln.strip() for ln in args.include_slugs.read_text().splitlines()
                   if ln.strip()}

    tiers: list[tuple[float, float]] = []
    for item in args.timeout_tiers.split(","):
        limit, seconds = item.split(":")
        tiers.append((float("inf") if limit == "inf" else float(limit),
                      float(seconds)))
    tiers.sort()

    def timeout_for(size: int) -> float:
        for limit, seconds in tiers:
            if size <= limit:
                return max(seconds, args.agent_timeout_sec)
        return args.agent_timeout_sec

    started = time.monotonic()
    built = mismatched = missing = skipped_existing = 0
    tier_counts: dict[str, int] = {}

    def build_one(row: dict) -> str:
        """Copy and verify one task; returns built / missing / mismatched /
        skipped_existing / a tier key prefixed with `built:`."""
        slug = row["slug"]
        source = args.corpus / "documents" / row["shard"] / slug
        if not (source / "pr.md").exists():
            return "missing"
        document = (source / "pr.md").read_bytes()
        if hashlib.sha256(document).hexdigest() != row["sha256"]:
            return "mismatched"
        files = {"environment/input/pr.md": document}
        for name, meta in (row.get("diffs") or {}).items():
            # index keys are relative to the document dir since the
            # pre-constructed views were added; older corpora used bare
            # diff names, which live under diffs/
            path = source / (name if "/" in name else f"diffs/{name}")
            if not path.exists():
                return "mismatched"
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != meta["sha256"]:
                return "mismatched"
            rel = name if "/" in name else f"diffs/{name}"
            files[f"environment/input/{rel}"] = content
        task_dir = args.output_dir / "tasks" / slug
        size = row["bytes"] + sum(
            m["bytes"] for m in (row.get("diffs") or {}).values())
        timeout = timeout_for(size)
        files.update({
            "instruction.md": instruction.encode("utf-8"),
            "environment/docker-compose.yaml": compose.encode("utf-8"),
            "tests/test.sh": test_sh.encode("utf-8"),
            "task.toml": task_toml.format(
                slug=slug, repo=row["repo"], number=row["pr_number"],
                agent_timeout_sec=timeout, image=args.image).encode("utf-8"),
        })
        task_manifest = {
            "schema_version": SCHEMA_VERSION, "slug": slug,
            "repo": row["repo"], "pr_number": row["pr_number"],
            "episode_id": row["episode_id"], "shard": row["shard"],
            "route": route,
            "document_sha256": row["sha256"],
            "document_bytes": row["bytes"],
            "diffs": row.get("diffs") or {},
            "snapshots": row.get("snapshots") or [],
            "instruction_sha256": _sha256(instruction),
            **{key: row[key] for key in (
                "source_route", "exact_head_approver_count",
                "head_commit", "callbacks") if key in row},
            "files_sha256": {
                name: hashlib.sha256(content).hexdigest()
                for name, content in sorted(files.items())
            },
        }
        manifest_path = task_dir / "environment/input/task_manifest.json"
        if manifest_path.exists():
            same_manifest = json.loads(manifest_path.read_text()) == task_manifest
            actual_files = {
                str(path.relative_to(task_dir))
                for path in task_dir.rglob("*") if path.is_file()
            }
            expected_files = set(files) | {"environment/input/task_manifest.json"}
            if (same_manifest and actual_files == expected_files
                    and all((task_dir / name).read_bytes() == content
                            for name, content in files.items())):
                return "skipped_existing"
            raise RuntimeError(
                f"{task_dir}: completed task differs from the bound inputs or "
                "current templates (or has an older unbound manifest); "
                "use a new --output-dir")
        if task_dir.exists() and any(task_dir.iterdir()):
            raise RuntimeError(
                f"{task_dir}: incomplete task exists; use a new --output-dir")
        for name, content in files.items():
            path = task_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        (task_dir / "tests/test.sh").chmod(0o755)
        (task_dir / "environment/input/diffs").mkdir(exist_ok=True)
        # Write the receipt last; interrupted tasks cannot look complete.
        manifest_path.write_text(
            json.dumps(task_manifest, ensure_ascii=False), encoding="utf-8")
        return f"built:{int(timeout)}"

    rows: list[dict] = []
    with (args.corpus / "documents.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "render_failed":
                continue
            if include is not None and row["slug"] not in include:
                continue
            rows.append(row)
            if args.limit and len(rows) >= args.limit:
                break
    if args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(args.workers) as ex:
            outcomes = list(ex.map(build_one, rows))
    else:
        outcomes = [build_one(r) for r in rows]
    for outcome in outcomes:
        if outcome.startswith("built:"):
            built += 1
            tier = outcome.split(":", 1)[1]
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
        elif outcome == "missing":
            missing += 1
        elif outcome == "mismatched":
            mismatched += 1
        else:
            skipped_existing += 1

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "corpus": str(args.corpus), "route": route,
        "template": str(template), "extra_hosts": list(args.extra_host),
        "instruction": str(instruction_path),
        "instruction_sha256": _sha256(instruction),
        "image": args.image, "agent_timeout_sec": args.agent_timeout_sec,
        "timeout_tiers": args.timeout_tiers,
        "tasks_per_timeout": dict(sorted(tier_counts.items())),
        "tasks_built": built, "documents_missing": missing,
        "documents_hash_mismatch": mismatched,
        "skipped_already_built": skipped_existing,
        "include_slugs": str(args.include_slugs) if args.include_slugs else None,
        "layout": "flat",
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
