#!/usr/bin/env python3
"""Render classifier documents with their conversation and snapshot diffs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lego_review.pr_episode.commit_patch_enrich import (  # noqa: E402
    CommitPatchCheckpoint,
)
from scripts.pipeline.classifier_corpus import (  # noqa: E402
    ROUTE_SETS,
    _shard,
    iter_pool,
    route_keys,
)
from scripts.pipeline.classifier_documents import CALLBACKS_FIELD  # noqa: E402
from scripts.pipeline.render_pr_conversation import (  # noqa: E402
    SCHEMA_VERSION,
    Context,
    render,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_slugs(path: Path) -> set[str]:
    slugs: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                slugs.add(str(json.loads(line)["instance_id"]))
            else:
                slugs.add(line)
    return slugs


class ReviewContext:
    """Read-only view of one or more review-context checkpoints.

    The first directory is the main crawl (comments + reviewed snapshots);
    later ones add snapshot rows -- the per-commit cumulative diffs live in a
    separate checkpoint because a running collector holds the main one.
    """

    def __init__(self, directories: list[Path]) -> None:
        self.conns = []
        for directory in directories:
            path = directory / "checkpoint.sqlite3"
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            self.conns.append(conn)
        self.conn = self.conns[0]

    def done(self, slug: str) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM pr_done WHERE slug = ?", (slug,)).fetchone() is not None

    def load(self, slug: str, repo: str, base_sha: str) -> Context:
        ctx = Context()
        row = self.conn.execute(
            "SELECT status, payload_json FROM comments WHERE slug = ?",
            (slug,)).fetchone()
        if row is not None and row["status"] == "complete":
            payload = json.loads(row["payload_json"])
            ctx.comments_collected = True
            for comment in payload.get("comments") or []:
                try:
                    ctx.comments[int(comment["id"])] = comment
                except (KeyError, TypeError, ValueError):
                    continue
        for conn in self.conns:
            for srow in conn.execute(
                    "SELECT sha, status, payload_json FROM snapshots "
                    "WHERE repo = ? AND base_sha = ?", (repo, base_sha)):
                if srow["status"] in ("complete", "partial"):
                    ctx.snapshots.setdefault(str(srow["sha"]).lower(),
                                             json.loads(srow["payload_json"]))
        return ctx


def attach_commits(pr: dict[str, Any], ctx: Context,
                   patches: CommitPatchCheckpoint) -> None:
    repo = str(pr.get("repo") or "")
    for commit in pr.get("commits") or []:
        sha = str(commit.get("oid") or "").lower()
        if len(sha) != 40:
            continue
        try:
            record = patches.get_commit(repo, sha)
        except RuntimeError:
            record = None
        if record is not None:
            ctx.commits[sha] = record


_WORKER: dict[str, Any] = {}


def _init_worker(review_dirs: list[str], commit_db: str) -> None:
    """Each worker process opens its own read-only sidecar connections."""

    _WORKER["review"] = ReviewContext([Path(d) for d in review_dirs])
    _WORKER["patches"] = CommitPatchCheckpoint(Path(commit_db))


def _render_one(job: dict[str, Any]) -> dict[str, Any]:
    """Render one pull request and write its files; returns the index row plus
    the byte totals. Runs in a worker (or inline when --workers 1)."""

    pr, slug, key, route, facts = (job["pr"], job["slug"], tuple(job["key"]),
                                   job["route"], job["facts"])
    documents = Path(job["documents"])
    review, patches = _WORKER["review"], _WORKER["patches"]
    ctx = review.load(slug, key[0], str(pr.get("base_commit") or ""))
    attach_commits(pr, ctx, patches)
    try:
        document, diffs, rendered = render(pr, ctx, route=route)
    except Exception as error:  # noqa: BLE001 - recorded, never silent
        return {"row": {"slug": slug, "repo": key[0], "pr_number": key[1],
                        "status": "render_failed",
                        "error": f"{type(error).__name__}: {error}"[:300]},
                "failed": True}
    shard = _shard(slug)
    target = documents / shard / slug
    (target / "diffs").mkdir(parents=True, exist_ok=True)
    raw = document.encode()
    (target / "pr.md").write_bytes(raw)
    # `diffs` holds every side file: `S1.diff` / `E007.diff` go under diffs/,
    # while names with a directory keep it.
    diff_index: dict[str, dict[str, Any]] = {}
    diff_bytes = 0
    for name, text in sorted(diffs.items()):
        data = text.encode()
        rel = name if "/" in name else f"diffs/{name}"
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        (target / rel).write_bytes(data)
        diff_index[rel] = {"bytes": len(data), "sha256": _sha256(data)}
        diff_bytes += len(data)
    row = {
        "slug": slug, "repo": key[0], "pr_number": key[1],
        "episode_id": f"github:{key[0]}:pull:{key[1]}",
        "shard": shard, "bytes": len(raw), "sha256": _sha256(raw),
        "source_line_sha256": job["source_sha"], "route": route,
        "diffs": diff_index, **rendered,
    }
    if route == "clean":
        wrapper = pr.get(CALLBACKS_FIELD)
        row.update({**facts, "head_commit": pr.get("head_commit"),
                    "callbacks": (len(wrapper.get("callbacks") or [])
                                  if isinstance(wrapper, dict)
                                  else "not_collected")})
    return {"row": row, "failed": False, "document_bytes": len(raw),
            "diff_bytes": diff_bytes, "diff_files": len(diffs)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--review-context", type=Path, nargs="+", required=True,
                        help="checkpoint dirs; the first is the main crawl")
    parser.add_argument("--commit-patches", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--route", choices=sorted(ROUTE_SETS), default="defect")
    parser.add_argument("--routes", help="override gate routes, comma-separated")
    parser.add_argument("--slugs", type=Path,
                        help="restrict to these slugs (txt or jsonl instance_id)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1,
                        help="render in this many processes (1 = inline); the "
                             "output is the same, documents.jsonl order is not")
    parser.add_argument("--allow-missing-context", action="store_true",
                        help="render pull requests whose crawl is not done")
    args = parser.parse_args()

    handoff = json.loads(args.handoff.read_text())
    canonical = handoff["canonical_pr_episode_input"]
    routes = ({r.strip() for r in args.routes.split(",") if r.strip()}
              if args.routes else set(ROUTE_SETS[args.route]))
    started = time.monotonic()
    wanted = route_keys(args.decisions, routes)
    only = load_slugs(args.slugs) if args.slugs else None
    print(f"{len(wanted)} pull requests on routes {sorted(routes)}"
          + (f", restricted to {len(only)} slugs" if only else ""), file=sys.stderr)

    review = ReviewContext(list(args.review_context))  # for `done` checks
    documents = args.output_dir / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    index_path = args.output_dir / "documents.jsonl"

    counts = {"seen": 0, "written": 0, "skipped_off_route": 0,
              "skipped_not_in_slugs": 0, "skipped_context_missing": 0,
              "render_failed": 0}
    totals = {"document_bytes": 0, "diff_bytes": 0, "diff_files": 0}
    review_dirs = [str(p) for p in args.review_context]
    commit_db = str(args.commit_patches / "checkpoint.sqlite3")
    pool_exec = None
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        pool_exec = ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                        initargs=(review_dirs, commit_db))
    else:
        _init_worker(review_dirs, commit_db)
    pending: list[Any] = []

    def absorb(result: dict[str, Any], index: Any) -> None:
        index.write(json.dumps(result["row"], ensure_ascii=False) + "\n")
        if result["failed"]:
            counts["render_failed"] += 1
            return
        counts["written"] += 1
        for k in ("document_bytes", "diff_bytes", "diff_files"):
            totals[k] += result[k]
        if counts["written"] % 1000 == 0:
            print(f"  {counts['written']} written "
                  f"({time.monotonic() - started:.0f}s)", file=sys.stderr)

    submitted = 0
    with index_path.open("w", encoding="utf-8") as index:
        for source_sha, pr in iter_pool(args.pool):
            counts["seen"] += 1
            key = (str(pr.get("repo")), int(pr.get("number")))
            facts = wanted.get(key)
            if facts is None:
                counts["skipped_off_route"] += 1
                continue
            slug = f"{key[0].replace('/', '__')}__{key[1]}"
            if only is not None and slug not in only:
                counts["skipped_not_in_slugs"] += 1
                continue
            if not review.done(slug) and not args.allow_missing_context:
                counts["skipped_context_missing"] += 1
                continue
            job = {"pr": pr, "slug": slug, "key": key, "route": args.route,
                   "facts": facts, "documents": str(documents),
                   "source_sha": source_sha}
            submitted += 1
            if pool_exec is None:
                absorb(_render_one(job), index)
            else:
                pending.append(pool_exec.submit(_render_one, job))
                if len(pending) >= args.workers * 4:
                    done_now = [f for f in pending if f.done()]
                    if not done_now:
                        done_now = [pending[0]]
                    for f in done_now:
                        absorb(f.result(), index)
                        pending.remove(f)
            if args.limit and submitted >= args.limit:
                break
            if only is not None and submitted >= len(only):
                break
        for f in pending:
            absorb(f.result(), index)
    if pool_exec is not None:
        pool_exec.shutdown()

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "corpus": "pr_classifier_documents",
        "route": args.route, "routes": sorted(routes),
        "source": {
            "pool": str(args.pool), "declared_sha256": canonical["sha256"],
            "declared_rows": canonical["rows"], "rows_seen": counts["seen"],
            "decisions": str(args.decisions),
            "slugs": str(args.slugs) if args.slugs else None,
            "review_context": [str(p) for p in args.review_context],
            "commit_patches": str(args.commit_patches),
        },
        "renderer_sha256": _sha256(
            (PROJECT_ROOT / "scripts/pipeline/render_pr_conversation.py")
            .read_bytes()),
        "counts": counts, "totals": totals, "workers": args.workers,
        "attaches_repository_code": True,
        "layout": "documents/<shard>/<slug>/{pr.md,diffs/*.diff}",
        "index": str(index_path),
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": counts, "totals": totals}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
