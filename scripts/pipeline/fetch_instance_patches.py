#!/usr/bin/env python3
"""Fetch the `base_commit -> review_commit` diff for every instance.

The per-commit sidecar cannot produce this: it holds the commits an episode
*referenced*, not the full ancestry between the two trees, and a merge commit on
the path makes concatenation wrong anyway (only 34% of a 300-instance sample
reconstructed).  GitHub's compare endpoint returns the combined diff directly.

It also settles *which commit to check out*.  Compare is three-dot: the diff runs
from `merge_base(base, review)` to `review`, which is what the Files-changed tab
shows and therefore what the human reviewer read.  The pool's `base_commit` is
`pull_request.base.sha` -- the base branch's tip when the pull request was
captured -- and it has usually moved on since the branch point (one sample was
131 commits ahead of it).  Applying the diff there yields main-branch drift plus
the change, not the reviewed tree: 79 of 97 sampled patches applied, but only 35
landed on `review_commit`'s tree.  So the merge base is stored alongside the
diff and is the commit an instance tells a harness to check out.

Store: one sqlite per campaign, keyed by `repo@base..review`, so a rerun costs
nothing and a partial run resumes.  Every outcome is recorded, including the
ones with no patch (deleted repository, unreachable commit, diff too large),
because "we did not get one" and "there is none" have to stay distinguishable.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from lego_review.github.token_pool import TokenPool  # noqa: E402

API = "https://api.github.com"
SCHEMA = """
CREATE TABLE IF NOT EXISTS patches (
  key TEXT PRIMARY KEY, repo TEXT, base_sha TEXT, review_sha TEXT,
  merge_base_sha TEXT, compare_status TEXT, ahead_by INTEGER,
  behind_by INTEGER, total_commits INTEGER, files_changed INTEGER,
  status TEXT, http_status INTEGER, bytes INTEGER, sha256 TEXT,
  patch TEXT, fetched_at TEXT
);
CREATE INDEX IF NOT EXISTS patches_status ON patches(status);
"""


def targets(paths: list[Path]) -> list[tuple[str, str, str]]:
    seen: dict[str, tuple[str, str, str]] = {}
    for p in paths:
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                base = r.get("pr_base_sha") or r.get("base_commit")
                review = (r.get("review_commit") or r.get("chosen_snapshot")
                          or r.get("head_commit"))
                if not base or not review:
                    # No snapshot was ever bound to this pull request, so there
                    # is no revision to diff against.  Not an error: such rows
                    # exist in `defect_no_evidence` by construction.
                    continue
                key = f"{r['repo']}@{base}..{review}"
                seen[key] = (r["repo"], base, review)
    return [(k, *v) for k, v in seen.items()]


async def _get(client: httpx.AsyncClient, pool: TokenPool, url: str,
               accept: str) -> tuple[int, str]:
    """One GET with pooled tokens.  Returns (status, body); never raises for
    an HTTP outcome."""
    for attempt in range(5):
        token = await pool.acquire()
        try:
            resp = await client.get(url, headers={
                "Authorization": f"Bearer {token}",
                "Accept": accept,
                "X-GitHub-Api-Version": "2022-11-28"})
        except (httpx.TimeoutException, httpx.TransportError):
            await asyncio.sleep(2 * (attempt + 1))
            continue
        remaining = resp.headers.get("x-ratelimit-remaining")
        reset = resp.headers.get("x-ratelimit-reset")
        if remaining is not None and reset is not None:
            pool.update_remaining(token, int(remaining), float(reset))
        code = resp.status_code
        if code == 200:
            return 200, resp.text
        if code in (403, 429):
            if reset:
                pool.mark_exhausted(token, float(reset))
            await asyncio.sleep(1 + attempt)
            continue
        if code in (500, 502, 503, 504):
            await asyncio.sleep(2 * (attempt + 1))
            continue
        # 404 repo or commit gone; 422 no common ancestor or too many commits;
        # 406 diff too large; 451 access blocked.
        return code, ""
    return 0, ""


EMPTY = {"merge_base_sha": None, "compare_status": None, "ahead_by": None,
         "behind_by": None, "total_commits": None, "files_changed": None,
         "patch": None, "bytes": 0, "sha256": None}


async def one(client: httpx.AsyncClient, pool: TokenPool, repo: str,
              base: str, review: str) -> dict:
    """Compare twice: the JSON says where the branch actually forked, the diff
    media type gives the patch that applies there."""
    url = f"{API}/repos/{repo}/compare/{base}...{review}"
    code, body = await _get(client, pool, url, "application/vnd.github+json")
    if code != 200:
        return {**EMPTY, "status": f"http_{code}" if code else "retries_exhausted",
                "http_status": code or None}
    try:
        meta = json.loads(body)
    except json.JSONDecodeError:
        return {**EMPTY, "status": "bad_json", "http_status": 200}
    head = {
        "merge_base_sha": (meta.get("merge_base_commit") or {}).get("sha"),
        "compare_status": meta.get("status"),
        "ahead_by": meta.get("ahead_by"), "behind_by": meta.get("behind_by"),
        "total_commits": meta.get("total_commits"),
        "files_changed": len(meta.get("files") or []),
    }
    code, text = await _get(client, pool, url, "application/vnd.github.diff")
    if code != 200:
        return {**EMPTY, **head,
                "status": f"diff_http_{code}" if code else "retries_exhausted",
                "http_status": code or None}
    return {**head, "status": "ok", "http_status": 200, "patch": text,
            "bytes": len(text.encode()),
            "sha256": hashlib.sha256(text.encode()).hexdigest()}


async def run(args: argparse.Namespace) -> None:
    tokens = [t.strip() for t in args.tokens.read_text().splitlines() if t.strip()]
    pool = TokenPool(tokens)
    todo_all = targets(args.instances)
    args.store.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.store)
    db.executescript(SCHEMA)
    db.commit()
    done = {r[0] for r in db.execute("SELECT key FROM patches WHERE status='ok'")}
    todo = [t for t in todo_all if t[0] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo_all)} distinct diffs, {len(done)} already stored, "
          f"{len(todo)} to fetch, {len(tokens)} tokens", file=sys.stderr)

    t0 = time.time()
    sem = asyncio.Semaphore(args.concurrency)
    counts: dict[str, int] = {}
    written = 0
    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        async def work(item: tuple[str, str, str, str]) -> tuple[str, dict]:
            key, repo, base, review = item
            async with sem:
                return key, await one(client, pool, repo, base, review)
        pending = [asyncio.create_task(work(t)) for t in todo]
        for fut in asyncio.as_completed(pending):
            key, row = await fut
            repo, rest = key.split("@", 1)
            base, review = rest.split("..", 1)
            db.execute(
                "INSERT OR REPLACE INTO patches VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (key, repo, base, review, row["merge_base_sha"],
                 row["compare_status"], row["ahead_by"], row["behind_by"],
                 row["total_commits"], row["files_changed"], row["status"],
                 row["http_status"], row["bytes"], row["sha256"], row["patch"],
                 time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            written += 1
            if written % 200 == 0:
                db.commit()
                print(f"  {written}/{len(todo)} {time.time() - t0:.0f}s "
                      f"{counts}", file=sys.stderr)
    db.commit()
    sizes = [r[0] for r in db.execute(
        "SELECT bytes FROM patches WHERE status='ok' ORDER BY bytes")]
    manifest = {
        "schema_version": "instance_patch_store",
        "endpoint": "GET /repos/{repo}/compare/{base}...{review}"
                    " (Accept: application/vnd.github.diff)",
        "instances": [str(p) for p in args.instances],
        "store": str(args.store),
        "distinct_diffs": len(todo_all),
        "base_is_merge_base": db.execute(
            "SELECT COUNT(*) FROM patches WHERE status='ok' "
            "AND base_sha = merge_base_sha").fetchone()[0],
        "compare_status_counts": dict(db.execute(
            "SELECT compare_status, COUNT(*) FROM patches WHERE status='ok' "
            "GROUP BY compare_status").fetchall()),
        "fetched_now": written,
        "status_counts": counts,
        "bytes": {"total": sum(sizes), "median": sizes[len(sizes) // 2] if sizes else 0,
                  "p95": sizes[int(len(sizes) * 0.95)] if sizes else 0,
                  "max": sizes[-1] if sizes else 0},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    args.store.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--instances", type=Path, nargs="+", required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--tokens", type=Path,
                    default=Path(".secrets/github_tokens.valid.txt"),
                    help="UTF-8 file, one GitHub token per line; chmod 600")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--limit", type=int, default=None)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
