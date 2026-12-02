#!/usr/bin/env python3
"""Collect review comments and reviewed-snapshot diffs into resumable sidecars."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import os
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lego_review.pr_episode.commit_patch_enrich import (  # noqa: E402
    GitHubRESTClient,
    GitHubRESTError,
    RESTResult,
    _next_link,
    canonical_sha256,
    load_tokens,
)

LOGGER = logging.getLogger("lego_review.review_context")

SCHEMA_VERSION = "pr_review_context_sidecar"
CAMPAIGN_SCHEMA_VERSION = "pr_review_context_campaign"
COMMENTS_ENDPOINT = "GET /repos/{owner}/{repo}/pulls/{number}/comments"
COMPARE_ENDPOINT = "GET /repos/{owner}/{repo}/compare/{base}...{head}"
PER_PAGE = 100
#: GitHub documents 300 files per compare page and 3,000 in total; the
#: commit-detail sidecar pages the same way.
MAX_COMPARE_PAGES = 30
TERMINAL = frozenset({"complete", "partial", "unavailable"})

COMMENT_FIELDS = (
    "id", "in_reply_to_id", "pull_request_review_id", "created_at",
    "updated_at", "path", "diff_hunk", "original_commit_id", "commit_id",
    "position", "original_position", "line", "original_line", "start_line",
    "original_start_line", "side", "start_side", "subject_type",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def slug_of(repo: str, number: int) -> str:
    """The instance-set identity: ``owner__repo__number``."""

    return f"{repo.replace('/', '__')}__{number}"


# ---------------------------------------------------------------------------
# Source scan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourcePR:
    ordinal: int
    slug: str
    repo: str
    number: int
    base_sha: str
    head_sha: str | None
    snapshot_shas: tuple[str, ...]
    row_sha256: str
    priority: int
    commit_shas: tuple[str, ...] = ()


def scan_source(path: Path, priority: set[str]) -> tuple[list[SourcePR], str]:
    """Stream the frozen pool once: per-PR facts plus the whole-file SHA-256."""

    digest = hashlib.sha256()
    out: list[SourcePR] = []
    with path.open("rb") as handle:
        for ordinal, raw in enumerate(handle):
            digest.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            repo = str(row["repo"])
            number = int(row["number"])
            shas: list[str] = []
            for review in row.get("reviews") or []:
                sha = review.get("commit_id")
                if isinstance(sha, str) and len(sha) == 40 and sha not in shas:
                    shas.append(sha)
            head = row.get("head_commit")
            head = head if isinstance(head, str) and len(head) == 40 else None
            if head and head not in shas:
                shas.append(head)
            slug = slug_of(repo, number)
            commits = tuple(str(c.get("oid")).lower() for c in row.get("commits") or []
                            if isinstance(c.get("oid"), str) and len(c["oid"]) == 40)
            out.append(SourcePR(
                ordinal=ordinal, slug=slug, repo=repo, number=number,
                base_sha=str(row.get("base_commit") or ""), head_sha=head,
                snapshot_shas=tuple(shas),
                row_sha256=hashlib.sha256(raw).hexdigest(),
                priority=1 if slug in priority else 0,
                commit_shas=commits,
            ))
    return out, digest.hexdigest()


def load_priority(paths: Iterable[Path]) -> set[str]:
    """Slugs from jsonl rows with `instance_id`, or from plain slug lines."""

    slugs: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                slugs.add(str(json.loads(line)["instance_id"])
                          if line.startswith("{") else line)
    return slugs


class ReadOnlySnapshots:
    """A read-only view of another checkpoint's snapshot rows (WAL reader), so
    a second collector can reuse fetched compares without touching the DB a
    running collector is writing to."""

    def __init__(self, path: Path) -> None:
        self.conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row

    def snapshot_row(self, repo: str, base: str, sha: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM snapshots WHERE repo = ? AND base_sha = ? AND sha = ?",
            (repo, base, sha)).fetchone()


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


class Checkpoint:
    """SQLite sidecar. One writer (the event-loop thread); WAL for readers."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS source_prs (
                slug TEXT PRIMARY KEY, ordinal INTEGER NOT NULL,
                repo TEXT NOT NULL, number INTEGER NOT NULL,
                base_sha TEXT NOT NULL, head_sha TEXT,
                snapshot_shas_json TEXT NOT NULL,
                source_row_sha256 TEXT NOT NULL, priority INTEGER NOT NULL,
                commit_shas_json TEXT NOT NULL DEFAULT '[]');
            CREATE TABLE IF NOT EXISTS comments (
                slug TEXT PRIMARY KEY, status TEXT NOT NULL,
                attempts INTEGER NOT NULL, payload_json TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS snapshots (
                repo TEXT NOT NULL, base_sha TEXT NOT NULL, sha TEXT NOT NULL,
                status TEXT NOT NULL, attempts INTEGER NOT NULL,
                payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (repo, base_sha, sha));
            CREATE TABLE IF NOT EXISTS pr_done (
                slug TEXT PRIMARY KEY, summary_json TEXT NOT NULL,
                done_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pr_done_commits (
                slug TEXT PRIMARY KEY, summary_json TEXT NOT NULL,
                done_at TEXT NOT NULL);
            """
        )
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(source_prs)")}
        if "commit_shas_json" not in cols:
            self.conn.execute("ALTER TABLE source_prs ADD COLUMN commit_shas_json "
                              "TEXT NOT NULL DEFAULT '[]'")

    def close(self) -> None:
        self.conn.close()

    # -- campaign binding --------------------------------------------------

    def get_meta(self, key: str) -> Any:
        row = self.conn.execute(
            "SELECT value_json FROM metadata WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value_json) VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False, sort_keys=True)))

    def bind_source(self, prs: list[SourcePR]) -> None:
        self.conn.execute("BEGIN")
        self.conn.executemany(
            "INSERT OR REPLACE INTO source_prs VALUES (?,?,?,?,?,?,?,?,?,?)",
            ((p.slug, p.ordinal, p.repo, p.number, p.base_sha, p.head_sha,
              json.dumps(list(p.snapshot_shas)), p.row_sha256, p.priority,
              json.dumps(list(p.commit_shas)))
             for p in prs))
        self.conn.execute("COMMIT")

    def source_prs(self) -> list[SourcePR]:
        rows = self.conn.execute(
            "SELECT * FROM source_prs ORDER BY priority DESC, ordinal").fetchall()
        return [SourcePR(
            ordinal=r["ordinal"], slug=r["slug"], repo=r["repo"],
            number=r["number"], base_sha=r["base_sha"], head_sha=r["head_sha"],
            snapshot_shas=tuple(json.loads(r["snapshot_shas_json"])),
            row_sha256=r["source_row_sha256"], priority=r["priority"],
            commit_shas=tuple(json.loads(r["commit_shas_json"] or "[]")),
        ) for r in rows]

    # -- progress ----------------------------------------------------------

    def done_slugs(self, table: str = "pr_done") -> set[str]:
        return {r[0] for r in self.conn.execute(f"SELECT slug FROM {table}")}

    def comments_row(self, slug: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM comments WHERE slug = ?", (slug,)).fetchone()

    def snapshot_row(self, repo: str, base: str, sha: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM snapshots WHERE repo = ? AND base_sha = ? AND sha = ?",
            (repo, base, sha)).fetchone()

    def put_comments(self, slug: str, status: str, payload: Mapping[str, Any],
                     attempts: int) -> None:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        self.conn.execute(
            "INSERT OR REPLACE INTO comments VALUES (?,?,?,?,?,?)",
            (slug, status, attempts, text, canonical_sha256(payload), _utc_now()))

    def put_snapshot(self, repo: str, base: str, sha: str, status: str,
                     payload: Mapping[str, Any], attempts: int) -> None:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        self.conn.execute(
            "INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?,?,?,?,?)",
            (repo, base, sha, status, attempts, text, canonical_sha256(payload),
             _utc_now()))

    def mark_done(self, slug: str, summary: Mapping[str, Any],
                  table: str = "pr_done") -> None:
        self.conn.execute(
            f"INSERT OR REPLACE INTO {table} VALUES (?,?,?)",
            (slug, json.dumps(summary, sort_keys=True), _utc_now()))

    def counts(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        out["source_prs"] = self.conn.execute(
            "SELECT COUNT(*) FROM source_prs").fetchone()[0]
        out["source_prs_priority"] = self.conn.execute(
            "SELECT COUNT(*) FROM source_prs WHERE priority = 1").fetchone()[0]
        out["pr_done"] = self.conn.execute(
            "SELECT COUNT(*) FROM pr_done").fetchone()[0]
        out["pr_done_priority"] = self.conn.execute(
            "SELECT COUNT(*) FROM pr_done d JOIN source_prs s ON s.slug = d.slug "
            "WHERE s.priority = 1").fetchone()[0]
        out["comments"] = dict(self.conn.execute(
            "SELECT status, COUNT(*) FROM comments GROUP BY status").fetchall())
        out["snapshots"] = dict(self.conn.execute(
            "SELECT status, COUNT(*) FROM snapshots GROUP BY status").fetchall())
        return out


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------


def _comment(value: Mapping[str, Any]) -> dict[str, Any]:
    user = value.get("user") or {}
    out = {field: value.get(field) for field in COMMENT_FIELDS}
    out["user"] = user.get("login") if isinstance(user, Mapping) else None
    out["user_type"] = user.get("type") if isinstance(user, Mapping) else None
    body = value.get("body")
    out["body_sha256"] = (
        hashlib.sha256(body.encode("utf-8")).hexdigest()
        if isinstance(body, str) else None)
    return out


def _file(value: Mapping[str, Any]) -> dict[str, Any]:
    patch = value.get("patch")
    return {
        "path": str(value.get("filename")),
        "previous_path": (str(value["previous_filename"])
                          if value.get("previous_filename") else None),
        "status": value.get("status"),
        "additions": value.get("additions"),
        "deletions": value.get("deletions"),
        "changes": value.get("changes"),
        "patch": patch if isinstance(patch, str) else None,
        "patch_available": isinstance(patch, str),
    }


def _receipt(result: RESTResult) -> dict[str, Any]:
    return dict(result.receipt)


class Fetcher:
    def __init__(self, client: GitHubRESTClient, captured_at: str) -> None:
        self.client = client
        self.captured_at = captured_at

    async def comments(self, pr: SourcePR) -> tuple[str, dict[str, Any]]:
        """All review comments of one PR, paged by Link. 404 is terminal."""

        url = f"repos/{pr.repo}/pulls/{pr.number}/comments"
        params: dict[str, Any] | None = {"per_page": PER_PAGE}
        items: list[dict[str, Any]] = []
        receipts: list[dict[str, Any]] = []
        pages = 0
        while url:
            result = await self.client.get(url, params=params)
            receipts.append(_receipt(result))
            pages += 1
            if result.status_code == 404:
                return "unavailable", self._base(pr, receipts, reason="http_404")
            if result.status_code != 200 or not isinstance(result.body, list):
                raise GitHubRESTError(
                    f"comments_http_{result.status_code}", retryable=True,
                    detail=str(result.body)[:200])
            items.extend(_comment(c) for c in result.body if isinstance(c, Mapping))
            url = _next_link(result.headers.get("link"))
            params = None
        payload = self._base(pr, receipts)
        payload.update({"comments": items, "pages": pages})
        return "complete", payload

    async def compare(self, pr: SourcePR, sha: str) -> tuple[str, dict[str, Any]]:
        """The PR's diff at ``sha``: three-dot compare against the base SHA."""

        path = f"repos/{pr.repo}/compare/{pr.base_sha}...{sha}"
        files: list[dict[str, Any]] = []
        receipts: list[dict[str, Any]] = []
        head: dict[str, Any] | None = None
        for page in range(1, MAX_COMPARE_PAGES + 1):
            result = await self.client.get(
                path, params={"per_page": PER_PAGE, "page": page})
            receipts.append(_receipt(result))
            if result.status_code == 404:
                return "unavailable", self._base(pr, receipts, sha=sha,
                                                 reason="http_404")
            if result.status_code == 422:
                # "no common ancestor" or a malformed range: nothing to diff.
                return "unavailable", self._base(pr, receipts, sha=sha,
                                                 reason="http_422")
            if result.status_code != 200 or not isinstance(result.body, Mapping):
                raise GitHubRESTError(
                    f"compare_http_{result.status_code}", retryable=True,
                    detail=str(result.body)[:200])
            body = result.body
            if head is None:
                merge_base = body.get("merge_base_commit") or {}
                head = {
                    "status": body.get("status"),
                    "ahead_by": body.get("ahead_by"),
                    "behind_by": body.get("behind_by"),
                    "total_commits": body.get("total_commits"),
                    "merge_base_sha": (merge_base.get("sha")
                                       if isinstance(merge_base, Mapping) else None),
                    "commit_shas": [c.get("sha") for c in body.get("commits") or []
                                    if isinstance(c, Mapping)],
                }
            page_files = [_file(f) for f in body.get("files") or []
                          if isinstance(f, Mapping)]
            files.extend(page_files)
            if len(page_files) < PER_PAGE:
                break
        else:
            page = MAX_COMPARE_PAGES + 1
        payload = self._base(pr, receipts, sha=sha)
        payload.update(head or {})
        payload["files"] = files
        payload["pages"] = min(page, MAX_COMPARE_PAGES)
        truncated = page > MAX_COMPARE_PAGES
        payload["files_truncated"] = truncated
        payload["patch_missing_files"] = sum(1 for f in files
                                             if not f["patch_available"])
        return ("partial" if truncated else "complete"), payload

    def _base(self, pr: SourcePR, receipts: list[dict[str, Any]], *,
              sha: str | None = None, reason: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "slug": pr.slug, "repo": pr.repo,
            "number": pr.number, "captured_at": self.captured_at,
            "request_receipts": receipts,
        }
        if sha is not None:
            out.update({"base_sha": pr.base_sha, "sha": sha})
        if reason is not None:
            out["reason"] = reason
        return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


async def process_pr(pr: SourcePR, fetcher: Fetcher, ckpt: Checkpoint,
                     stats: Counter, commits_too: bool = False,
                     seen_elsewhere: "ReadOnlySnapshots | None" = None) -> None:
    # 1. comments (reuse a terminal row from an earlier, interrupted pass)
    row = ckpt.comments_row(pr.slug)
    if row is not None and row["status"] in TERMINAL:
        status, payload = row["status"], json.loads(row["payload_json"])
        stats["comments_reused"] += 1
    else:
        attempts = (row["attempts"] if row is not None else 0) + 1
        try:
            status, payload = await fetcher.comments(pr)
        except GitHubRESTError as exc:
            ckpt.put_comments(pr.slug, "error",
                              {"slug": pr.slug, "error": exc.code,
                               "detail": exc.detail}, attempts)
            stats["comments_error"] += 1
            return
        ckpt.put_comments(pr.slug, status, payload, attempts)
        stats[f"comments_{status}"] += 1

    # 2. snapshots: the reviews' commits, the head, and whatever the comments
    #    turned out to anchor to (a pending-review comment can name a commit no
    #    review record does).
    shas = list(pr.snapshot_shas)
    for comment in payload.get("comments") or []:
        sha = comment.get("original_commit_id")
        if isinstance(sha, str) and len(sha) == 40 and sha not in shas:
            shas.append(sha)
    if commits_too:
        # Collect both diff views for each commit on the final chain.
        for sha in pr.commit_shas:
            if sha not in shas:
                shas.append(sha)
    summary: Counter = Counter()
    if not pr.base_sha:
        summary["no_base_sha"] = len(shas)
        shas = []
    for sha in shas:
        srow = ckpt.snapshot_row(pr.repo, pr.base_sha, sha)
        if (srow is None or srow["status"] not in TERMINAL) and seen_elsewhere:
            other = seen_elsewhere.snapshot_row(pr.repo, pr.base_sha, sha)
            if other is not None and other["status"] in TERMINAL:
                ckpt.put_snapshot(pr.repo, pr.base_sha, sha, other["status"],
                                  json.loads(other["payload_json"]),
                                  other["attempts"])
                srow = ckpt.snapshot_row(pr.repo, pr.base_sha, sha)
                stats["snapshots_copied"] += 1
        if srow is not None and srow["status"] in TERMINAL:
            summary[f"snapshot_{srow['status']}"] += 1
            stats["snapshots_reused"] += 1
            continue
        attempts = (srow["attempts"] if srow is not None else 0) + 1
        try:
            sstatus, spayload = await fetcher.compare(pr, sha)
        except GitHubRESTError as exc:
            ckpt.put_snapshot(pr.repo, pr.base_sha, sha, "error",
                              {"slug": pr.slug, "sha": sha, "error": exc.code,
                               "detail": exc.detail}, attempts)
            summary["snapshot_error"] += 1
            stats["snapshots_error"] += 1
            continue
        ckpt.put_snapshot(pr.repo, pr.base_sha, sha, sstatus, spayload, attempts)
        summary[f"snapshot_{sstatus}"] += 1
        stats[f"snapshots_{sstatus}"] += 1
    if summary["snapshot_error"] == 0:
        summary["comments_status"] = status  # type: ignore[assignment]
        summary["n_comments"] = len(payload.get("comments") or [])
        summary["n_snapshots"] = len(shas)
        ckpt.mark_done(pr.slug, dict(summary),
                       "pr_done_commits" if commits_too else "pr_done")
        stats["pr_done"] += 1
    else:
        stats["pr_incomplete"] += 1


async def run(args: argparse.Namespace) -> int:
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / "lock.pid"
    lock = lock_path.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        LOGGER.error("another collector holds %s (pid %s)", lock_path,
                     lock.read().strip() or "?")
        return 2
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()

    handoff = json.loads(args.handoff.read_text())
    canonical = handoff["canonical_pr_episode_input"]
    ckpt = Checkpoint(out_dir / "checkpoint.sqlite3")
    campaign = ckpt.get_meta("campaign")
    priority_files = [str(p) for p in args.priority_slugs]
    if campaign is None:
        priority = load_priority(args.priority_slugs)
        LOGGER.info("scanning %s (%d priority slugs)", args.input, len(priority))
        prs, digest = scan_source(args.input, priority)
        if not args.skip_verify:
            if len(prs) != int(canonical["rows"]) or digest != canonical["sha256"]:
                LOGGER.error("source mismatch: rows %d/%s sha %s/%s", len(prs),
                             canonical["rows"], digest, canonical["sha256"])
                return 1
        campaign = {
            "schema_version": CAMPAIGN_SCHEMA_VERSION,
            "source_path": str(args.input), "source_sha256": digest,
            "source_rows": len(prs), "handoff": str(args.handoff),
            "priority_files": priority_files,
            "priority_slugs": sum(p.priority for p in prs),
            "endpoints": [COMMENTS_ENDPOINT, COMPARE_ENDPOINT],
            "per_page": PER_PAGE, "max_compare_pages": MAX_COMPARE_PAGES,
            "started_at": _utc_now(),
        }
        ckpt.bind_source(prs)
        ckpt.set_meta("campaign", campaign)
    else:
        if campaign["source_sha256"] != canonical["sha256"]:
            LOGGER.error("checkpoint bound to a different source; refusing")
            return 1
        prs = ckpt.source_prs()
        LOGGER.info("resuming: %d PRs bound, %d done", len(prs),
                    len(ckpt.done_slugs()))

    done = ckpt.done_slugs("pr_done_commits" if args.commits_too else "pr_done")
    todo = [p for p in prs if p.slug not in done]
    seen_elsewhere = ReadOnlySnapshots(args.reuse_from / "checkpoint.sqlite3") \
        if args.reuse_from else None
    if args.shuffle:
        # The pool is ordered by mining language, so a prefix of it is one
        # language. Ordering by a hash of the slug (priority first, still)
        # makes whatever has been collected at any moment a random sample of
        # the priority set.
        todo.sort(key=lambda p: (-p.priority, hashlib.sha256(
            f"{args.shuffle_seed}:{p.slug}".encode()).hexdigest()))
    if args.only_priority:
        todo = [p for p in todo if p.priority]
    if args.limit:
        todo = todo[:args.limit]
    LOGGER.info("%d PRs to collect (%d priority)", len(todo),
                sum(p.priority for p in todo))

    tokens = load_tokens(args.token_file)
    client = GitHubRESTClient(
        tokens, concurrency=args.concurrency,
        requests_per_second=args.requests_per_second)
    validation = await client.validate()
    LOGGER.info("credentials: %s", json.dumps(validation))
    fetcher = Fetcher(client, _utc_now())
    stats: Counter = Counter()
    queue: asyncio.Queue[SourcePR | None] = asyncio.Queue(maxsize=args.concurrency * 4)
    t0 = time.time()
    last_report = t0

    def write_manifest(final: bool) -> None:
        manifest = {
            "schema_version": "pr_review_context_manifest",
            "campaign": campaign, "counts": ckpt.counts(),
            "run_stats": dict(sorted(stats.items())),
            "github_stats": client.stats(), "final": final,
            "elapsed_seconds": round(time.time() - t0, 1),
            "written_at": _utc_now(),
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    async def worker() -> None:
        nonlocal last_report
        while True:
            pr = await queue.get()
            if pr is None:
                queue.task_done()
                return
            try:
                await process_pr(pr, fetcher, ckpt, stats, args.commits_too,
                                 seen_elsewhere)
            except Exception:  # noqa: BLE001
                LOGGER.exception("unexpected failure on %s", pr.slug)
                stats["pr_crashed"] += 1
            finally:
                queue.task_done()
            n = stats["pr_done"] + stats["pr_incomplete"] + stats["pr_crashed"]
            if n % 200 == 0 or time.time() - last_report > 600:
                last_report = time.time()
                rate = n / max(1.0, time.time() - t0) * 3600
                LOGGER.info("%d PRs processed, %.0f/h, stats=%s", n, rate,
                            dict(sorted(stats.items())))
                write_manifest(final=False)

    workers = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
    try:
        for pr in todo:
            await queue.put(pr)
        for _ in workers:
            await queue.put(None)
        await asyncio.gather(*workers)
    finally:
        await client.close()
        write_manifest(final=True)
        LOGGER.info("done: %s", json.dumps(ckpt.counts()))
        ckpt.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True,
                        help="UTF-8 file, one GitHub token per line; chmod 600")
    parser.add_argument("--priority-slugs", type=Path, action="append", default=[],
                        help="jsonl with instance_id; collected first (repeatable)")
    parser.add_argument("--only-priority", action="store_true")
    parser.add_argument("--commits-too", action="store_true",
                        help="also compare every final-chain commit (cumulative "
                             "diff per commit); progress kept in pr_done_commits")
    parser.add_argument("--reuse-from", type=Path,
                        help="another checkpoint dir whose terminal snapshot rows "
                             "are copied instead of refetched")
    parser.add_argument("--shuffle", action="store_true",
                        help="hash order within priority, so the collected "
                             "prefix is a random sample rather than one language")
    parser.add_argument("--shuffle-seed", default="20260915")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--requests-per-second", type=float, default=20.0)
    parser.add_argument("--skip-verify", action="store_true",
                        help="do not check the source against the handoff")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
