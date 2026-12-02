#!/usr/bin/env python3
"""Collect commit-comment threads for the selected PR histories."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lego_review.pr_episode.commit_comment_enrich import (
    DEFAULT_API_BASE,
    CommitCommentCheckpoint,
    CommitCommentFetcher,
    GitHubGraphQLClient,
    GraphQLContractError,
    SourcePR,
    canonical_sha256,
    group_repo_batches,
    load_tokens,
    scan_pr_source,
    verify_handoff,
)

LOGGER = logging.getLogger("lego_review.commit_comments")


def _parse_time(value: str | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("--as-of must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError("--as-of must include a timezone")
    return parsed.astimezone(timezone.utc)


def _iso_z(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        handle.close()
        temporary.unlink(missing_ok=True)
        raise


class _DurableWriter:
    """Single SQLite writer; API workers never touch the database."""

    def __init__(
        self,
        checkpoint: CommitCommentCheckpoint,
        *,
        queue_size: int,
        commit_batch_size: int = 100,
    ) -> None:
        self.checkpoint = checkpoint
        self.queue: asyncio.Queue[list[dict[str, Any]] | None] = asyncio.Queue(
            maxsize=queue_size
        )
        self.commit_batch_size = commit_batch_size
        self.persisted = 0
        self.status_counts: dict[str, int] = {}
        self._task = asyncio.create_task(self._run())

    async def submit(self, rows: list[dict[str, Any]]) -> None:
        await self.queue.put(rows)

    async def close(self) -> None:
        await self.queue.put(None)
        await self._task

    async def _run(self) -> None:
        pending: list[dict[str, Any]] = []
        while True:
            item = await self.queue.get()
            if item is None:
                if pending:
                    self._flush(pending)
                return
            pending.extend(item)
            if len(pending) >= self.commit_batch_size:
                self._flush(pending)
                pending = []

    def _flush(self, rows: list[dict[str, Any]]) -> None:
        self.checkpoint.put_many(rows)
        self.persisted += len(rows)
        for row in rows:
            status = str(row["status"])
            self.status_counts[status] = self.status_counts.get(status, 0) + 1


async def _collect(
    *,
    batches: Sequence[tuple[SourcePR, ...]],
    fetcher: CommitCommentFetcher,
    checkpoint: CommitCommentCheckpoint,
    concurrency: int,
    progress_every: int,
) -> dict[str, Any]:
    """Run bounded batch workers and persist every outcome before completion."""

    if not batches:
        return {"scheduled_prs": 0, "scheduled_batches": 0, "persisted": 0}
    work: asyncio.Queue[tuple[SourcePR, ...] | None] = asyncio.Queue(
        maxsize=max(2, concurrency * 2)
    )
    writer = _DurableWriter(checkpoint, queue_size=max(2, concurrency * 2))
    started = time.monotonic()
    scheduled_prs = sum(len(batch) for batch in batches)
    last_report = 0
    report_lock = asyncio.Lock()

    async def producer() -> None:
        for batch in batches:
            await work.put(batch)
        for _ in range(concurrency):
            await work.put(None)

    async def worker() -> None:
        nonlocal last_report
        while True:
            batch = await work.get()
            if batch is None:
                return
            try:
                rows = await fetcher.fetch_batch(batch)
            except GraphQLContractError:
                # A schema mismatch is global.  Do not turn thousands of PRs
                # into indistinguishable incomplete rows.
                raise
            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                rows = [fetcher.incomplete_from_error(task, exc) for task in batch]
            await writer.submit(rows)
            async with report_lock:
                durable_or_queued = writer.persisted + writer.queue.qsize()
                if writer.persisted - last_report >= progress_every:
                    elapsed = max(0.001, time.monotonic() - started)
                    rate = writer.persisted / elapsed
                    LOGGER.info(
                        "progress persisted=%s/%s queued_batches=%s rate=%.1f PR/s",
                        writer.persisted,
                        scheduled_prs,
                        durable_or_queued,
                        rate,
                    )
                    last_report = writer.persisted

    producer_task = asyncio.create_task(producer())
    worker_tasks = [asyncio.create_task(worker()) for _ in range(concurrency)]
    try:
        await producer_task
        await asyncio.gather(*worker_tasks)
    except BaseException:
        producer_task.cancel()
        for task in worker_tasks:
            task.cancel()
        await asyncio.gather(producer_task, *worker_tasks, return_exceptions=True)
        raise
    finally:
        await writer.close()
    return {
        "scheduled_prs": scheduled_prs,
        "scheduled_batches": len(batches),
        "persisted": writer.persisted,
        "run_status_counts": dict(sorted(writer.status_counts.items())),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--requests-per-second", type=float, default=10.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeline-page-size", type=int, default=10)
    parser.add_argument("--comment-page-size", type=int, default=100)
    parser.add_argument("--max-timeline-pages", type=int, default=100)
    parser.add_argument("--max-comment-pages", type=int, default=100)
    parser.add_argument("--as-of", help="fixed collection timestamp for this campaign")
    parser.add_argument(
        "--max-prs",
        type=int,
        help="prefix canary size; use a separate output directory",
    )
    parser.add_argument(
        "--skip-handoff-check",
        action="store_true",
        help="required for a prefix canary or a non-production input",
    )
    parser.add_argument("--skip-token-validation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--progress-every", type=int, default=1_000)
    parser.add_argument("--log-level", default="INFO")
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be positive")
    if args.batch_size < 1 or args.batch_size > 50:
        raise ValueError("--batch-size must be in [1, 50]")
    if args.progress_every < 1:
        raise ValueError("--progress-every must be positive")
    output_dir: Path = args.output_dir
    checkpoint_path = output_dir / "checkpoint.sqlite3"
    export_path = output_dir / "commit_comments.jsonl"
    manifest_path = output_dir / "manifest.json"

    if args.export_only:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        with CommitCommentCheckpoint(checkpoint_path) as checkpoint:
            export = checkpoint.export_jsonl(export_path)
            campaign = checkpoint.campaign()
            _write_json_atomic(
                manifest_path,
                {"campaign": campaign, "export": export, "sealed": False},
            )
        print(json.dumps(export, sort_keys=True))
        return 0

    LOGGER.info("scanning and hashing source: %s", args.input)
    inventory = await asyncio.to_thread(
        scan_pr_source, args.input, max_prs=args.max_prs
    )
    if not args.skip_handoff_check:
        verify_handoff(inventory, args.handoff)
    elif args.max_prs is None:
        LOGGER.warning("production-sized input is running without handoff verification")
    LOGGER.info(
        "source bound rows=%s sha256=%s full_scan=%s",
        inventory.selected_rows,
        inventory.source_sha256,
        inventory.full_file_scanned,
    )

    if args.dry_run:
        batch_count = len(
            group_repo_batches(inventory.tasks, batch_size=args.batch_size)
        )
        print(
            json.dumps(
                {
                    "source": inventory.binding(),
                    "alias_batches": batch_count,
                    "batch_size": args.batch_size,
                },
                sort_keys=True,
            )
        )
        return 0

    tokens = load_tokens(args.token_file)
    requested_as_of = _parse_time(args.as_of)
    output_dir.mkdir(parents=True, exist_ok=True)

    # A resumed campaign keeps its original as-of time so identical GitHub
    # observations remain directly comparable and record IDs do not drift.
    with CommitCommentCheckpoint(checkpoint_path) as checkpoint:
        prior_campaign = checkpoint.campaign()
        if prior_campaign is not None:
            captured_at = _parse_time(str(prior_campaign["captured_at"]))
        else:
            captured_at = requested_as_of

        async with GitHubGraphQLClient(
            tokens,
            api_base=args.api_base,
            concurrency=args.concurrency,
            requests_per_second=args.requests_per_second,
            max_retries=args.max_retries,
        ) as github:
            token_validation: dict[str, Any]
            if args.skip_token_validation:
                token_validation = {
                    "tokens_supplied": len(tokens),
                    "valid_principals": len(tokens),
                    "validation_skipped": True,
                }
            else:
                token_validation = await github.validate()
            effective_concurrency = min(args.concurrency, github.principal_count)
            if effective_concurrency < 1:
                raise RuntimeError("no usable GitHub token principal")
            fetcher = CommitCommentFetcher(
                github,
                captured_at=captured_at,
                timeline_page_size=args.timeline_page_size,
                comment_page_size=args.comment_page_size,
                max_timeline_pages=args.max_timeline_pages,
                max_comment_pages=args.max_comment_pages,
            )
            campaign = {
                "schema_version": "pr_commit_comment_campaign",
                "captured_at": _iso_z(captured_at),
                "source": inventory.binding(),
                "query_contract": fetcher.contract,
                "api_origin": args.api_base.rstrip("/"),
                "batch_size": args.batch_size,
            }
            campaign["sha256"] = canonical_sha256(campaign)
            checkpoint.bind_campaign(campaign)

            terminal = checkpoint.terminal_bindings()
            pending: list[SourcePR] = []
            for task in inventory.tasks:
                prior_hash = terminal.get(task.episode_id)
                if prior_hash is None:
                    pending.append(task)
                elif prior_hash != task.source_row_sha256:
                    raise RuntimeError(
                        f"source hash changed for completed {task.episode_id}"
                    )
            batches = group_repo_batches(pending, batch_size=args.batch_size)
            LOGGER.info(
                "tokens=%s principals=%s effective_concurrency=%s "
                "pending_prs=%s alias_batches=%s",
                len(tokens),
                token_validation.get("valid_principals"),
                effective_concurrency,
                len(pending),
                len(batches),
            )
            run = await _collect(
                batches=batches,
                fetcher=fetcher,
                checkpoint=checkpoint,
                concurrency=effective_concurrency,
                progress_every=args.progress_every,
            )
            github_stats = github.stats()

        export = checkpoint.export_jsonl(export_path)
        counts = checkpoint.counts()
        terminal_count = counts.get("complete", 0) + counts.get("unavailable", 0)
        sealed = terminal_count == inventory.selected_rows
        manifest = {
            "schema_version": "pr_commit_comment_manifest",
            "campaign": campaign,
            "token_validation": token_validation,
            "github_stats": github_stats,
            "run": run,
            "export": export,
            "sealed": sealed,
            "remaining_nonterminal": inventory.selected_rows - terminal_count,
        }
        _write_json_atomic(manifest_path, manifest)

    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0 if manifest["sealed"] else 2


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
