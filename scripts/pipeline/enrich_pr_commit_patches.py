#!/usr/bin/env python3
"""Collect commit details and patches for the selected PR histories."""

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

from lego_review.pr_episode.commit_patch_enrich import (
    CAMPAIGN_SCHEMA_VERSION,
    DEFAULT_API_BASE,
    GITHUB_FILE_API_LIMIT,
    CommitPatchCheckpoint,
    CommitPatchFetcher,
    CommitTarget,
    GitHubRESTClient,
    SourceInventoryError,
    canonical_sha256,
    load_tokens,
    scan_commit_source,
    verify_handoff,
)

LOGGER = logging.getLogger("lego_review.commit_patches")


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
    def __init__(
        self,
        checkpoint: CommitPatchCheckpoint,
        *,
        queue_size: int,
        commit_batch_size: int = 50,
    ) -> None:
        self.checkpoint = checkpoint
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(
            maxsize=queue_size
        )
        self.commit_batch_size = commit_batch_size
        self.persisted = 0
        self.status_counts: dict[str, int] = {}
        self._task = asyncio.create_task(self._run())

    async def submit(self, row: dict[str, Any]) -> None:
        await self.queue.put(row)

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
            pending.append(item)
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
    tasks: Sequence[CommitTarget],
    fetcher: CommitPatchFetcher,
    checkpoint: CommitPatchCheckpoint,
    concurrency: int,
    progress_every: int,
) -> dict[str, Any]:
    if not tasks:
        return {"scheduled_commits": 0, "persisted": 0, "elapsed_seconds": 0.0}
    work: asyncio.Queue[CommitTarget | None] = asyncio.Queue(
        maxsize=max(2, concurrency * 4)
    )
    writer = _DurableWriter(checkpoint, queue_size=max(2, concurrency * 4))
    started = time.monotonic()
    last_report = 0
    report_lock = asyncio.Lock()

    async def producer() -> None:
        for task in tasks:
            await work.put(task)
        for _ in range(concurrency):
            await work.put(None)

    async def worker() -> None:
        nonlocal last_report
        while True:
            task = await work.get()
            if task is None:
                return
            try:
                row = await fetcher.fetch(task)
            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                row = fetcher.incomplete_from_error(task, exc)
            await writer.submit(row)
            async with report_lock:
                if writer.persisted - last_report >= progress_every:
                    elapsed = max(0.001, time.monotonic() - started)
                    LOGGER.info(
                        "progress persisted=%s/%s queued=%s rate=%.2f commits/s",
                        writer.persisted,
                        len(tasks),
                        writer.queue.qsize(),
                        writer.persisted / elapsed,
                    )
                    last_report = writer.persisted

    producer_task = asyncio.create_task(producer())
    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    try:
        await producer_task
        await asyncio.gather(*workers)
    except BaseException:
        producer_task.cancel()
        for task in workers:
            task.cancel()
        await asyncio.gather(producer_task, *workers, return_exceptions=True)
        raise
    finally:
        await writer.close()
    return {
        "scheduled_commits": len(tasks),
        "persisted": writer.persisted,
        "run_status_counts": dict(sorted(writer.status_counts.items())),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-file", type=Path,
                        help="UTF-8 file, one GitHub token per line; chmod 600. "
                             "Omit to use GITHUB_TOKEN/GH_TOKEN")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--concurrency", type=int, default=15)
    parser.add_argument("--requests-per-second", type=float, default=15.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--per-page", type=int, default=100)
    parser.add_argument("--max-pages", type=int, default=30)
    parser.add_argument("--as-of", help="fixed timestamp for a new campaign")
    parser.add_argument(
        "--max-prs", type=int, help="prefix canary size; use a separate output dir"
    )
    parser.add_argument("--skip-handoff-check", action="store_true")
    parser.add_argument("--skip-token-validation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--export-jsonl",
        action="store_true",
        help="atomically export all checkpoint rows; intentionally off by default",
    )
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--progress-every", type=int, default=1_000)
    parser.add_argument("--log-level", default="INFO")
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be positive")
    if args.requests_per_second <= 0:
        raise ValueError("--requests-per-second must be positive")
    if args.progress_every < 1:
        raise ValueError("--progress-every must be positive")
    output_dir: Path = args.output_dir
    checkpoint_path = output_dir / "checkpoint.sqlite3"
    manifest_path = output_dir / "manifest.json"
    export_path = output_dir / "commit_patches.jsonl"

    if args.export_only:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        with CommitPatchCheckpoint(checkpoint_path) as checkpoint:
            export = checkpoint.export_jsonl(export_path)
            manifest = {
                "schema_version": "pr_commit_patch_manifest",
                "campaign": checkpoint.campaign(),
                "counts": checkpoint.counts(),
                "export": export,
                "sealed": False,
            }
            _write_json_atomic(manifest_path, manifest)
        print(json.dumps(export, sort_keys=True))
        return 0

    LOGGER.info("scanning and hashing source: %s", args.input)
    inventory = await asyncio.to_thread(
        scan_commit_source, args.input, max_prs=args.max_prs
    )
    if not args.skip_handoff_check:
        verify_handoff(inventory, args.handoff)
    elif args.max_prs is None:
        LOGGER.warning("production input is running without handoff verification")
    LOGGER.info(
        "source rows=%s commit_refs=%s unique_commits=%s sha256=%s full_scan=%s",
        inventory.selected_rows,
        inventory.commit_references,
        len(inventory.tasks),
        inventory.source_sha256,
        inventory.full_file_scanned,
    )
    if args.dry_run:
        print(json.dumps({"source": inventory.binding()}, sort_keys=True))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    requested_as_of = _parse_time(args.as_of)
    tokens = load_tokens(args.token_file)
    with CommitPatchCheckpoint(checkpoint_path) as checkpoint:
        prior_campaign = checkpoint.campaign()
        captured_at = (
            _parse_time(str(prior_campaign["captured_at"]))
            if prior_campaign is not None
            else requested_as_of
        )
        query_contract = {
            "schema_version": "github_commit_detail_query",
            "endpoint": "GET /repos/{owner}/{repo}/commits/{sha}",
            "per_page": args.per_page,
            "max_pages": args.max_pages,
            "github_documented_file_limit": GITHUB_FILE_API_LIMIT,
            "includes_check_runs": False,
        }
        campaign = {
            "schema_version": CAMPAIGN_SCHEMA_VERSION,
            "captured_at": _iso_z(captured_at),
            "source": inventory.binding(),
            "query_contract": query_contract,
            "api_origin": args.api_base.rstrip("/"),
        }
        campaign["sha256"] = canonical_sha256(campaign)
        checkpoint.bind_campaign(campaign)
        LOGGER.info("binding exact PR source index")
        checkpoint.bind_source_index(inventory.prs)

        terminal = checkpoint.terminal_target_ids()
        pending = [task for task in inventory.tasks if task.target_id not in terminal]
        LOGGER.info("checkpoint terminal=%s pending=%s", len(terminal), len(pending))
        initial_manifest = {
            "schema_version": "pr_commit_patch_manifest",
            "campaign": campaign,
            "counts": checkpoint.counts(),
            "sealed": False,
            "remaining_nonterminal": len(pending),
            "run_state": "collecting",
        }
        _write_json_atomic(manifest_path, initial_manifest)

        async with GitHubRESTClient(
            tokens,
            api_base=args.api_base,
            concurrency=args.concurrency,
            requests_per_second=args.requests_per_second,
            max_retries=args.max_retries,
        ) as github:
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
            fetcher = CommitPatchFetcher(
                github,
                captured_at=captured_at,
                per_page=args.per_page,
                max_pages=args.max_pages,
            )
            if fetcher.contract != query_contract:
                raise SourceInventoryError("fetcher/query campaign contract mismatch")
            LOGGER.info(
                "tokens=%s valid_principals=%s concurrency=%s rps=%.2f",
                len(tokens),
                token_validation.get("valid_principals"),
                effective_concurrency,
                args.requests_per_second,
            )
            run = await _collect(
                tasks=pending,
                fetcher=fetcher,
                checkpoint=checkpoint,
                concurrency=effective_concurrency,
                progress_every=args.progress_every,
            )
            github_stats = github.stats()

        counts = checkpoint.counts()
        terminal_count = sum(
            counts.get(name, 0) for name in ("complete", "partial", "unavailable")
        )
        sealed = terminal_count == len(inventory.tasks)
        manifest: dict[str, Any] = {
            "schema_version": "pr_commit_patch_manifest",
            "campaign": campaign,
            "token_validation": token_validation,
            "github_stats": github_stats,
            "run": run,
            "counts": counts,
            "sealed": sealed,
            "remaining_nonterminal": len(inventory.tasks) - terminal_count,
            "run_state": "finished",
        }
        if args.export_jsonl:
            manifest["export"] = checkpoint.export_jsonl(export_path)
        _write_json_atomic(manifest_path, manifest)

    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0 if manifest["sealed"] else 2


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
