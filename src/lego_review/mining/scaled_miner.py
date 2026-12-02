"""Production PR mining pipeline — concurrent fetching with auto date partitioning."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime, timedelta

from lego_review.github.client import GitHubClient
from lego_review.mining.config import MiningConfig
from lego_review.models.github import PRData, ReviewState
from lego_review.utils.checkpoint import Checkpoint
from lego_review.utils.io import append_jsonl

logger = logging.getLogger(__name__)


def _month_ranges(since: str, until: str) -> list[tuple[str, str]]:
    """Generate monthly date ranges between since and until (newest first)."""
    start = datetime.strptime(since, "%Y-%m-%d")
    end = datetime.strptime(until, "%Y-%m-%d")
    ranges = []
    cursor = end.replace(day=1)
    while cursor >= start:
        month_end = (cursor + timedelta(days=32)).replace(day=1) - timedelta(days=1)
        month_end = min(month_end, end)
        month_start = max(cursor, start)
        ranges.append((
            month_start.strftime("%Y-%m-%d"),
            month_end.strftime("%Y-%m-%d"),
        ))
        cursor -= timedelta(days=1)
        cursor = cursor.replace(day=1)
    return ranges


class ScalableMiner:
    """Production mining pipeline with concurrency and auto date partitioning."""

    def __init__(self, client: GitHubClient, config: MiningConfig) -> None:
        self.client = client
        self.config = config
        self.checkpoint = Checkpoint(
            "scaled_mining",
            checkpoint_dir=config.checkpoint_dir,
            save_interval=20,
        )
        self._sem = asyncio.Semaphore(config.max_concurrent_fetches)
        self._repo_counts: dict[str, int] = {}
        self._stats = {
            "searched": 0, "fetched": 0, "accepted": 0,
            "filtered": 0, "errors": 0,
        }

    # --- Search with auto date partitioning ---

    async def _search_single(self, bot_login: str, since: str, until: str,
                             max_results: int = 200,
                             use_reviewed_by: bool = False) -> list[dict]:
        """Search a single date range.

        Args:
            use_reviewed_by: If True, use `reviewed-by:` instead of `commenter:`
                to also find PRs where the bot approved without leaving comments.
        """
        if use_reviewed_by:
            qualifier = f'reviewed-by:"{bot_login}"'
        else:
            qualifier = f'commenter:"{bot_login}"'
        query = (
            f'is:pr is:merged {qualifier} '
            f'language:{self.config.language} created:{since}..{until}'
        )
        try:
            results = await self.client.search_prs(query, max_results=max_results)
            label = "reviewed-by" if use_reviewed_by else "commenter"
            logger.info(f"  Search [{label}] {since}..{until}: {len(results)} results")
            return results
        except Exception as e:
            logger.warning(f"  Search failed for {since}..{until}: {e}")
            return []

    async def search_all_ranges(self, bot_login: str, target: int) -> list[dict]:
        """Search across monthly date ranges, stopping when we have enough candidates.

        Runs two passes:
        1. `commenter:` — PRs where the bot left comments (inline reviews)
        2. `reviewed-by:` — PRs where the bot submitted a review (includes approve-only)
        This ensures we capture both request-changes and approve-type reviews.
        """
        ranges = _month_ranges(self.config.since, self.config.until)
        all_results: list[dict] = []
        seen_urls: set[str] = set()

        # Pass 1: commenter search (standard — bot left comments)
        for since, until in ranges:
            if len(all_results) >= target * 4:
                break

            results = await self._search_single(
                bot_login, since, until,
                max_results=self.config.search_results_per_query,
            )

            for item in results:
                url = item.get("html_url", "")
                if url not in seen_urls:
                    seen_urls.add(url)
                    all_results.append(item)

        # Pass 2: reviewed-by search (catches approve-only PRs)
        if self.config.allow_approve_only:
            for since, until in ranges:
                if len(all_results) >= target * 5:
                    break

                results = await self._search_single(
                    bot_login, since, until,
                    max_results=self.config.search_results_per_query,
                    use_reviewed_by=True,
                )

                for item in results:
                    url = item.get("html_url", "")
                    if url not in seen_urls:
                        seen_urls.add(url)
                        all_results.append(item)

        self._stats["searched"] += len(all_results)
        logger.info(f"Total unique candidates for {bot_login}: {len(all_results)}")
        return all_results

    # --- Concurrent PR fetching ---

    async def _fetch_one(self, repo: str, number: int, bot_login: str) -> PRData | None:
        """Fetch and validate a single PR (with semaphore)."""
        async with self._sem:
            pr_key = f"{repo}#{number}"
            parts = repo.split("/")
            if len(parts) != 2:
                return None

            owner, repo_name = parts
            try:
                pr = await self.client.fetch_pr_lifecycle(owner, repo_name, number)
                self._stats["fetched"] += 1

                if pr is None:
                    self.checkpoint.mark_done(pr_key, result={"status": "not_found"})
                    return None

                # Validate
                reason = self._validate(pr, bot_login)
                if reason:
                    logger.debug(f"  {pr_key}: filtered ({reason})")
                    self.checkpoint.mark_done(
                        pr_key,
                        result={
                            "status": "filtered",
                            "reason": reason,
                        },
                    )
                    self._stats["filtered"] += 1
                    return None

                # Count inline bot comments
                bot_reviews = [r for r in pr.reviews if r.author_type == "Bot"]
                inline = sum(len(r.comments) for r in bot_reviews)

                logger.info(
                    f"  ✓ {pr_key}: {len(bot_reviews)} bot reviews, "
                    f"{inline} inline, {len(pr.commits)} commits, "
                    f"{len(pr.review_threads)} threads"
                )
                return pr

            except Exception as e:
                logger.warning(f"  Error {pr_key}: {e}")
                self.checkpoint.mark_done(
                    pr_key,
                    result={"status": "error", "error": str(e)},
                )
                self._stats["errors"] += 1
                return None

    def _validate(self, pr: PRData, bot_login: str) -> str | None:
        """Validate a PR meets quality criteria.

        Returns reason for rejection or None.
        """
        # Must have bot reviews
        bot_reviews = [r for r in pr.reviews if r.author_type == "Bot"]
        if not bot_reviews:
            return "no_bot_reviews"

        inline_comments = sum(len(r.comments) for r in bot_reviews)

        # Check if any bot review is an APPROVED state
        has_bot_approval = any(
            r.state == ReviewState.APPROVED for r in bot_reviews
        )

        if inline_comments < self.config.min_inline_comments:
            # Allow approve-only PRs even without inline comments
            if not (self.config.allow_approve_only and has_bot_approval):
                min_req = self.config.min_inline_comments
                return (
                    f"inline_comments={inline_comments}"
                    f"<{min_req}"
                )

        # Commit count
        if len(pr.commits) < self.config.min_commits:
            return f"commits={len(pr.commits)}<{self.config.min_commits}"

        # PR size
        total_lines = pr.additions + pr.deletions
        if total_lines < self.config.min_total_lines:
            return f"too_small={total_lines}"
        if total_lines > self.config.max_total_lines:
            return f"too_large={total_lines}"

        return None

    async def mine_bot(self, bot_login: str, target: int) -> list[PRData]:
        """Mine PRs for a single bot with concurrent fetching."""
        if target < 1:
            raise ValueError("Mining target must be positive")
        logger.info(f"\n{'='*60}")
        logger.info(f"Mining {target} PRs from {bot_login}")
        logger.info(f"{'='*60}")

        processed = self.checkpoint.load()
        search_results = await self.search_all_ranges(bot_login, target)

        prs: list[PRData] = []
        batch: list[asyncio.Task] = []
        batch_keys: list[str] = []

        for item in search_results:
            if len(prs) >= target:
                break

            repo_url = item.get("repository_url", "")
            match = re.search(r"/repos/(.+/.+)$", repo_url)
            if not match:
                continue

            repo = match.group(1)
            number = item.get("number", 0)
            pr_key = f"{repo}#{number}"

            if pr_key in processed:
                continue

            # Diversity: max N PRs per repo
            if self._repo_counts.get(repo, 0) >= self.config.max_prs_per_repo:
                continue

            task = asyncio.create_task(self._fetch_one(repo, number, bot_login))
            batch.append(task)
            batch_keys.append(pr_key)

            # Process in batches
            # Never schedule more candidates than the remaining output budget.
            # _process_batch persists accepted PRs immediately, so slicing the
            # returned list later cannot enforce the physical JSONL limit.
            batch_size = min(self.config.max_concurrent_fetches * 2, target - len(prs))
            if len(batch) >= batch_size:
                new_prs = await self._process_batch(batch, batch_keys, bot_login)
                prs.extend(new_prs)
                batch = []
                batch_keys = []

                if len(prs) >= target:
                    break

                # Progress
                logger.info(
                    f"  Progress: {len(prs)}/{target} | "
                    f"searched={self._stats['searched']} "
                    f"fetched={self._stats['fetched']} "
                    f"accepted={self._stats['accepted']} "
                    f"filtered={self._stats['filtered']}"
                )

        # Process remaining batch
        if batch and len(prs) < target:
            new_prs = await self._process_batch(batch, batch_keys, bot_login)
            prs.extend(new_prs)

        self.checkpoint.save()
        logger.info(f"Mined {len(prs)}/{target} PRs from {bot_login}")
        return prs

    async def _process_batch(self, tasks: list[asyncio.Task], keys: list[str],
                             bot_login: str) -> list[PRData]:
        """Process a batch of concurrent PR fetch tasks."""
        results = await asyncio.gather(*tasks, return_exceptions=True)
        prs = []
        for pr_key, result in zip(keys, results):
            if isinstance(result, Exception):
                logger.warning(
                    f"  Batch error for {pr_key}: {result}"
                )
                self.checkpoint.mark_done(
                    pr_key,
                    result={
                        "status": "error",
                        "error": str(result),
                    },
                )
                continue
            if result is not None:
                repo = pr_key.rsplit("#", 1)[0]
                # Multiple candidates from one repository can share a batch.
                # Recheck at persistence time, after previous results count.
                if self._repo_counts.get(repo, 0) >= self.config.max_prs_per_repo:
                    continue
                self._repo_counts[repo] = self._repo_counts.get(repo, 0) + 1
                append_jsonl(result, self.config.output_path)
                self.checkpoint.mark_done(
                    pr_key,
                    result={"status": "ok", "bot": bot_login},
                )
                self._stats["accepted"] += 1
                prs.append(result)
        return prs

    async def mine_all(self) -> dict[str, list[PRData]]:
        """Mine PRs from all configured bots."""
        all_prs: dict[str, list[PRData]] = {}
        start = time.time()

        for bot_login, target in self.config.bot_targets:
            prs = await self.mine_bot(bot_login, target)
            all_prs[bot_login] = prs

        elapsed = time.time() - start
        total = sum(len(v) for v in all_prs.values())

        logger.info(f"\n{'='*60}")
        logger.info(f"MINING COMPLETE in {elapsed:.0f}s")
        logger.info(f"{'='*60}")
        for bot, prs in all_prs.items():
            logger.info(f"  {bot}: {len(prs)} PRs")
        logger.info(f"  TOTAL: {total}")
        logger.info(f"  Stats: {self._stats}")

        return all_prs
