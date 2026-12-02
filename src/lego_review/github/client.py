"""Async GitHub API client for mining PR lifecycle data.

Supports both GraphQL (v4) and REST (v3) APIs with:
- Token-bucket rate limiting
- Automatic retry with exponential backoff
- Cursor-based pagination
- Checkpoint/resume
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from lego_review.github.token_pool import TokenPool
from lego_review.models.github import (
    Commit,
    IssueComment,
    PRData,
    Review,
    ReviewComment,
    ReviewState,
    ReviewThread,
    TimelineEvent,
)

logger = logging.getLogger(__name__)

GITHUB_COLLECTION_RECEIPT_FIELD = "_crv2_github_collection_receipt"
GITHUB_COLLECTION_RECEIPT_SCHEMA_VERSION = "github_collection_receipt"


def github_collection_receipt(page_info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return the per-PR pagination proof persisted beside mined collections."""

    return {
        "schema_version": GITHUB_COLLECTION_RECEIPT_SCHEMA_VERSION,
        "collections": {name: dict(value) for name, value in page_info.items()},
    }


def _connection_page_info(section: Any) -> dict[str, Any]:
    """Describe one connection without defaulting missing proof to complete."""

    if not isinstance(section, dict):
        return {"hasNextPage": None, "fetched": None, "total": None}
    nodes = section.get("nodes")
    page_info = section.get("pageInfo")
    total = section.get("totalCount")
    has_next_page = (
        page_info.get("hasNextPage") if isinstance(page_info, dict) else None
    )
    return {
        "hasNextPage": has_next_page if type(has_next_page) is bool else None,
        "fetched": len(nodes) if isinstance(nodes, list) else None,
        "total": total if type(total) is int and total >= 0 else None,
    }


def _nested_connection_page_info(nodes: Any, field: str) -> dict[str, Any]:
    """Aggregate nested connection proof, failing closed on any missing child."""

    if not isinstance(nodes, list):
        return {"hasNextPage": None, "fetched": None, "total": None}
    fetched = 0
    total = 0
    has_next_page = False
    for node in nodes:
        if not isinstance(node, dict):
            return {"hasNextPage": None, "fetched": None, "total": None}
        child = _connection_page_info(node.get(field))
        child_has_next = child["hasNextPage"]
        child_fetched = child["fetched"]
        child_total = child["total"]
        if (
            type(child_has_next) is not bool
            or type(child_fetched) is not int
            or type(child_total) is not int
        ):
            return {"hasNextPage": None, "fetched": None, "total": None}
        has_next_page = has_next_page or child_has_next
        fetched += child_fetched
        total += child_total
    return {
        "hasNextPage": has_next_page,
        "fetched": fetched,
        "total": total,
    }


class _PaginationProofError(ValueError):
    """A GraphQL connection cannot prove a safe next page or completion."""


def _invalidate_connection(section: Any) -> None:
    """Retain fetched nodes while making the pagination receipt fail closed."""

    if isinstance(section, dict):
        section["pageInfo"] = {"hasNextPage": None, "endCursor": None}


def _next_connection_cursor(section: Any) -> str | None:
    """Return the next cursor, rejecting malformed or cursorless open pages."""

    if not isinstance(section, dict) or not isinstance(section.get("nodes"), list):
        raise _PaginationProofError("connection nodes are missing")
    page_info = section.get("pageInfo")
    if not isinstance(page_info, dict):
        raise _PaginationProofError("connection pageInfo is missing")
    has_next = page_info.get("hasNextPage")
    if type(has_next) is not bool:
        raise _PaginationProofError("connection hasNextPage is not boolean")
    if not has_next:
        return None
    cursor = page_info.get("endCursor")
    if not isinstance(cursor, str) or not cursor:
        raise _PaginationProofError("open connection has no endCursor")
    return cursor


def _append_connection_page(
    target: dict[str, Any], page: Any, *, previous_cursor: str
) -> str | None:
    """Append one validated page and return its next cursor."""

    if not isinstance(page, dict) or not isinstance(page.get("nodes"), list):
        raise _PaginationProofError("pagination response has no connection nodes")
    target_nodes = target.get("nodes")
    if not isinstance(target_nodes, list):
        raise _PaginationProofError("initial connection nodes are missing")
    target_total = target.get("totalCount")
    page_total = page.get("totalCount")
    if type(target_total) is int and page_total != target_total:
        raise _PaginationProofError("connection totalCount changed across pages")
    if target_total is not None and type(target_total) is not int:
        raise _PaginationProofError("initial connection totalCount is invalid")
    if page_total is not None and type(page_total) is not int:
        raise _PaginationProofError("pagination totalCount is invalid")

    next_cursor = _next_connection_cursor(page)
    if next_cursor == previous_cursor:
        raise _PaginationProofError("connection cursor did not advance")
    target_nodes.extend(page["nodes"])
    target["pageInfo"] = dict(page["pageInfo"])
    return next_cursor


def _force_push_ref_details(value: Any) -> dict[str, str] | None:
    """Return the available identity of a force-pushed Git ref."""

    if not isinstance(value, dict):
        return None
    details = {
        key: item
        for key, item in (
            ("id", value.get("id")),
            ("name", value.get("name")),
            ("prefix", value.get("prefix")),
        )
        if isinstance(item, str)
    }
    name = details.get("name")
    prefix = details.get("prefix")
    if name is not None and prefix is not None:
        details["qualified_name"] = f"{prefix}{name}"
    return details or None


def _force_push_commit_details(value: Any) -> dict[str, Any] | None:
    """Return available force-push boundary commit metadata without truncation."""

    if not isinstance(value, dict):
        return None
    details: dict[str, Any] = {}
    for source_key, output_key in (
        ("oid", "oid"),
        ("message", "message"),
        ("messageHeadline", "subject"),
        ("committedDate", "committed_date"),
    ):
        item = value.get(source_key)
        if isinstance(item, str):
            details[output_key] = item

    message = details.get("message")
    if "subject" not in details and isinstance(message, str):
        details["subject"] = message.splitlines()[0] if message else ""

    raw_author = value.get("author")
    if isinstance(raw_author, dict):
        raw_user = raw_author.get("user")
        login = raw_user.get("login") if isinstance(raw_user, dict) else None
        author = {
            key: item
            for key, item in (("login", login), ("name", raw_author.get("name")))
            if isinstance(item, str)
        }
        if author:
            details["author"] = author
    return details or None


class RateLimiter:
    """Token-bucket rate limiter for GitHub API."""

    def __init__(self, requests_per_hour: int = 5000, buffer: int = 100) -> None:
        self.limit = requests_per_hour - buffer
        self.remaining = self.limit
        self.reset_at = time.time() + 3600
        self._lock = asyncio.Lock()
        self._min_delay = 0.1  # 100ms minimum between requests

    async def acquire(self, cost: int = 1) -> None:
        async with self._lock:
            now = time.time()
            if now >= self.reset_at:
                self.remaining = self.limit
                self.reset_at = now + 3600

            if self.remaining <= 0:
                wait = self.reset_at - now
                logger.warning(f"Rate limit exhausted, waiting {wait:.0f}s")
                await asyncio.sleep(wait)
                self.remaining = self.limit
                self.reset_at = time.time() + 3600

            self.remaining -= cost
            await asyncio.sleep(self._min_delay)

    def update_from_headers(self, headers: httpx.Headers) -> None:
        """Update rate limit state from GitHub response headers."""
        if "x-ratelimit-remaining" in headers:
            self.remaining = int(headers["x-ratelimit-remaining"])
        if "x-ratelimit-reset" in headers:
            self.reset_at = int(headers["x-ratelimit-reset"])


class GitHubClient:
    """Async GitHub API client."""

    GRAPHQL_URL = "https://api.github.com/graphql"
    REST_URL = "https://api.github.com"

    def __init__(
        self,
        token: str | None = None,
        token_pool: TokenPool | None = None,
    ) -> None:
        self._token_pool = token_pool
        self.token = token or os.environ.get("GITHUB_TOKEN", "")
        headers = {"Accept": "application/vnd.github+json"}
        if not token_pool and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self._client = httpx.AsyncClient(
            headers=headers, timeout=30.0, follow_redirects=True
        )
        self._rate_limiter = RateLimiter(
            requests_per_hour=5000 if (self.token or token_pool) else 60
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> GitHubClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    # --- GraphQL ---

    async def graphql(
        self, query: str, variables: dict | None = None, max_retries: int = 3
    ) -> dict:
        """Execute a GraphQL query with retry."""
        if self._token_pool:
            return await self._graphql_pooled(query, variables, max_retries)

        await self._rate_limiter.acquire()

        for attempt in range(max_retries):
            try:
                resp = await self._client.post(
                    self.GRAPHQL_URL,
                    json={"query": query, "variables": variables or {}},
                )
                self._rate_limiter.update_from_headers(resp.headers)

                if resp.status_code in (403, 429):
                    retry_after = resp.headers.get("Retry-After")
                    wait: float
                    if retry_after:
                        wait = int(retry_after)
                    else:
                        wait = max(self._rate_limiter.reset_at - time.time(), 60)
                    logger.warning(
                        f"{resp.status_code} rate limit, "
                        f"waiting {wait:.0f}s (attempt {attempt + 1})"
                    )
                    await asyncio.sleep(wait)
                    continue

                resp.raise_for_status()
                data = resp.json()

                if "errors" in data:
                    errors = data["errors"]
                    logger.warning(f"GraphQL errors: {errors}")
                    if any("rate limit" in str(e).lower() for e in errors):
                        wait = self._rate_limiter.reset_at - time.time()
                        logger.warning(f"Rate limit exhausted, waiting {wait:.0f}s")
                        await asyncio.sleep(max(wait, 60))
                        continue
                    if "data" not in data:
                        raise RuntimeError(f"GraphQL error: {errors}")

                result = data.get("data", {})
                return result if isinstance(result, dict) else {}

            except httpx.TimeoutException:
                logger.warning(f"Timeout on attempt {attempt + 1}/{max_retries}")
                await asyncio.sleep(2**attempt)
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (502, 503):
                    await asyncio.sleep(2**attempt)
                    continue
                raise

        raise RuntimeError(f"Failed after {max_retries} retries")

    async def _graphql_pooled(
        self, query: str, variables: dict | None = None, max_retries: int = 3
    ) -> dict:
        """Execute GraphQL query using token pool (per-request token selection)."""
        pool = self._token_pool
        assert pool is not None

        for attempt in range(max_retries + pool.active_count):
            token = await pool.acquire()
            headers = {"Authorization": f"Bearer {token}"}

            try:
                resp = await self._client.post(
                    self.GRAPHQL_URL,
                    json={"query": query, "variables": variables or {}},
                    headers=headers,
                )

                # Update pool from headers
                remaining = int(resp.headers.get("x-ratelimit-remaining", -1))
                reset_at = int(resp.headers.get("x-ratelimit-reset", 0))
                if remaining >= 0:
                    pool.update_remaining(token, remaining, reset_at)

                if resp.status_code == 401:
                    # GitHub sometimes returns 401 during abuse detection.
                    # Treat same as 403 — temporary cooldown, not permanent.
                    reset = int(resp.headers.get("x-ratelimit-reset", 0))
                    if not reset:
                        reset = int(time.time()) + 300  # 5min cooldown
                    pool.mark_exhausted(token, reset)
                    continue

                if resp.status_code in (403, 429):
                    # Treat ALL 403/429 as temporary rate limit / abuse detection.
                    # GitHub's secondary rate limit and abuse detection both
                    # return 403 without "rate limit" in body. Only 401 means
                    # the token is truly dead.
                    reset = int(resp.headers.get("x-ratelimit-reset", 0))
                    if not reset:
                        reset = int(time.time()) + 300  # 5min cooldown
                    pool.mark_exhausted(token, reset)
                    continue  # Try next token

                resp.raise_for_status()
                data = resp.json()

                if "errors" in data:
                    errors = data["errors"]
                    if any("rate limit" in str(e).lower() for e in errors):
                        reset = int(resp.headers.get("x-ratelimit-reset", 0))
                        if not reset:
                            reset = int(time.time()) + 3600
                        pool.mark_exhausted(token, reset)
                        continue
                    logger.warning(f"GraphQL errors: {errors}")
                    if "data" not in data:
                        raise RuntimeError(f"GraphQL error: {errors}")

                result = data.get("data", {})
                return result if isinstance(result, dict) else {}

            except httpx.TimeoutException:
                logger.warning(f"Timeout on attempt {attempt + 1}")
                await asyncio.sleep(2 ** min(attempt, 3))
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (502, 503):
                    await asyncio.sleep(2 ** min(attempt, 3))
                    continue
                raise

        raise RuntimeError(
            f"Failed after {max_retries} retries "
            f"(pool has {pool.active_count} active tokens)"
        )

    # --- REST ---

    async def rest_get(
        self, path: str, params: dict | None = None, max_retries: int = 3
    ) -> Any:
        """Make a REST API GET request."""
        await self._rate_limiter.acquire()
        url = f"{self.REST_URL}{path}" if path.startswith("/") else path

        for attempt in range(max_retries):
            try:
                resp = await self._client.get(url, params=params)
                self._rate_limiter.update_from_headers(resp.headers)

                if resp.status_code in (403, 429):
                    retry_after = resp.headers.get("Retry-After")
                    wait: float
                    if retry_after:
                        wait = int(retry_after)
                    else:
                        wait = max(self._rate_limiter.reset_at - time.time(), 60)
                    logger.warning(
                        f"{resp.status_code} rate limit (REST), "
                        f"waiting {wait:.0f}s (attempt {attempt + 1})"
                    )
                    await asyncio.sleep(wait)
                    continue

                resp.raise_for_status()
                return resp.json()

            except httpx.TimeoutException:
                logger.warning(f"Timeout on attempt {attempt + 1}/{max_retries}")
                await asyncio.sleep(2**attempt)
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (502, 503):
                    await asyncio.sleep(2**attempt)
                    continue
                raise

        raise RuntimeError(f"Failed after {max_retries} retries")

    async def rest_get_pooled(
        self, path: str, params: dict | None = None, max_retries: int = 3
    ) -> Any:
        """REST GET using token pool (per-request token selection)."""
        if not self._token_pool:
            return await self.rest_get(path, params, max_retries)

        pool = self._token_pool
        url = f"{self.REST_URL}{path}" if path.startswith("/") else path

        for attempt in range(max_retries + pool.active_count):
            token = await pool.acquire()
            headers = {"Authorization": f"Bearer {token}"}

            try:
                resp = await self._client.get(url, params=params, headers=headers)

                remaining = int(resp.headers.get("x-ratelimit-remaining", -1))
                reset_at = int(resp.headers.get("x-ratelimit-reset", 0))
                if remaining >= 0:
                    pool.update_remaining(token, remaining, reset_at)

                if resp.status_code in (401, 403, 429):
                    reset = int(resp.headers.get("x-ratelimit-reset", 0))
                    if not reset:
                        reset = int(time.time()) + 300
                    pool.mark_exhausted(token, reset)
                    continue

                if resp.status_code == 404:
                    return None

                resp.raise_for_status()
                return resp.json()

            except httpx.TimeoutException:
                await asyncio.sleep(2 ** min(attempt, 3))
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (502, 503):
                    await asyncio.sleep(2 ** min(attempt, 3))
                    continue
                raise

        raise RuntimeError(f"REST pooled failed after {max_retries} retries")

    # --- Search ---

    async def search_prs(
        self, query: str, per_page: int = 100, max_results: int = 1000
    ) -> list[dict]:
        """Search for PRs using GitHub Search API.

        Note: GitHub limits search to 1000 results per query.
        Use date partitioning for larger result sets.
        """
        results: list[dict] = []
        page = 1

        while len(results) < max_results:
            data = await self.rest_get(
                "/search/issues",
                params={"q": query, "per_page": per_page, "page": page},
            )

            items = data.get("items", [])
            if not items:
                break

            results.extend(items)
            total = data.get("total_count", 0)
            logger.info(f"Search page {page}: got {len(items)} items (total: {total})")

            if len(results) >= total or len(results) >= max_results:
                break

            page += 1

        return results[:max_results]

    # --- PR Data Fetching ---

    PR_LIFECYCLE_QUERY = """
    query($owner: String!, $repo: String!, $number: Int!) {
      repository(owner: $owner, name: $repo) {
        pullRequest(number: $number) {
          number
          title
          body
          url
          state
          merged
          mergedAt
          createdAt
          closedAt
          additions
          deletions
          changedFiles
          baseRefOid
          headRefOid
          author { login }
          mergedBy { login }
          labels(first: 20) { nodes { name } }
          commits(first: 100) {
            nodes {
              commit {
                oid
                message
                committedDate
                author { user { login } name }
                additions
                deletions
                changedFilesIfAvailable
              }
            }
            pageInfo { hasNextPage endCursor }
          }
          reviews(first: 50) {
            nodes {
              databaseId
              author { login ... on Bot { id } }
              state
              body
              submittedAt
              commit { oid }
              comments(first: 50) {
                nodes {
                  databaseId
                  body
                  path
                  line
                  originalLine
                  startLine
                  diffHunk
                  originalCommit { oid }
                  commit { oid }
                  createdAt
                  author { login }
                  outdated
                  replyTo { databaseId }
                }
              }
            }
            pageInfo { hasNextPage endCursor }
          }
          reviewThreads(first: 100) {
            nodes {
              id
              isResolved
              isOutdated
              comments(first: 20) {
                nodes {
                  databaseId
                  body
                  path
                  line
                  originalLine
                  createdAt
                  author { login }
                  outdated
                }
              }
            }
          }
          timelineItems(first: 100, itemTypes: [
            PULL_REQUEST_REVIEW
            MERGED_EVENT
            CLOSED_EVENT
            REVIEW_DISMISSED_EVENT
            HEAD_REF_FORCE_PUSHED_EVENT
            READY_FOR_REVIEW_EVENT
          ]) {
            nodes {
              __typename
              ... on PullRequestReview {
                author { login }
                state
                submittedAt
              }
              ... on MergedEvent {
                actor { login }
                createdAt
                commit { oid }
              }
              ... on ClosedEvent {
                actor { login }
                createdAt
              }
              ... on ReviewDismissedEvent {
                actor { login }
                createdAt
              }
              ... on HeadRefForcePushedEvent {
                id
                actor { login }
                createdAt
                ref { id name prefix }
                beforeCommit {
                  oid
                  message
                  messageHeadline
                  committedDate
                  author { user { login } name }
                }
                afterCommit {
                  oid
                  message
                  messageHeadline
                  committedDate
                  author { user { login } name }
                }
              }
            }
          }
        }
      }
    }
    """

    async def fetch_pr_lifecycle(
        self,
        owner: str,
        repo: str,
        number: int,
    ) -> PRData | None:
        """Fetch complete PR lifecycle data."""
        data = await self.graphql(
            self.PR_LIFECYCLE_QUERY,
            {"owner": owner, "repo": repo, "number": number},
        )

        repository = data.get("repository") or {}
        pr = repository.get("pullRequest")
        if not pr:
            logger.warning(f"PR {owner}/{repo}#{number} not found")
            return None

        return self._parse_pr(f"{owner}/{repo}", pr)

    def _parse_pr(self, repo_full: str, pr: dict) -> PRData:
        """Parse GraphQL PR response into PRData model."""
        # Parse commits
        commits = []
        for node in pr.get("commits", {}).get("nodes") or []:
            c = node.get("commit", {})
            author_user = (c.get("author") or {}).get("user")
            commits.append(
                Commit(
                    oid=c.get("oid", ""),
                    message=c.get("message", ""),
                    committed_date=_parse_dt(c.get("committedDate")),
                    author=(
                        author_user.get("login", "")
                        if author_user
                        else c.get("author", {}).get("name", "")
                    ),
                    additions=c.get("additions", 0),
                    deletions=c.get("deletions", 0),
                    changed_files_count=c.get("changedFilesIfAvailable"),
                    changed_files=[],  # Not available in list query
                )
            )

        # Parse reviews
        reviews = []
        for node in pr.get("reviews", {}).get("nodes") or []:
            author = (node.get("author") or {}).get("login", "unknown")
            is_bot = "id" in (node.get("author") or {})  # Bot type has 'id' field
            comments = []
            for cnode in node.get("comments", {}).get("nodes") or []:
                reply_to = cnode.get("replyTo")
                comments.append(
                    ReviewComment(
                        id=cnode.get("databaseId", 0),
                        body=cnode.get("body", ""),
                        path=cnode.get("path", ""),
                        line=cnode.get("line"),
                        original_line=cnode.get("originalLine"),
                        start_line=cnode.get("startLine"),
                        diff_hunk=cnode.get("diffHunk", ""),
                        original_commit_id=(cnode.get("originalCommit") or {}).get(
                            "oid"
                        ),
                        commit_id=(cnode.get("commit") or {}).get("oid"),
                        created_at=_parse_dt(cnode.get("createdAt")),
                        author=(cnode.get("author") or {}).get("login", "unknown"),
                        is_outdated=cnode.get("outdated", False),
                        in_reply_to_id=reply_to.get("databaseId") if reply_to else None,
                    )
                )

            reviews.append(
                Review(
                    id=node.get("databaseId", 0),
                    author=author,
                    author_type="Bot" if is_bot or author.endswith("[bot]") else "User",
                    state=ReviewState(node.get("state", "COMMENTED")),
                    body=node.get("body", ""),
                    submitted_at=_parse_dt(node.get("submittedAt")),
                    commit_id=(node.get("commit") or {}).get("oid"),
                    comments=comments,
                )
            )

        # Parse review threads
        review_threads = []
        for node in pr.get("reviewThreads", {}).get("nodes") or []:
            thread_comments = []
            for cnode in node.get("comments", {}).get("nodes") or []:
                reply_to = cnode.get("replyTo")
                thread_comments.append(
                    ReviewComment(
                        id=cnode.get("databaseId", 0),
                        body=cnode.get("body", ""),
                        path=cnode.get("path", ""),
                        line=cnode.get("line"),
                        original_line=cnode.get("originalLine"),
                        start_line=cnode.get("startLine"),
                        diff_hunk=cnode.get("diffHunk", ""),
                        original_commit_id=(cnode.get("originalCommit") or {}).get(
                            "oid"
                        ),
                        commit_id=(cnode.get("commit") or {}).get("oid"),
                        created_at=_parse_dt(cnode.get("createdAt")),
                        author=(cnode.get("author") or {}).get("login", "unknown"),
                        is_outdated=cnode.get("outdated", False),
                        in_reply_to_id=(
                            reply_to.get("databaseId") if reply_to else None
                        ),
                    )
                )
            review_threads.append(
                ReviewThread(
                    id=node.get("id", ""),
                    is_resolved=node.get("isResolved", False),
                    is_outdated=node.get("isOutdated", False),
                    comments=thread_comments,
                )
            )

        # Parse timeline events
        timeline_events = []
        for node in pr.get("timelineItems", {}).get("nodes") or []:
            typename = node.get("__typename", "")
            actor = (node.get("actor") or node.get("author") or {}).get("login", "")
            created = node.get("createdAt") or node.get("submittedAt")
            details: dict[str, Any] = {}
            if typename == "PullRequestReview":
                details["state"] = node.get("state", "")
            elif typename == "MergedEvent":
                details["commit_oid"] = (node.get("commit") or {}).get("oid", "")
            elif typename == "HeadRefForcePushedEvent":
                event_id = node.get("id")
                ref = _force_push_ref_details(node.get("ref"))
                before_commit = _force_push_commit_details(node.get("beforeCommit"))
                after_commit = _force_push_commit_details(node.get("afterCommit"))
                if isinstance(event_id, str):
                    details["id"] = event_id
                if ref is not None:
                    details["ref"] = ref
                if before_commit is not None:
                    details["before_commit"] = before_commit
                if after_commit is not None:
                    details["after_commit"] = after_commit

            timeline_events.append(
                TimelineEvent(
                    event_type=typename,
                    actor=actor,
                    created_at=_parse_dt(created),
                    details=details,
                )
            )

        pr_author = (pr.get("author") or {}).get("login", "unknown")
        merged_by = (pr.get("mergedBy") or {}).get("login")
        labels = [n.get("name", "") for n in (pr.get("labels", {}).get("nodes") or [])]

        return PRData(
            repo=repo_full,
            number=pr.get("number", 0),
            url=pr.get("url", ""),
            title=pr.get("title", ""),
            body=pr.get("body", ""),
            author=pr_author,
            state=pr.get("state", ""),
            merged=pr.get("merged", False),
            merged_at=_parse_dt(pr.get("mergedAt")),
            merged_by=merged_by,
            created_at=_parse_dt(pr.get("createdAt")),
            closed_at=_parse_dt(pr.get("closedAt")),
            additions=pr.get("additions", 0),
            deletions=pr.get("deletions", 0),
            changed_files=pr.get("changedFiles", 0),
            base_commit=pr.get("baseRefOid"),
            head_commit=pr.get("headRefOid"),
            commits=commits,
            reviews=reviews,
            review_threads=review_threads,
            timeline_events=timeline_events,
            labels=labels,
        )

    # --- Complete PR fetching with issue comments and pagination ---

    COMPLETE_PR_LIFECYCLE_QUERY = """
    query($owner: String!, $repo: String!, $number: Int!) {
      rateLimit { cost remaining resetAt }
      repository(owner: $owner, name: $repo) {
        pullRequest(number: $number) {
          number
          title
          body
          url
          state
          merged
          mergedAt
          createdAt
          closedAt
          additions
          deletions
          changedFiles
          baseRefOid
          headRefOid
          author { login }
          mergedBy { login }
          labels(first: 100) {
            totalCount
            nodes { name }
            pageInfo { hasNextPage endCursor }
          }
          commits(first: 100) {
            totalCount
            nodes {
              commit {
                oid
                message
                committedDate
                author { user { login } name }
                additions
                deletions
                changedFilesIfAvailable
              }
            }
            pageInfo { hasNextPage endCursor }
          }
          reviews(first: 100) {
            totalCount
            nodes {
              id
              databaseId
              author { login ... on Bot { id } }
              state
              body
              submittedAt
              commit { oid }
              comments(first: 100) {
                totalCount
                nodes {
                  databaseId
                  body
                  path
                  line
                  originalLine
                  startLine
                  diffHunk
                  originalCommit { oid }
                  commit { oid }
                  createdAt
                  author { login }
                  outdated
                  replyTo { databaseId }
                }
                pageInfo { hasNextPage endCursor }
              }
            }
            pageInfo { hasNextPage endCursor }
          }
          reviewThreads(first: 100) {
            totalCount
            nodes {
              id
              isResolved
              isOutdated
              comments(first: 100) {
                totalCount
                nodes {
                  databaseId
                  body
                  path
                  line
                  originalLine
                  startLine
                  diffHunk
                  originalCommit { oid }
                  commit { oid }
                  createdAt
                  author { login }
                  outdated
                  replyTo { databaseId }
                }
                pageInfo { hasNextPage endCursor }
              }
            }
            pageInfo { hasNextPage endCursor }
          }
          comments(first: 100) {
            totalCount
            nodes {
              databaseId
              author { login ... on Bot { id } }
              body
              createdAt
            }
            pageInfo { hasNextPage endCursor }
          }
          timelineItems(first: 100, itemTypes: [
            PULL_REQUEST_REVIEW
            MERGED_EVENT
            CLOSED_EVENT
            REVIEW_DISMISSED_EVENT
            HEAD_REF_FORCE_PUSHED_EVENT
            READY_FOR_REVIEW_EVENT
          ]) {
            totalCount
            nodes {
              __typename
              ... on PullRequestReview {
                author { login }
                state
                submittedAt
              }
              ... on MergedEvent {
                actor { login }
                createdAt
                commit { oid }
              }
              ... on ClosedEvent {
                actor { login }
                createdAt
              }
              ... on ReviewDismissedEvent {
                actor { login }
                createdAt
              }
              ... on HeadRefForcePushedEvent {
                id
                actor { login }
                createdAt
                ref { id name prefix }
                beforeCommit {
                  oid
                  message
                  messageHeadline
                  committedDate
                  author { user { login } name }
                }
                afterCommit {
                  oid
                  message
                  messageHeadline
                  committedDate
                  author { user { login } name }
                }
              }
              ... on ReadyForReviewEvent {
                actor { login }
                createdAt
              }
            }
            pageInfo { hasNextPage endCursor }
          }
        }
      }
    }
    """

    PR_CONNECTION_PAGE_QUERY = """
    query(
      $owner: String!, $repo: String!, $number: Int!,
      $fetchLabels: Boolean!, $labelsCursor: String,
      $fetchCommits: Boolean!, $commitsCursor: String,
      $fetchReviews: Boolean!, $reviewsCursor: String,
      $fetchReviewThreads: Boolean!, $reviewThreadsCursor: String,
      $fetchComments: Boolean!, $commentsCursor: String,
      $fetchTimelineItems: Boolean!, $timelineItemsCursor: String
    ) {
      repository(owner: $owner, name: $repo) {
        pullRequest(number: $number) {
          number
          labels(first: 100, after: $labelsCursor)
            @include(if: $fetchLabels) {
            totalCount
            nodes { name }
            pageInfo { hasNextPage endCursor }
          }
          commits(first: 100, after: $commitsCursor)
            @include(if: $fetchCommits) {
            totalCount
            nodes {
              commit {
                oid
                message
                committedDate
                author { user { login } name }
                additions
                deletions
                changedFilesIfAvailable
              }
            }
            pageInfo { hasNextPage endCursor }
          }
          reviews(first: 100, after: $reviewsCursor)
            @include(if: $fetchReviews) {
            totalCount
            nodes {
              id
              databaseId
              author { login ... on Bot { id } }
              state
              body
              submittedAt
              commit { oid }
              comments(first: 100) {
                totalCount
                nodes {
                  databaseId
                  body
                  path
                  line
                  originalLine
                  startLine
                  diffHunk
                  originalCommit { oid }
                  commit { oid }
                  createdAt
                  author { login }
                  outdated
                  replyTo { databaseId }
                }
                pageInfo { hasNextPage endCursor }
              }
            }
            pageInfo { hasNextPage endCursor }
          }
          reviewThreads(first: 100, after: $reviewThreadsCursor)
            @include(if: $fetchReviewThreads) {
            totalCount
            nodes {
              id
              isResolved
              isOutdated
              comments(first: 100) {
                totalCount
                nodes {
                  databaseId
                  body
                  path
                  line
                  originalLine
                  startLine
                  diffHunk
                  originalCommit { oid }
                  commit { oid }
                  createdAt
                  author { login }
                  outdated
                  replyTo { databaseId }
                }
                pageInfo { hasNextPage endCursor }
              }
            }
            pageInfo { hasNextPage endCursor }
          }
          comments(first: 100, after: $commentsCursor)
            @include(if: $fetchComments) {
            totalCount
            nodes {
              databaseId
              author { login ... on Bot { id } }
              body
              createdAt
            }
            pageInfo { hasNextPage endCursor }
          }
          timelineItems(
            first: 100,
            after: $timelineItemsCursor,
            itemTypes: [
              PULL_REQUEST_REVIEW
              MERGED_EVENT
              CLOSED_EVENT
              REVIEW_DISMISSED_EVENT
              HEAD_REF_FORCE_PUSHED_EVENT
              READY_FOR_REVIEW_EVENT
            ]
          ) @include(if: $fetchTimelineItems) {
            totalCount
            nodes {
              __typename
              ... on PullRequestReview {
                author { login }
                state
                submittedAt
              }
              ... on MergedEvent {
                actor { login }
                createdAt
                commit { oid }
              }
              ... on ClosedEvent {
                actor { login }
                createdAt
              }
              ... on ReviewDismissedEvent {
                actor { login }
                createdAt
              }
              ... on HeadRefForcePushedEvent {
                id
                actor { login }
                createdAt
                ref { id name prefix }
                beforeCommit {
                  oid
                  message
                  messageHeadline
                  committedDate
                  author { user { login } name }
                }
                afterCommit {
                  oid
                  message
                  messageHeadline
                  committedDate
                  author { user { login } name }
                }
              }
              ... on ReadyForReviewEvent {
                actor { login }
                createdAt
              }
            }
            pageInfo { hasNextPage endCursor }
          }
        }
      }
    }
    """

    REVIEW_COMMENTS_PAGE_QUERY = """
    query($nodeId: ID!, $cursor: String) {
      node(id: $nodeId) {
        ... on PullRequestReview {
          id
          comments(first: 100, after: $cursor) {
            totalCount
            nodes {
              databaseId
              body
              path
              line
              originalLine
              startLine
              diffHunk
              originalCommit { oid }
              commit { oid }
              createdAt
              author { login }
              outdated
              replyTo { databaseId }
            }
            pageInfo { hasNextPage endCursor }
          }
        }
      }
    }
    """

    REVIEW_THREAD_COMMENTS_PAGE_QUERY = """
    query($nodeId: ID!, $cursor: String) {
      node(id: $nodeId) {
        ... on PullRequestReviewThread {
          id
          comments(first: 100, after: $cursor) {
            totalCount
            nodes {
              databaseId
              body
              path
              line
              originalLine
              startLine
              diffHunk
              originalCommit { oid }
              commit { oid }
              createdAt
              author { login }
              outdated
              replyTo { databaseId }
            }
            pageInfo { hasNextPage endCursor }
          }
        }
      }
    }
    """

    async def _paginate_pr_connections(
        self,
        owner: str,
        repo: str,
        number: int,
        pr: dict[str, Any],
    ) -> None:
        """Exhaust every top-level PR connection, failing closed per field."""

        variable_suffixes = {
            "labels": "Labels",
            "commits": "Commits",
            "reviews": "Reviews",
            "reviewThreads": "ReviewThreads",
            "comments": "Comments",
            "timelineItems": "TimelineItems",
        }
        pending: dict[str, str] = {}
        seen_cursors: dict[str, set[str]] = {}
        for field in variable_suffixes:
            section = pr.get(field)
            try:
                cursor = _next_connection_cursor(section)
            except _PaginationProofError as exc:
                logger.warning(
                    "Cannot prove initial %s pagination for %s/%s#%s: %s",
                    field,
                    owner,
                    repo,
                    number,
                    exc,
                )
                _invalidate_connection(section)
                continue
            if cursor is not None:
                pending[field] = cursor
                seen_cursors[field] = {cursor}

        while pending:
            variables: dict[str, Any] = {
                "owner": owner,
                "repo": repo,
                "number": number,
            }
            for field, suffix in variable_suffixes.items():
                variables[f"fetch{suffix}"] = field in pending
                variables[f"{field}Cursor"] = pending.get(field)
            try:
                data = await self.graphql(self.PR_CONNECTION_PAGE_QUERY, variables)
                repository = data.get("repository")
                page_pr = (
                    repository.get("pullRequest")
                    if isinstance(repository, dict)
                    else None
                )
                if not isinstance(page_pr, dict) or page_pr.get("number") != number:
                    raise _PaginationProofError(
                        "pagination response is not bound to the requested PR"
                    )
            except Exception as exc:
                logger.warning(
                    "Top-level pagination failed closed for %s/%s#%s: %s",
                    owner,
                    repo,
                    number,
                    exc,
                )
                for field in pending:
                    _invalidate_connection(pr.get(field))
                break

            for field, previous_cursor in list(pending.items()):
                target = pr.get(field)
                try:
                    if not isinstance(target, dict):
                        raise _PaginationProofError(
                            "initial connection is not an object"
                        )
                    next_cursor = _append_connection_page(
                        target,
                        page_pr.get(field),
                        previous_cursor=previous_cursor,
                    )
                    if next_cursor is not None and next_cursor in seen_cursors[field]:
                        raise _PaginationProofError("connection cursor repeated")
                except _PaginationProofError as exc:
                    logger.warning(
                        "Pagination failed closed for %s on %s/%s#%s: %s",
                        field,
                        owner,
                        repo,
                        number,
                        exc,
                    )
                    _invalidate_connection(target)
                    pending.pop(field)
                    continue
                if next_cursor is None:
                    pending.pop(field)
                else:
                    pending[field] = next_cursor
                    seen_cursors[field].add(next_cursor)

    async def _paginate_nested_comments(
        self,
        nodes: Any,
        *,
        query: str,
        owner: str,
        repo: str,
        number: int,
        label: str,
    ) -> None:
        """Exhaust each review/thread comment connection independently."""

        if not isinstance(nodes, list):
            return
        for parent in nodes:
            if not isinstance(parent, dict):
                continue
            comments = parent.get("comments")
            try:
                cursor = _next_connection_cursor(comments)
            except _PaginationProofError as exc:
                logger.warning(
                    "Cannot prove initial %s comments for %s/%s#%s: %s",
                    label,
                    owner,
                    repo,
                    number,
                    exc,
                )
                _invalidate_connection(comments)
                continue
            if cursor is None:
                continue
            node_id = parent.get("id")
            if not isinstance(node_id, str) or not node_id:
                _invalidate_connection(comments)
                continue
            seen_cursors = {cursor}
            while cursor is not None:
                try:
                    data = await self.graphql(
                        query, {"nodeId": node_id, "cursor": cursor}
                    )
                    page_node = data.get("node")
                    if (
                        not isinstance(page_node, dict)
                        or page_node.get("id") != node_id
                    ):
                        raise _PaginationProofError(
                            "nested page is not bound to its parent node"
                        )
                    if not isinstance(comments, dict):
                        raise _PaginationProofError(
                            "initial nested connection is not an object"
                        )
                    next_cursor = _append_connection_page(
                        comments,
                        page_node.get("comments"),
                        previous_cursor=cursor,
                    )
                    if next_cursor is not None and next_cursor in seen_cursors:
                        raise _PaginationProofError("nested cursor repeated")
                except Exception as exc:
                    logger.warning(
                        "%s comment pagination failed closed for %s/%s#%s: %s",
                        label,
                        owner,
                        repo,
                        number,
                        exc,
                    )
                    _invalidate_connection(comments)
                    break
                cursor = next_cursor
                if cursor is not None:
                    seen_cursors.add(cursor)

    async def fetch_complete_pr_lifecycle(
        self,
        owner: str,
        repo: str,
        number: int,
    ) -> tuple[PRData | None, dict]:
        """Fetch PR lifecycle data with truncation detection.

        Returns:
            (PRData or None, page_info) where page_info maps field names
            to {"hasNextPage": bool, "fetched": int, "total": int}.
        """
        data = await self.graphql(
            self.COMPLETE_PR_LIFECYCLE_QUERY,
            {"owner": owner, "repo": repo, "number": number},
        )

        # Log GraphQL rate limit cost
        rate_limit = data.get("rateLimit", {})
        if rate_limit:
            cost = rate_limit.get("cost", "?")
            remaining = rate_limit.get("remaining", "?")
            logger.debug(
                f"GraphQL cost={cost} remaining={remaining} for {owner}/{repo}#{number}"
            )

        repository = data.get("repository") or {}
        pr = repository.get("pullRequest")
        if not pr:
            logger.warning(f"PR {owner}/{repo}#{number} not found")
            return None, {}

        await self._paginate_pr_connections(owner, repo, number, pr)
        reviews = pr.get("reviews")
        review_nodes = reviews.get("nodes") if isinstance(reviews, dict) else None
        await self._paginate_nested_comments(
            review_nodes,
            query=self.REVIEW_COMMENTS_PAGE_QUERY,
            owner=owner,
            repo=repo,
            number=number,
            label="review",
        )
        review_threads = pr.get("reviewThreads")
        thread_nodes = (
            review_threads.get("nodes") if isinstance(review_threads, dict) else None
        )
        await self._paginate_nested_comments(
            thread_nodes,
            query=self.REVIEW_THREAD_COMMENTS_PAGE_QUERY,
            owner=owner,
            repo=repo,
            number=number,
            label="review-thread",
        )

        # Missing GraphQL fields deliberately remain ``None``; a partial
        # response must never look like a complete empty connection.
        page_info: dict[str, dict] = {}
        for field in (
            "labels",
            "commits",
            "reviews",
            "reviewThreads",
            "comments",
            "timelineItems",
        ):
            page_info[field] = _connection_page_info(pr.get(field))
        page_info["review_comments"] = _nested_connection_page_info(
            review_nodes, "comments"
        )
        page_info["review_thread_comments"] = _nested_connection_page_info(
            thread_nodes, "comments"
        )

        pr_data = self._parse_complete_pr(f"{owner}/{repo}", pr)
        return pr_data, page_info

    def _parse_complete_pr(self, repo_full: str, pr: dict) -> PRData:
        """Parse the complete PR response, including issue comments."""
        pr_data = self._parse_pr(repo_full, pr)

        # Parse issue comments (PR top-level comments, not review inline)
        issue_comments = []
        for node in pr.get("comments", {}).get("nodes") or []:
            author = (node.get("author") or {}).get("login", "unknown")
            is_bot = "id" in (node.get("author") or {})
            issue_comments.append(
                IssueComment(
                    id=node.get("databaseId", 0),
                    author=author,
                    author_type=(
                        "Bot" if is_bot or author.endswith("[bot]") else "User"
                    ),
                    body=node.get("body", ""),
                    created_at=_parse_dt(node.get("createdAt")),
                )
            )
        pr_data.issue_comments = issue_comments

        return pr_data

    # --- Commit changed files (REST, needed for verification) ---

    async def fetch_commit_files(self, owner: str, repo: str, sha: str) -> list[str]:
        """Fetch list of files changed in a commit (REST API)."""
        data = await self.rest_get(f"/repos/{owner}/{repo}/commits/{sha}")
        files = data.get("files", [])
        return [f.get("filename", "") for f in files]

    # --- PR diff (REST) ---

    async def fetch_pr_diff(self, owner: str, repo: str, number: int) -> str:
        """Fetch the unified diff for a PR."""
        await self._rate_limiter.acquire()
        resp = await self._client.get(
            f"{self.REST_URL}/repos/{owner}/{repo}/pulls/{number}",
            headers={"Accept": "application/vnd.github.v3.diff"},
        )
        self._rate_limiter.update_from_headers(resp.headers)
        resp.raise_for_status()
        return resp.text


def _parse_dt(value: str | None) -> datetime:
    """Parse an ISO datetime string, defaulting to epoch for None."""
    if not value:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    # Handle GitHub's ISO format: 2025-06-01T10:00:00Z
    value = value.replace("Z", "+00:00")
    return datetime.fromisoformat(value)
