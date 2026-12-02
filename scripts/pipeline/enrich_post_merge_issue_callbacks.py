#!/usr/bin/env python3
"""Add bounded post-merge callback text to raw PR JSONL rows.

Two timeline item types on the target PR are queried, ``CROSS_REFERENCED_EVENT``
and ``REFERENCED_EVENT``, and three kinds of card are retained, all strictly
after merge and within the configured horizon:

- ``issue``: an Issue whose title/body names the target PR (the original
  narrow check);
- ``revert_pull_request``: a pull request that names the target PR *and* reads
  as a revert of it (title starts with "Revert", or a line naming the PR says
  it reverts it); whether that revert merged is recorded as a platform fact;
- ``revert_commit``: a commit that references the target PR whose message
  reads as a revert of it.

Other pull-request cross-references, comments, diffs, and inferred bug labels
are deliberately excluded.  The Issue/PR title/body and the commit message are
the GitHub snapshot observed at collection time.

Each output row is the unchanged input object plus the strict
``_crv2_post_merge_issue_callbacks`` field consumed by the episode builder.
``timeline_complete`` is false when the full horizon has not matured, the API
or pagination is incomplete, or an in-window Issue callback cannot be safely
materialized.  Card/body bounds are explicit and deterministic.

Example::

    GITHUB_TOKEN=... uv run python \
      scripts/pipeline/enrich_post_merge_issue_callbacks.py \
      --input raw_prs.jsonl --output raw_prs.with_issue_callbacks.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lego_review.github.token_pool import TokenPool  # noqa: E402
from lego_review.pr_episode.commit_comment_enrich import load_tokens  # noqa: E402

ENRICHMENT_FIELD = "_crv2_post_merge_issue_callbacks"
SCHEMA_VERSION = "post_merge_issue_callbacks"
CARD_KINDS = ("issue", "revert_pull_request", "revert_commit")
MAX_COMMIT_MESSAGE_CHARS = 4_000
#: A title or commit headline that announces a revert. GitHub's own button
#: produces `Revert "<title> (#N)"`; humans write `revert: ...`, `[Revert] ...`,
#: `Revert of #N` and so on. Anchored at the start so that "do not revert this"
#: in a title does not count.
_REVERT_HEAD = re.compile(r"^\W*revert(?:s|ed|ing)?\b", re.I)
#: A line naming the PR that itself opens with the revert verb, as GitHub's
#: generated body does ("Reverts owner/repo#N") and as people write ("This
#: reverts #N"). "Do not revert #N yet" names the PR but does not open with it.
_REVERT_LINE = re.compile(
    r"^\W*(?:this\s+(?:pr\s+|pull\s+request\s+)?)?revert(?:s|ed|ing)?\b", re.I)
DEFAULT_API_BASE = "https://api.github.com"
DEFAULT_HORIZON_DAYS = 180
DEFAULT_MAX_PAGES = 20
DEFAULT_MAX_CALLBACKS = 8
DEFAULT_MAX_BODY_CHARS = 12_000
MAX_TITLE_CHARS = 512
MAX_REFERENCE_TEXTS = 5
MAX_REFERENCE_CHARS = 2_000

TIMELINE_QUERY = """
query($owner:String!,$name:String!,$number:Int!,$cursor:String) {
  repository(owner:$owner,name:$name) {
    pullRequest(number:$number) {
      timelineItems(
        first:100,
        after:$cursor,
        itemTypes:[CROSS_REFERENCED_EVENT, REFERENCED_EVENT]
      ) {
        pageInfo { hasNextPage endCursor }
        nodes {
          __typename
          ... on CrossReferencedEvent {
            createdAt
            source {
              __typename
              ... on Issue {
                number
                title
                body
                url
                repository { nameWithOwner }
              }
              ... on PullRequest {
                number
                title
                body
                url
                state
                merged
                mergedAt
                repository { nameWithOwner }
              }
            }
          }
          ... on ReferencedEvent {
            createdAt
            isDirectReference
            commitRepository { nameWithOwner }
            commit {
              oid
              url
              messageHeadline
              message
              committedDate
            }
          }
        }
      }
    }
  }
}
"""


class InputRowError(ValueError):
    """A raw PR row lacks the identity/time needed for collection."""


@dataclass(frozen=True)
class TimelineFetch:
    """Raw timeline result with explicit transport/pagination coverage."""

    nodes: tuple[dict[str, Any], ...]
    pages_fetched: int
    complete: bool
    has_next_page: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnrichmentConfig:
    horizon_days: int = DEFAULT_HORIZON_DAYS
    max_callbacks: int = DEFAULT_MAX_CALLBACKS
    max_body_chars: int = DEFAULT_MAX_BODY_CHARS

    def __post_init__(self) -> None:
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be positive")
        if not 1 <= self.max_callbacks <= DEFAULT_MAX_CALLBACKS:
            raise ValueError(f"max_callbacks must be in [1, {DEFAULT_MAX_CALLBACKS}]")
        if not 1 <= self.max_body_chars <= DEFAULT_MAX_BODY_CHARS:
            raise ValueError(f"max_body_chars must be in [1, {DEFAULT_MAX_BODY_CHARS}]")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_time(value: Any, *, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise InputRowError(f"{field} must be a non-empty ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise InputRowError(f"{field} is not valid ISO-8601") from exc
    if parsed.tzinfo is None:
        raise InputRowError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _iso_z(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("datetime must include a timezone")
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _identity(row: Mapping[str, Any]) -> tuple[str, int, datetime]:
    repo_value = row.get("repo", row.get("repository"))
    if not isinstance(repo_value, str):
        raise InputRowError("repo must be an owner/name string")
    repo = repo_value.strip()
    if repo.count("/") != 1 or any(not part for part in repo.split("/", 1)):
        raise InputRowError("repo must be an owner/name string")

    number_value = row.get("number", row.get("pr_number"))
    if isinstance(number_value, bool):
        raise InputRowError("number/pr_number must be a positive integer")
    try:
        number = int(number_value)
    except (TypeError, ValueError) as exc:
        raise InputRowError("number/pr_number must be a positive integer") from exc
    if number < 1:
        raise InputRowError("number/pr_number must be a positive integer")
    return repo, number, _parse_time(row.get("merged_at"), field="merged_at")


class GitHubIssueCallbackClient:
    """Small async GraphQL client for one restricted timeline connection."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        api_base: str = DEFAULT_API_BASE,
        concurrency: int = 12,
        max_pages: int = DEFAULT_MAX_PAGES,
        max_retries: int = 4,
        timeout_seconds: float = 45.0,
        token_pool: TokenPool | None = None,
    ) -> None:
        if client is not None and transport is not None:
            raise ValueError("client and transport are mutually exclusive")
        self._pool = token_pool
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        if max_pages < 1:
            raise ValueError("max_pages must be positive")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        self.graphql_url = f"{api_base.rstrip('/')}/graphql"
        self.max_pages = max_pages
        self.max_retries = max_retries
        self._sem = asyncio.Semaphore(concurrency)
        self._owns_client = client is None
        if client is not None:
            self.client = client
        else:
            headers = {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "lego-review-post-merge-issue-callback-enricher",
            }
            # With a pool every request carries its own token; without one the
            # single ambient token goes on the client, as before.
            token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
            if token and token_pool is None:
                headers["Authorization"] = f"Bearer {token}"
            self.client = httpx.AsyncClient(
                headers=headers,
                timeout=timeout_seconds,
                transport=transport,
                follow_redirects=False,
            )

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def __aenter__(self) -> GitHubIssueCallbackClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        response: httpx.Response | None = None
        retry_on = {403, 429, 502, 503, 504} | ({401} if self._pool else set())
        # A pool can rotate past a bad token, so it earns extra attempts.
        attempts = self.max_retries + (self._pool.active_count if self._pool else 0)
        for attempt in range(attempts + 1):
            token = await self._pool.acquire() if self._pool else None
            headers = {"Authorization": f"Bearer {token}"} if token else None
            try:
                async with self._sem:
                    response = await self.client.post(
                        self.graphql_url, json=body, headers=headers)
            except httpx.HTTPError:
                if attempt == attempts:
                    raise
            else:
                if self._pool and token:
                    self._account(token, response)
                if response.status_code not in retry_on:
                    return response
                if attempt == attempts:
                    return response
            await asyncio.sleep(min(2 ** min(attempt, 4), 16))
        assert response is not None  # pragma: no cover - loop invariant
        return response

    def _account(self, token: str, response: httpx.Response) -> None:
        """Feed rate-limit headers back to the pool; never log the token."""

        assert self._pool is not None
        try:
            remaining = int(response.headers.get("x-ratelimit-remaining", -1))
            reset_at = int(response.headers.get("x-ratelimit-reset", 0) or 0)
        except ValueError:
            remaining, reset_at = -1, 0
        if remaining >= 0:
            self._pool.update_remaining(token, remaining, reset_at)
        if response.status_code == 401:
            self._pool.mark_invalid(token)
        elif response.status_code in (403, 429):
            self._pool.mark_exhausted(token, reset_at or time.time() + 300)

    async def fetch_timeline(self, repo: str, number: int) -> TimelineFetch:
        owner, name = repo.split("/", 1)
        cursor: str | None = None
        nodes: list[dict[str, Any]] = []
        errors: list[str] = []
        pages = 0
        has_next_page = False

        for _page_number in range(1, self.max_pages + 1):
            try:
                response = await self._post(
                    {
                        "query": TIMELINE_QUERY,
                        "variables": {
                            "owner": owner,
                            "name": name,
                            "number": number,
                            "cursor": cursor,
                        },
                    }
                )
            except httpx.HTTPError as exc:
                errors.append(f"network:{type(exc).__name__}")
                break
            if response.status_code != 200:
                errors.append(f"github_http_{response.status_code}")
                break
            try:
                payload = response.json()
            except (json.JSONDecodeError, ValueError):
                errors.append("github_response_not_json")
                break
            if not isinstance(payload, Mapping):
                errors.append("github_response_not_object")
                break
            if payload.get("errors"):
                errors.append("graphql_error")
                break
            data = payload.get("data")
            repository = data.get("repository") if isinstance(data, Mapping) else None
            pull_request = (
                repository.get("pullRequest")
                if isinstance(repository, Mapping)
                else None
            )
            if not isinstance(pull_request, Mapping):
                errors.append("pull_request_unavailable")
                break
            connection = pull_request.get("timelineItems")
            if not isinstance(connection, Mapping):
                errors.append("timeline_connection_unavailable")
                break
            page_nodes = connection.get("nodes")
            if not isinstance(page_nodes, list):
                errors.append("timeline_nodes_not_list")
                break
            if any(not isinstance(item, dict) for item in page_nodes):
                errors.append("timeline_node_not_object")
                break
            nodes.extend(page_nodes)
            pages += 1
            page_info = connection.get("pageInfo")
            if not isinstance(page_info, Mapping):
                errors.append("timeline_page_info_unavailable")
                break
            has_next_page = page_info.get("hasNextPage") is True
            if not has_next_page:
                return TimelineFetch(
                    nodes=tuple(nodes),
                    pages_fetched=pages,
                    complete=True,
                    has_next_page=False,
                )
            next_cursor = page_info.get("endCursor")
            if not isinstance(next_cursor, str) or not next_cursor:
                errors.append("timeline_next_cursor_missing")
                break
            cursor = next_cursor

        if has_next_page and not errors:
            errors.append("timeline_page_cap_reached")
        return TimelineFetch(
            nodes=tuple(nodes),
            pages_fetched=pages,
            complete=False,
            has_next_page=has_next_page,
            errors=tuple(errors),
        )


def _reference_patterns(
    repo: str, number: int, *, same_repository: bool
) -> list[re.Pattern[str]]:
    owner, name = (re.escape(part) for part in repo.split("/", 1))
    patterns = [
        re.compile(rf"https?://github\.com/{owner}/{name}/pull/{number}\b", re.I),
        re.compile(rf"(?<![A-Za-z0-9_.-]){owner}/{name}#{number}\b", re.I),
    ]
    if same_repository:
        patterns.append(re.compile(rf"(?<![A-Za-z0-9_])#{number}\b"))
    return patterns


def _reference_texts(
    *, title: str, body: str, repo: str, number: int, same_repository: bool
) -> tuple[list[str], bool]:
    """Extract bounded verbatim lines that name the target PR."""

    patterns = _reference_patterns(repo, number, same_repository=same_repository)
    candidates: list[tuple[str, bool]] = []

    def add_match(text: str) -> None:
        text = text.strip()
        matches = [match for pattern in patterns if (match := pattern.search(text))]
        if not matches:
            return
        match_start = min(match.start() for match in matches)
        if len(text) <= MAX_REFERENCE_CHARS:
            candidates.append((text, False))
            return
        start = max(0, match_start - MAX_REFERENCE_CHARS // 2)
        end = min(len(text), start + MAX_REFERENCE_CHARS)
        start = max(0, end - MAX_REFERENCE_CHARS)
        candidates.append((text[start:end].strip(), True))

    add_match(title)
    for match in re.finditer(r"[^\r\n]+", body):
        add_match(match.group(0))

    unique: list[str] = []
    seen: set[str] = set()
    any_text_truncated = False
    for candidate, candidate_truncated in candidates:
        any_text_truncated = any_text_truncated or candidate_truncated
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        unique.append(candidate)
    list_truncated = len(unique) > MAX_REFERENCE_TEXTS
    return unique[:MAX_REFERENCE_TEXTS], any_text_truncated or list_truncated


def _callback_id(prefix: str, *parts: Any) -> str:
    material = json.dumps(list(parts), ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(material).hexdigest()[:24]}"


def _repo_name(value: Any) -> str | None:
    """`owner/name` from a `repository`/`commitRepository` object, else None."""

    name = value.get("nameWithOwner") if isinstance(value, Mapping) else None
    if not isinstance(name, str):
        return None
    name = name.strip()
    if name.count("/") != 1 or any(not part for part in name.split("/", 1)):
        return None
    return name


def _reads_as_revert(title: str, references: Sequence[str]) -> bool:
    """A revert announces itself in the title, or in the line naming the PR."""

    if _REVERT_HEAD.match(title):
        return True
    return any(_REVERT_LINE.match(text) for text in references)


def _issue_or_pull_card(
    node: Mapping[str, Any],
    source: Mapping[str, Any],
    *,
    kind: str,
    target_repo: str,
    target_number: int,
    occurred: datetime,
    max_body_chars: int,
) -> tuple[dict[str, Any] | None, bool]:
    source_repo = _repo_name(source.get("repository"))
    if source_repo is None:
        return None, True
    number_value = source.get("number")
    if isinstance(number_value, bool) or not isinstance(number_value, int):
        return None, True
    url = source.get("url")
    if number_value < 1 or not isinstance(url, str) or not url.strip():
        return None, True
    title_value = source.get("title")
    body_value = source.get("body")
    if not isinstance(title_value, str) or not title_value:
        return None, True
    if body_value is not None and not isinstance(body_value, str):
        return None, True
    title, body = title_value, body_value or ""
    same_repository = source_repo.casefold() == target_repo.casefold()
    references, references_truncated = _reference_texts(
        title=title, body=body, repo=target_repo, number=target_number,
        same_repository=same_repository)
    occurred_at = _iso_z(occurred)
    if kind == "issue":
        return {
            "kind": "issue",
            "callback_id": _callback_id(
                "issue-crossref", target_repo.casefold(), target_number,
                occurred_at, source_repo.casefold(), number_value),
            "occurred_at": occurred_at,
            "issue_repo": source_repo,
            "issue_number": number_value,
            "issue_url": url.strip(),
            "title_verbatim": title[:MAX_TITLE_CHARS],
            "body_verbatim": body[:max_body_chars],
            "reference_texts_verbatim": references,
            "same_repository": same_repository,
            "body_truncated": len(body) > max_body_chars,
            "reference_texts_truncated": references_truncated,
        }, False
    # A pull request is a card only when it both names the target and reads
    # as a revert of it. Every other pull-request cross-reference (a follow-up,
    # a backport, a "see also") is outside this narrow check, as before.
    if not references or not _reads_as_revert(title, references):
        return None, False
    merged = source.get("merged")
    if not isinstance(merged, bool):
        return None, True
    merged_at = source.get("mergedAt")
    if merged_at is not None and not isinstance(merged_at, str):
        return None, True
    state = source.get("state")
    return {
        "kind": "revert_pull_request",
        "callback_id": _callback_id(
            "revert-pr", target_repo.casefold(), target_number,
            source_repo.casefold(), number_value),
        "occurred_at": occurred_at,
        "pull_repo": source_repo,
        "pull_number": number_value,
        "pull_url": url.strip(),
        "revert_merged": merged,
        "revert_merged_at": merged_at,
        "revert_state": state if isinstance(state, str) else None,
        "title_verbatim": title[:MAX_TITLE_CHARS],
        "body_verbatim": body[:max_body_chars],
        "reference_texts_verbatim": references,
        "same_repository": same_repository,
        "body_truncated": len(body) > max_body_chars,
        "reference_texts_truncated": references_truncated,
    }, False


def _revert_commit_card(
    node: Mapping[str, Any],
    *,
    target_repo: str,
    target_number: int,
    occurred: datetime,
) -> tuple[dict[str, Any] | None, bool]:
    commit = node.get("commit")
    commit_repo = _repo_name(node.get("commitRepository"))
    if not isinstance(commit, Mapping):
        # A commit we cannot read in our own repository could be the revert;
        # one in a repository we cannot see is outside the check.
        same = commit_repo is not None and \
            commit_repo.casefold() == target_repo.casefold()
        return None, same
    if commit_repo is None:
        return None, True
    oid = commit.get("oid")
    headline = commit.get("messageHeadline")
    message = commit.get("message")
    url = commit.get("url")
    if not isinstance(oid, str) or not re.fullmatch(r"[0-9a-f]{7,64}", oid):
        return None, True
    if not isinstance(headline, str) or not isinstance(message, str):
        return None, True
    if not isinstance(url, str) or not url.strip():
        return None, True
    committed_at = commit.get("committedDate")
    if committed_at is not None and not isinstance(committed_at, str):
        return None, True
    same_repository = commit_repo.casefold() == target_repo.casefold()
    references, references_truncated = _reference_texts(
        title=headline, body=message, repo=target_repo, number=target_number,
        same_repository=same_repository)
    if not references or not _REVERT_HEAD.match(headline):
        return None, False
    return {
        "kind": "revert_commit",
        "callback_id": _callback_id("revert-commit", target_repo.casefold(),
                                    target_number, oid),
        "occurred_at": _iso_z(occurred),
        "commit_repo": commit_repo,
        "commit_oid": oid,
        "commit_url": url.strip(),
        "committed_at": committed_at,
        "is_direct_reference": node.get("isDirectReference") is True,
        "title_verbatim": headline[:MAX_TITLE_CHARS],
        "body_verbatim": message[:MAX_COMMIT_MESSAGE_CHARS],
        "reference_texts_verbatim": references,
        "same_repository": same_repository,
        "body_truncated": len(message) > MAX_COMMIT_MESSAGE_CHARS,
        "reference_texts_truncated": references_truncated,
    }, False


def _normalize_callback(
    node: Mapping[str, Any],
    *,
    target_repo: str,
    target_number: int,
    merged_at: datetime,
    observed_through: datetime,
    max_body_chars: int,
) -> tuple[dict[str, Any] | None, bool]:
    """Return ``(card, malformed_in_window_callback)``.

    Malformed means a node that might have been a card but cannot be read
    well enough to say; it makes the horizon incomplete rather than turning
    into a clean absence.
    """

    kind = node.get("__typename")
    if kind not in {"CrossReferencedEvent", "ReferencedEvent"}:
        # The connection is restricted to these two; a new or malformed node
        # type cannot be safely treated as an irrelevant event.
        return None, True
    try:
        occurred = _parse_time(node.get("createdAt"), field="event.createdAt")
    except InputRowError:
        # Without a timestamp the node cannot be proven outside the horizon.
        return None, True
    if not (merged_at < occurred <= observed_through):
        return None, False
    if kind == "ReferencedEvent":
        return _revert_commit_card(node, target_repo=target_repo,
                                   target_number=target_number,
                                   occurred=occurred)
    source = node.get("source")
    if not isinstance(source, Mapping):
        return None, True
    source_kind = source.get("__typename")
    if source_kind == "Issue":
        return _issue_or_pull_card(node, source, kind="issue",
                                   target_repo=target_repo,
                                   target_number=target_number,
                                   occurred=occurred,
                                   max_body_chars=max_body_chars)
    if source_kind == "PullRequest":
        return _issue_or_pull_card(node, source, kind="revert_pull_request",
                                   target_repo=target_repo,
                                   target_number=target_number,
                                   occurred=occurred,
                                   max_body_chars=max_body_chars)
    # Missing and future union members must not turn into clean absence.
    return None, True


def build_enrichment(
    *,
    repo: str,
    number: int,
    merged_at: datetime,
    collected_at: datetime,
    fetch: TimelineFetch,
    config: EnrichmentConfig,
) -> dict[str, Any]:
    """Build the exact strict raw wrapper; pure apart from explicit inputs."""

    merged_at = merged_at.astimezone(timezone.utc)
    collected_at = collected_at.astimezone(timezone.utc)
    horizon_end = merged_at + timedelta(days=config.horizon_days)
    observed_through = min(collected_at, horizon_end)
    cards: list[dict[str, Any]] = []
    malformed = False
    for node in fetch.nodes:
        card, node_malformed = _normalize_callback(
            node,
            target_repo=repo,
            target_number=number,
            merged_at=merged_at,
            observed_through=observed_through,
            max_body_chars=config.max_body_chars,
        )
        if card is not None:
            cards.append(card)
        malformed = malformed or node_malformed

    cards.sort(key=lambda item: (item["occurred_at"], item["callback_id"]))
    unique_cards: list[dict[str, Any]] = []
    seen: set[str] = set()
    for card in cards:
        if card["callback_id"] in seen:
            continue
        seen.add(card["callback_id"])
        unique_cards.append(card)
    if len(unique_cards) <= config.max_callbacks:
        retained = unique_cards
    else:
        early_count = (config.max_callbacks + 1) // 2
        late_count = config.max_callbacks - early_count
        retained = unique_cards[:early_count]
        if late_count:
            retained.extend(unique_cards[-late_count:])
    omitted_count = len(unique_cards) - len(retained)
    kinds = {kind: sum(1 for c in unique_cards if c["kind"] == kind)
             for kind in CARD_KINDS}
    merged_reverts = sum(1 for c in unique_cards
                         if c["kind"] == "revert_pull_request"
                         and c.get("revert_merged") is True)
    merged_reverts += kinds["revert_commit"]
    return {
        "schema_version": SCHEMA_VERSION,
        "collected_at": _iso_z(collected_at),
        "horizon_days": config.horizon_days,
        "observed_through": _iso_z(observed_through),
        "observed_days": (observed_through - merged_at).days,
        "horizon_matured": collected_at >= horizon_end,
        "timeline_complete": (
            fetch.complete
            and collected_at >= horizon_end
            and not malformed
            and omitted_count == 0
        ),
        "timeline_errors": list(fetch.errors),
        "callbacks": retained,
        "omitted_callback_count": omitted_count,
        "card_kinds": kinds,
        "merged_revert_count": merged_reverts,
    }


async def enrich_row(
    row: Mapping[str, Any],
    *,
    github: GitHubIssueCallbackClient,
    collected_at: datetime,
    config: EnrichmentConfig,
    replace_existing: bool = False,
) -> dict[str, Any]:
    """Return a shallowly preserved raw row with the namespaced enrichment."""

    if ENRICHMENT_FIELD in row and not replace_existing:
        raise InputRowError(
            f"row already contains {ENRICHMENT_FIELD}; pass replace_existing=True"
        )
    repo, number, merged_at = _identity(row)
    fetch = await github.fetch_timeline(repo, number)
    payload = build_enrichment(
        repo=repo,
        number=number,
        merged_at=merged_at,
        collected_at=collected_at,
        fetch=fetch,
        config=config,
    )
    return {**row, ENRICHMENT_FIELD: payload}


def _canonical_line(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    )


def _identity_key(row: Mapping[str, Any]) -> tuple[str, int] | None:
    try:
        repo, number, _merged_at = _identity(row)
    except InputRowError:
        return None
    return repo, number


def already_written(output_path: Path) -> set[tuple[str, int]]:
    """Identities already in an output file, so a rerun only does the rest.

    A trailing partial line (a crash mid-write) is dropped and rewritten; a
    complete line whose identity cannot be read is a corrupt file and stops
    the run rather than being silently redone.
    """

    done: set[tuple[str, int]] = set()
    if not output_path.exists():
        return done
    with output_path.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            key = _identity_key(row)
            if key is None:
                raise InputRowError(f"unreadable identity in {output_path}")
            done.add(key)
    return done


def _truncate_partial_line(output_path: Path) -> None:
    with output_path.open("rb+") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        if size == 0:
            return
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return
        handle.seek(0)
        keep = 0
        for line in handle:
            if line.endswith(b"\n"):
                keep += len(line)
        handle.truncate(keep)


async def enrich_jsonl(
    *,
    input_path: Path,
    output_path: Path,
    github: GitHubIssueCallbackClient,
    collected_at: datetime,
    config: EnrichmentConfig,
    concurrency: int,
    replace_existing: bool = False,
    wanted: set[tuple[str, int]] | None = None,
    resume: bool = False,
    limit: int | None = None,
    progress_every: int = 0,
) -> dict[str, int]:
    """Bounded-memory, input-order-preserving JSONL materialization.

    ``wanted`` restricts the rows written to those identities (the others are
    counted and skipped); ``resume`` appends to an existing output, doing only
    the rows it does not yet hold. Without ``resume`` the output is created
    atomically and must not exist.
    """

    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_path.exists() and not resume:
        raise FileExistsError(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done = already_written(output_path) if resume else set()
    if resume and output_path.exists():
        _truncate_partial_line(output_path)
    counts = {
        "rows": 0,
        "timeline_complete": 0,
        "timeline_incomplete": 0,
        "callbacks_retained": 0,
        "callbacks_omitted": 0,
        "issue_cards": 0,
        "revert_pull_request_cards": 0,
        "revert_commit_cards": 0,
        "rows_with_merged_revert": 0,
        "skipped_not_selected": 0,
        "skipped_already_done": 0,
        "already_done_before_run": len(done),
    }
    if resume:
        handle = output_path.open("a", encoding="utf-8")
        temp_path: Path | None = None
    else:
        temp = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False)
        handle, temp_path = temp, Path(temp.name)
    started = time.monotonic()

    async def flush_batch(batch: list[Mapping[str, Any]]) -> None:
        enriched = await asyncio.gather(
            *(
                enrich_row(
                    row,
                    github=github,
                    collected_at=collected_at,
                    config=config,
                    replace_existing=replace_existing,
                )
                for row in batch
            )
        )
        for row in enriched:
            payload = row[ENRICHMENT_FIELD]
            counts["rows"] += 1
            completeness_key = (
                "timeline_complete"
                if payload["timeline_complete"]
                else "timeline_incomplete"
            )
            counts[completeness_key] += 1
            counts["callbacks_retained"] += len(payload["callbacks"])
            counts["callbacks_omitted"] += payload["omitted_callback_count"]
            for kind in CARD_KINDS:
                counts[f"{kind}_cards"] += payload["card_kinds"][kind]
            counts["rows_with_merged_revert"] += \
                payload["merged_revert_count"] > 0
            handle.write(_canonical_line(row))
        handle.flush()
        os.fsync(handle.fileno())
        if progress_every and counts["rows"] // progress_every != \
                (counts["rows"] - len(enriched)) // progress_every:
            rate = counts["rows"] / max(time.monotonic() - started, 1e-9)
            print(f"  {counts['rows']} rows, {rate:.1f}/s, "
                  f"{counts['callbacks_retained']} cards", file=sys.stderr)

    try:
        batch: list[Mapping[str, Any]] = []
        with input_path.open(encoding="utf-8") as source:
            for line_number, raw_line in enumerate(source, 1):
                if not raw_line.strip():
                    raise InputRowError(f"blank JSONL line at {line_number}")
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise InputRowError(
                        f"invalid JSON at line {line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(row, Mapping):
                    raise InputRowError(f"JSONL line {line_number} must be an object")
                key = _identity_key(row)
                if wanted is not None and key not in wanted:
                    counts["skipped_not_selected"] += 1
                    continue
                if key in done:
                    counts["skipped_already_done"] += 1
                    continue
                batch.append(row)
                if limit and counts["rows"] + len(batch) >= limit:
                    await flush_batch(batch)
                    batch = []
                    break
                if len(batch) >= concurrency * 4:
                    await flush_batch(batch)
                    batch = []
            if batch:
                await flush_batch(batch)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        if temp_path is not None:
            # Hard-link installation is create-only even if another process
            # races us.
            os.link(temp_path, output_path)
            temp_path.unlink()
    except BaseException:
        handle.close()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    counts["elapsed_seconds"] = int(time.monotonic() - started)
    return counts


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="raw PR JSONL")
    parser.add_argument("--output", type=Path, required=True, help="enriched JSONL")
    parser.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    parser.add_argument("--max-callbacks", type=int, default=DEFAULT_MAX_CALLBACKS)
    parser.add_argument("--max-body-chars", type=int, default=DEFAULT_MAX_BODY_CHARS)
    parser.add_argument(
        "--as-of",
        help="UTC observation cutoff (default: one process-wide current timestamp)",
    )
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help=f"replace an existing {ENRICHMENT_FIELD} field in input rows",
    )
    parser.add_argument("--token-file", type=Path,
                        help="one GitHub token per line, mode 600; without it "
                             "the single GITHUB_TOKEN/GH_TOKEN is used")
    parser.add_argument("--skip-token-validation", action="store_true")
    parser.add_argument("--decisions", type=Path,
                        help="frozen gate decisions.jsonl; with --routes, only "
                             "pull requests on those routes are enriched")
    parser.add_argument("--routes",
                        help="comma-separated gate routes to select, e.g. "
                             "clean_quorum,both (needs --decisions)")
    parser.add_argument("--resume", action="store_true",
                        help="append to an existing output, skipping rows "
                             "already in it")
    parser.add_argument("--limit", type=int,
                        help="stop after this many enriched rows (smoke runs)")
    parser.add_argument("--progress-every", type=int, default=500)
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    collected_at = _parse_time(args.as_of, field="as_of") if args.as_of else _utc_now()
    config = EnrichmentConfig(
        horizon_days=args.horizon_days,
        max_callbacks=args.max_callbacks,
        max_body_chars=args.max_body_chars,
    )
    if (args.decisions is None) != (args.routes is None):
        raise SystemExit("--decisions and --routes go together")
    wanted: set[tuple[str, int]] | None = None
    if args.decisions is not None:
        sys.path.insert(0, str(PROJECT_ROOT))
        from scripts.pipeline.classifier_corpus import route_keys
        routes = {item.strip() for item in args.routes.split(",") if item.strip()}
        wanted = set(route_keys(args.decisions, routes))
        print(f"selected {len(wanted)} pull requests on routes {sorted(routes)}",
              file=sys.stderr)
    pool: TokenPool | None = None
    if args.token_file is not None:
        tokens = load_tokens(args.token_file)
        if not tokens:
            raise SystemExit("token file holds no tokens")
        pool = TokenPool(tokens)
        if not args.skip_token_validation:
            valid = await pool.validate()
            if valid == 0:
                raise SystemExit("no valid GitHub token in the pool")
            print(f"token pool: {valid}/{len(tokens)} valid", file=sys.stderr)
    async with GitHubIssueCallbackClient(
        api_base=args.api_base,
        concurrency=args.concurrency,
        max_pages=args.max_pages,
        token_pool=pool,
    ) as github:
        counts = await enrich_jsonl(
            input_path=args.input,
            output_path=args.output,
            github=github,
            collected_at=collected_at,
            config=config,
            concurrency=args.concurrency,
            replace_existing=args.replace_existing,
            wanted=wanted,
            resume=args.resume,
            limit=args.limit,
            progress_every=args.progress_every,
        )
    counts["collected_at"] = _iso_z(collected_at)
    print(json.dumps(counts, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_async_main(_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
