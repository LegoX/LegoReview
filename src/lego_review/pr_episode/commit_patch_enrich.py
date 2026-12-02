"""Resumable, source-bound GitHub commit file and patch collection.

The full accepted PR source is immutable and large.  This module therefore
stores normalized commit evidence in a SQLite sidecar keyed by ``repo+sha``
and keeps an exact source-row index for later fail-closed joins.  It never
rewrites the source JSONL and never persists credentials.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import random
import sqlite3
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from lego_review.pr_episode.commit_comment_enrich import load_tokens
from lego_review.pr_episode.github_enrich import ENRICHMENT_FIELD, GITHUB_FILE_API_LIMIT

DEFAULT_API_BASE = "https://api.github.com"
SIDECAR_SCHEMA_VERSION = "pr_commit_patch_sidecar"
CAMPAIGN_SCHEMA_VERSION = "pr_commit_patch_campaign"
CHECKPOINT_SCHEMA_VERSION = "pr_commit_patch_checkpoint"
TERMINAL_STATUSES = frozenset({"complete", "partial", "unavailable"})
RESULT_STATUSES = TERMINAL_STATUSES | {"incomplete"}


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_z(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_reset(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str) or not value:
        return None
    if value.isdigit():
        return float(value)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _valid_repo(value: Any) -> str:
    if not isinstance(value, str):
        raise SourceInventoryError("repo must be an owner/name string")
    repo = value.strip()
    if repo.count("/") != 1 or any(not item for item in repo.split("/", 1)):
        raise SourceInventoryError("repo must be an owner/name string")
    return repo


def _valid_number(value: Any) -> int:
    if isinstance(value, bool):
        raise SourceInventoryError("PR number must be a positive integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise SourceInventoryError("PR number must be a positive integer") from exc
    if number < 1:
        raise SourceInventoryError("PR number must be a positive integer")
    return number


def _valid_sha(value: Any) -> str:
    if not isinstance(value, str):
        raise SourceInventoryError("commit oid must be a 40-character hex SHA")
    sha = value.strip().lower()
    if len(sha) != 40 or any(char not in "0123456789abcdef" for char in sha):
        raise SourceInventoryError("commit oid must be a 40-character hex SHA")
    return sha


def _next_link(value: str | None) -> str | None:
    if not value:
        return None
    for item in value.split(","):
        segments = [segment.strip() for segment in item.split(";")]
        if not segments or not segments[0].startswith("<"):
            continue
        relations = {
            segment.removeprefix("rel=").strip('"')
            for segment in segments[1:]
            if segment.startswith("rel=")
        }
        if "next" in relations and segments[0].endswith(">"):
            return segments[0][1:-1]
    return None


@dataclass(frozen=True)
class SourcePRCommits:
    source_ordinal: int
    repo: str
    number: int
    source_row_sha256: str
    commit_shas: tuple[str, ...]

    @property
    def episode_id(self) -> str:
        return f"github:{self.repo.casefold()}:pull:{self.number}"


@dataclass(frozen=True)
class CommitTarget:
    repo: str
    sha: str
    first_source_ordinal: int

    @property
    def target_id(self) -> str:
        return f"github:{self.repo.casefold()}:commit:{self.sha}"


@dataclass(frozen=True)
class CommitSourceInventory:
    prs: tuple[SourcePRCommits, ...]
    tasks: tuple[CommitTarget, ...]
    source_path: str
    source_size_bytes: int
    source_sha256: str
    selected_rows: int
    full_file_scanned: bool
    commit_references: int

    def binding(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_size_bytes": self.source_size_bytes,
            "source_sha256": self.source_sha256,
            "selected_rows": self.selected_rows,
            "full_file_scanned": self.full_file_scanned,
            "commit_references": self.commit_references,
            "unique_repo_commits": len(self.tasks),
        }


class SourceInventoryError(ValueError):
    """The source or its handoff cannot be uniquely verified."""


def scan_commit_source(
    path: Path, *, max_prs: int | None = None
) -> CommitSourceInventory:
    """Scan source bytes once and build a compact, deduplicated commit index."""

    if max_prs is not None and max_prs < 1:
        raise ValueError("max_prs must be positive when supplied")
    if not path.is_file():
        raise FileNotFoundError(path)
    prs: list[SourcePRCommits] = []
    tasks: dict[tuple[str, str], CommitTarget] = {}
    seen_prs: set[tuple[str, int]] = set()
    source_hash = hashlib.sha256()
    commit_references = 0
    full_scan = True
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if max_prs is not None and len(prs) >= max_prs:
                full_scan = False
                break
            source_hash.update(raw_line)
            if not raw_line.strip():
                raise SourceInventoryError(f"blank JSONL line at {line_number}")
            try:
                row = json.loads(raw_line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise SourceInventoryError(
                    f"invalid JSON on source line {line_number}"
                ) from exc
            if not isinstance(row, Mapping):
                raise SourceInventoryError(
                    f"source line {line_number} must contain an object"
                )
            repo = _valid_repo(row.get("repo", row.get("repository")))
            number = _valid_number(row.get("number", row.get("pr_number")))
            pr_key = (repo.casefold(), number)
            if pr_key in seen_prs:
                raise SourceInventoryError(
                    f"duplicate PR identity on source line {line_number}: "
                    f"{repo}#{number}"
                )
            seen_prs.add(pr_key)
            raw_commits = row.get("commits") or []
            if not isinstance(raw_commits, list):
                raise SourceInventoryError(
                    f"commits must be a list on source line {line_number}"
                )
            commit_shas: list[str] = []
            for raw_commit in raw_commits:
                if not isinstance(raw_commit, Mapping):
                    raise SourceInventoryError(
                        f"malformed commit on source line {line_number}"
                    )
                sha = _valid_sha(raw_commit.get("oid", raw_commit.get("sha")))
                commit_shas.append(sha)
                commit_references += 1
                key = (repo.casefold(), sha)
                tasks.setdefault(
                    key,
                    CommitTarget(
                        repo=repo,
                        sha=sha,
                        first_source_ordinal=line_number,
                    ),
                )
            prs.append(
                SourcePRCommits(
                    source_ordinal=line_number,
                    repo=repo,
                    number=number,
                    source_row_sha256=hashlib.sha256(raw_line).hexdigest(),
                    commit_shas=tuple(commit_shas),
                )
            )
    return CommitSourceInventory(
        prs=tuple(prs),
        tasks=tuple(tasks.values()),
        source_path=str(path.resolve()),
        source_size_bytes=path.stat().st_size,
        source_sha256=source_hash.hexdigest(),
        selected_rows=len(prs),
        full_file_scanned=full_scan,
        commit_references=commit_references,
    )


def verify_handoff(inventory: CommitSourceInventory, handoff_path: Path) -> None:
    if not inventory.full_file_scanned:
        raise SourceInventoryError("a prefix canary cannot verify a full handoff")
    try:
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SourceInventoryError(f"cannot read handoff: {handoff_path}") from exc
    expected = (
        handoff.get("canonical_pr_episode_input")
        if isinstance(handoff, Mapping)
        else None
    )
    if not isinstance(expected, Mapping):
        raise SourceInventoryError("handoff has no canonical_pr_episode_input")
    checks = {
        "rows": (expected.get("rows"), inventory.selected_rows),
        "size_bytes": (expected.get("size_bytes"), inventory.source_size_bytes),
        "sha256": (expected.get("sha256"), inventory.source_sha256),
    }
    mismatches = [
        f"{name}: expected={wanted!r}, observed={observed!r}"
        for name, (wanted, observed) in checks.items()
        if wanted != observed
    ]
    if mismatches:
        raise SourceInventoryError("handoff mismatch: " + "; ".join(mismatches))


@dataclass
class _Credential:
    token: str
    token_id: str
    principal: str
    remaining: int = 5_000
    reset_at: float = field(default_factory=lambda: time.time() + 3600)
    available_at: float = 0.0
    in_flight: bool = False
    request_count: int = 0
    valid: bool = True


@dataclass(frozen=True)
class RESTResult:
    status_code: int
    body: Any
    headers: dict[str, str]
    receipt: dict[str, Any]


class GitHubRESTError(RuntimeError):
    def __init__(self, code: str, *, retryable: bool, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.retryable = retryable
        self.detail = detail


class GitHubRESTClient:
    """Multi-principal REST transport with primary/secondary-limit handling."""

    def __init__(
        self,
        tokens: Sequence[str],
        *,
        api_base: str = DEFAULT_API_BASE,
        concurrency: int = 15,
        requests_per_second: float = 15.0,
        max_retries: int = 5,
        reserve_requests: int = 25,
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        unique = list(dict.fromkeys(token.strip() for token in tokens if token.strip()))
        if not unique:
            raise ValueError("at least one GitHub token is required")
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if client is not None and transport is not None:
            raise ValueError("client and transport are mutually exclusive")
        self.api_base = api_base.rstrip("/")
        self._api_origin = self._origin(self.api_base)
        self.max_retries = max_retries
        self.reserve_requests = reserve_requests
        self._configured_concurrency = concurrency
        self._request_sem = asyncio.Semaphore(concurrency)
        self._pace_interval = 1.0 / requests_per_second
        self._pace_lock = asyncio.Lock()
        self._next_request_at = 0.0
        self._condition = asyncio.Condition()
        self._global_available_at = 0.0
        self._cursor = 0
        self._status_counts: Counter[int] = Counter()
        self._retry_counts: Counter[str] = Counter()
        self._credentials = [
            _Credential(
                token=token,
                token_id=hashlib.sha256(token.encode()).hexdigest()[:12],
                principal=f"unvalidated:{index}",
            )
            for index, token in enumerate(unique)
        ]
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            self._client = httpx.AsyncClient(
                headers={
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "User-Agent": "lego-review-pr-commit-patch-collector",
                },
                timeout=timeout_seconds,
                follow_redirects=True,
                transport=transport,
            )

    @staticmethod
    def _origin(value: str) -> tuple[str, str, int | None]:
        parsed = urlsplit(value)
        return parsed.scheme.lower(), (parsed.hostname or "").lower(), parsed.port

    async def __aenter__(self) -> GitHubRESTClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @property
    def principal_count(self) -> int:
        return sum(item.valid for item in self._credentials)

    async def validate(self, *, validation_concurrency: int = 8) -> dict[str, Any]:
        """Validate credentials and collapse tokens owned by one principal."""

        semaphore = asyncio.Semaphore(max(1, validation_concurrency))

        async def check(item: _Credential) -> tuple[_Credential, str | None]:
            try:
                async with semaphore:
                    response = await self._client.get(
                        f"{self.api_base}/user",
                        headers={"Authorization": f"Bearer {item.token}"},
                    )
            except httpx.HTTPError as exc:
                return item, f"network:{type(exc).__name__}"
            if response.status_code == 401:
                return item, "invalid_credential"
            if response.status_code != 200:
                return item, f"github_http_{response.status_code}"
            try:
                body = response.json()
            except (json.JSONDecodeError, ValueError):
                return item, "response_not_json"
            login = body.get("login") if isinstance(body, Mapping) else None
            if not isinstance(login, str) or not login:
                return item, "viewer_unavailable"
            item.principal = login.casefold()
            self._update_quota(item, response.headers)
            return item, None

        checked = await asyncio.gather(*(check(item) for item in self._credentials))
        failures: Counter[str] = Counter()
        by_principal: dict[str, _Credential] = {}
        duplicate_principals = 0
        for item, error in checked:
            if error is not None:
                failures[error] += 1
                continue
            prior = by_principal.get(item.principal)
            if prior is None or item.remaining > prior.remaining:
                if prior is not None:
                    duplicate_principals += 1
                by_principal[item.principal] = item
            else:
                duplicate_principals += 1
        if not by_principal:
            raise GitHubRESTError("no_valid_credentials", retryable=False)
        async with self._condition:
            self._credentials = list(by_principal.values())
            self._cursor = 0
            self._condition.notify_all()
        return {
            "tokens_supplied": len(checked),
            "valid_principals": len(by_principal),
            "duplicate_principal_tokens_ignored": duplicate_principals,
            "failures": dict(sorted(failures.items())),
        }

    async def _pace(self) -> None:
        async with self._pace_lock:
            now = time.monotonic()
            delay = max(0.0, self._next_request_at - now)
            if delay:
                await asyncio.sleep(delay)
            self._next_request_at = time.monotonic() + self._pace_interval

    async def _acquire(self) -> _Credential:
        while True:
            sleep_for = 0.05
            async with self._condition:
                now_wall = time.time()
                now_mono = time.monotonic()
                if self._global_available_at > now_mono:
                    sleep_for = self._global_available_at - now_mono
                else:
                    available: list[_Credential] = []
                    future: list[float] = []
                    for item in self._credentials:
                        if not item.valid or item.in_flight:
                            continue
                        if item.remaining <= self.reserve_requests:
                            if now_wall >= item.reset_at:
                                item.remaining = 5_000
                                item.reset_at = now_wall + 3600
                            else:
                                future.append(max(0.05, item.reset_at - now_wall))
                                continue
                        if item.available_at > now_mono:
                            future.append(item.available_at - now_mono)
                            continue
                        available.append(item)
                    if available:
                        selected = available[self._cursor % len(available)]
                        self._cursor += 1
                        selected.in_flight = True
                        selected.request_count += 1
                        break
                    if not any(item.valid for item in self._credentials):
                        raise GitHubRESTError("no_valid_credentials", retryable=False)
                    if future:
                        sleep_for = max(0.05, min(future))
            await asyncio.sleep(min(sleep_for, 60.0))
        await self._pace()
        return selected

    @staticmethod
    def _update_quota(item: _Credential, headers: Mapping[str, str]) -> None:
        remaining: Any = headers.get("x-ratelimit-remaining")
        if isinstance(remaining, str) and remaining.isdigit():
            item.remaining = int(remaining)
        reset = _parse_reset(headers.get("x-ratelimit-reset"))
        if reset is not None:
            item.reset_at = reset

    async def _release(
        self,
        item: _Credential,
        *,
        headers: Mapping[str, str] | None = None,
        invalidate: bool = False,
        credential_cooldown: float = 0.0,
        global_cooldown: float = 0.0,
    ) -> None:
        async with self._condition:
            if headers is not None:
                self._update_quota(item, headers)
            if invalidate:
                item.valid = False
            if credential_cooldown:
                item.available_at = max(
                    item.available_at, time.monotonic() + credential_cooldown
                )
            if global_cooldown:
                self._global_available_at = max(
                    self._global_available_at,
                    time.monotonic() + global_cooldown,
                )
            item.in_flight = False
            self._condition.notify_all()

    @staticmethod
    def _receipt(response: httpx.Response, item: _Credential) -> dict[str, Any]:
        return {
            "status_code": response.status_code,
            "github_request_id": response.headers.get("x-github-request-id"),
            "token_id": item.token_id,
            "redirect_count": len(response.history),
            "rate_limit": {
                "resource": response.headers.get("x-ratelimit-resource"),
                "limit": response.headers.get("x-ratelimit-limit"),
                "remaining": response.headers.get("x-ratelimit-remaining"),
                "reset": response.headers.get("x-ratelimit-reset"),
                "used": response.headers.get("x-ratelimit-used"),
                "retry_after": response.headers.get("retry-after"),
            },
        }

    async def get(
        self, path_or_url: str, *, params: Mapping[str, Any] | None = None
    ) -> RESTResult:
        url = (
            path_or_url
            if path_or_url.startswith(("http://", "https://"))
            else f"{self.api_base}/{path_or_url.lstrip('/')}"
        )
        if self._origin(url) != self._api_origin:
            raise GitHubRESTError("request_url_outside_api_origin", retryable=False)
        last_error: GitHubRESTError | None = None
        for attempt in range(self.max_retries + 1):
            item = await self._acquire()
            response: httpx.Response | None = None
            try:
                async with self._request_sem:
                    response = await self._client.get(
                        url,
                        params=dict(params) if params is not None else None,
                        headers={"Authorization": f"Bearer {item.token}"},
                    )
                self._status_counts[response.status_code] += 1
                if self._origin(str(response.url)) != self._api_origin:
                    await self._release(item, headers=response.headers)
                    raise GitHubRESTError(
                        "response_url_outside_api_origin", retryable=False
                    )
                if response.status_code == 401:
                    await self._release(item, headers=response.headers, invalidate=True)
                    self._retry_counts["invalid_credential"] += 1
                    last_error = GitHubRESTError("invalid_credential", retryable=True)
                    continue
                if response.status_code in {403, 429}:
                    remaining = response.headers.get("x-ratelimit-remaining")
                    retry_after = response.headers.get("retry-after")
                    body_text = response.text.lower()[:2_000]
                    if remaining == "0" and response.status_code == 403:
                        reset = (
                            _parse_reset(response.headers.get("x-ratelimit-reset"))
                            or time.time() + 60
                        )
                        cooldown = max(1.0, reset - time.time())
                        await self._release(
                            item,
                            headers=response.headers,
                            credential_cooldown=cooldown,
                        )
                        self._retry_counts["primary_rate_limited"] += 1
                        last_error = GitHubRESTError(
                            "primary_rate_limited", retryable=True
                        )
                        continue
                    if (
                        retry_after is not None
                        or response.status_code == 429
                        or "secondary rate limit" in body_text
                        or "abuse" in body_text
                    ):
                        try:
                            cooldown = max(1.0, float(retry_after or 60))
                        except ValueError:
                            cooldown = 60.0
                        await self._release(
                            item,
                            headers=response.headers,
                            credential_cooldown=cooldown,
                            global_cooldown=cooldown,
                        )
                        self._retry_counts["secondary_rate_limited"] += 1
                        last_error = GitHubRESTError(
                            "secondary_rate_limited", retryable=True
                        )
                        continue
                if response.status_code in {408, 500, 502, 503, 504}:
                    await self._release(item, headers=response.headers)
                    code = f"github_http_{response.status_code}"
                    self._retry_counts[code] += 1
                    last_error = GitHubRESTError(code, retryable=True)
                else:
                    try:
                        body = response.json()
                    except (json.JSONDecodeError, ValueError):
                        body = None
                    receipt = self._receipt(response, item)
                    await self._release(item, headers=response.headers)
                    return RESTResult(
                        status_code=response.status_code,
                        body=body,
                        headers={
                            "link": response.headers.get("link", ""),
                        },
                        receipt=receipt,
                    )
            except GitHubRESTError:
                raise
            except httpx.HTTPError as exc:
                await self._release(item)
                code = f"network_{type(exc).__name__}"
                self._retry_counts[code] += 1
                last_error = GitHubRESTError(code, retryable=True)
            if attempt < self.max_retries:
                await asyncio.sleep(random.uniform(0, min(2**attempt, 16)))
        assert last_error is not None
        raise last_error

    def stats(self) -> dict[str, Any]:
        return {
            "configured_concurrency": self._configured_concurrency,
            "valid_principals": self.principal_count,
            "status_counts": dict(sorted(self._status_counts.items())),
            "retry_counts": dict(sorted(self._retry_counts.items())),
            "credentials": [
                {
                    "token_id": item.token_id,
                    "valid": item.valid,
                    "remaining": item.remaining,
                    "request_count": item.request_count,
                }
                for item in self._credentials
            ],
        }


class CommitPatchFetcher:
    """Fetch one immutable commit's paginated files and bounded patch text."""

    def __init__(
        self,
        github: GitHubRESTClient,
        *,
        captured_at: datetime,
        per_page: int = 100,
        max_pages: int = 30,
    ) -> None:
        if per_page < 1 or per_page > 100:
            raise ValueError("per_page must be in [1, 100]")
        if max_pages < 1 or max_pages > 30:
            raise ValueError("max_pages must be in [1, 30]")
        self.github = github
        self.captured_at = captured_at
        self.per_page = per_page
        self.max_pages = max_pages

    @property
    def contract(self) -> dict[str, Any]:
        return {
            "schema_version": "github_commit_detail_query",
            "endpoint": "GET /repos/{owner}/{repo}/commits/{sha}",
            "per_page": self.per_page,
            "max_pages": self.max_pages,
            "github_documented_file_limit": GITHUB_FILE_API_LIMIT,
            "includes_check_runs": False,
        }

    @staticmethod
    def _actor_login(value: Any) -> str | None:
        return (
            str(value.get("login"))
            if isinstance(value, Mapping) and value.get("login")
            else None
        )

    @staticmethod
    def _git_actor(value: Any) -> dict[str, Any] | None:
        if not isinstance(value, Mapping):
            return None
        return {
            "name": value.get("name"),
            "email": value.get("email"),
            "date": value.get("date"),
        }

    @staticmethod
    def _file(value: Mapping[str, Any]) -> dict[str, Any]:
        patch = value.get("patch")
        return {
            "path": str(value["filename"]),
            "previous_path": (
                str(value["previous_filename"])
                if value.get("previous_filename")
                else None
            ),
            "status": value.get("status"),
            "additions": value.get("additions"),
            "deletions": value.get("deletions"),
            "changes": value.get("changes"),
            "patch": patch if isinstance(patch, str) else None,
            "patch_available": isinstance(patch, str),
        }

    def _base(self, task: CommitTarget) -> dict[str, Any]:
        return {
            "schema_version": SIDECAR_SCHEMA_VERSION,
            "target_id": task.target_id,
            "repo": task.repo,
            "sha": task.sha,
            "first_source_ordinal": task.first_source_ordinal,
            "captured_at": _iso_z(self.captured_at),
        }

    def incomplete_from_error(
        self, task: CommitTarget, error: BaseException
    ) -> dict[str, Any]:
        code = (
            error.code if isinstance(error, GitHubRESTError) else type(error).__name__
        )
        return {
            **self._base(task),
            "status": "incomplete",
            "parents": [],
            "stats": {},
            "commit": {},
            "files": [],
            "completeness": {
                "overall": "unavailable",
                "commit_metadata": "unavailable",
                "parents": "unavailable",
                "file_list": "unavailable",
                "patches": "unavailable",
                "pagination_complete": False,
                "pages_fetched": 0,
                "observed_file_count": 0,
                "missing_patch_count": 0,
                "possibly_truncated_at_github_limit": False,
                "errors": [str(code)],
            },
            "request_receipts": [],
        }

    async def fetch(self, task: CommitTarget) -> dict[str, Any]:
        url: str | None = f"{self.github.api_base}/repos/{task.repo}/commits/{task.sha}"
        params: Mapping[str, Any] | None = {
            "per_page": self.per_page,
            "page": 1,
        }
        receipts: list[dict[str, Any]] = []
        files: list[dict[str, Any]] = []
        seen_files: set[tuple[str, str]] = set()
        parents: list[str] = []
        stats: dict[str, Any] = {}
        commit_metadata: dict[str, Any] = {}
        errors: list[str] = []
        pagination_complete = False
        successful_pages = 0

        while url is not None and successful_pages < self.max_pages:
            result = await self.github.get(url, params=params)
            params = None
            receipt = {**result.receipt, "page": successful_pages + 1}
            receipts.append(receipt)
            if result.status_code != 200:
                errors.append(f"github_http_{result.status_code}")
                break
            successful_pages += 1
            body = result.body
            if not isinstance(body, Mapping):
                errors.append("invalid_commit_response:not_an_object")
                break
            response_sha = body.get("sha")
            if not isinstance(response_sha, str) or response_sha.lower() != task.sha:
                errors.append("invalid_commit_response:sha_mismatch")
                break
            if successful_pages == 1:
                raw_commit = body.get("commit")
                raw_commit = raw_commit if isinstance(raw_commit, Mapping) else {}
                parents = [
                    str(parent["sha"]).lower()
                    for parent in body.get("parents") or []
                    if isinstance(parent, Mapping) and parent.get("sha")
                ]
                if isinstance(body.get("stats"), Mapping):
                    stats = {
                        name: body["stats"].get(name)
                        for name in ("additions", "deletions", "total")
                    }
                tree = raw_commit.get("tree")
                commit_metadata = {
                    "message": raw_commit.get("message"),
                    "author": self._git_actor(raw_commit.get("author")),
                    "committer": self._git_actor(raw_commit.get("committer")),
                    "author_login": self._actor_login(body.get("author")),
                    "committer_login": self._actor_login(body.get("committer")),
                    "tree_sha": (
                        str(tree.get("sha"))
                        if isinstance(tree, Mapping) and tree.get("sha")
                        else None
                    ),
                    "comment_count": raw_commit.get("comment_count"),
                }
            raw_files = body.get("files")
            if not isinstance(raw_files, list):
                errors.append("invalid_commit_response:files_not_a_list")
                break
            for raw_file in raw_files:
                if not isinstance(raw_file, Mapping) or not raw_file.get("filename"):
                    errors.append("invalid_commit_response:malformed_file")
                    continue
                normalized = self._file(raw_file)
                key = (
                    str(normalized["path"]),
                    str(normalized.get("previous_path") or ""),
                )
                if key in seen_files:
                    continue
                seen_files.add(key)
                files.append(normalized)
            next_url = _next_link(result.headers.get("link"))
            if next_url is None:
                pagination_complete = True
                url = None
            elif self.github._origin(urljoin(url, next_url)) != self.github._api_origin:
                errors.append("pagination_url_outside_api_origin")
                url = None
            else:
                url = urljoin(url, next_url)

        if url is not None and successful_pages >= self.max_pages:
            errors.append(f"pagination_page_limit:{self.max_pages}")

        any_success = successful_pages > 0
        at_file_limit = len(files) >= GITHUB_FILE_API_LIMIT
        if pagination_complete and not at_file_limit and not errors:
            file_status = "complete"
        elif any_success and files:
            file_status = "possibly_truncated" if at_file_limit else "partial"
        else:
            file_status = "unavailable"
        missing_patch_count = sum(not item["patch_available"] for item in files)
        if file_status == "complete" and missing_patch_count == 0:
            patch_status = "complete"
        elif any(item["patch_available"] for item in files):
            patch_status = "partial"
        elif file_status == "complete" and not files:
            patch_status = "complete"
        else:
            patch_status = "unavailable"
        metadata_status = "complete" if any_success else "unavailable"
        if metadata_status == file_status == patch_status == "complete":
            overall = "complete"
        elif any_success:
            overall = "partial"
        else:
            overall = "unavailable"
        status = overall
        return {
            **self._base(task),
            "status": status,
            "parents": parents,
            "stats": stats,
            "commit": commit_metadata,
            "files": files,
            "completeness": {
                "overall": overall,
                "commit_metadata": metadata_status,
                "parents": metadata_status,
                "file_list": file_status,
                "patches": patch_status,
                "pagination_complete": pagination_complete,
                "pages_fetched": successful_pages,
                "observed_file_count": len(files),
                "missing_patch_count": missing_patch_count,
                "possibly_truncated_at_github_limit": at_file_limit,
                "errors": list(dict.fromkeys(errors)),
            },
            "request_receipts": receipts,
        }


class CommitPatchCheckpoint:
    """Durable result-as-checkpoint store and exact PR source index."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("PRAGMA temp_store=MEMORY")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata(
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS source_prs(
                episode_id TEXT PRIMARY KEY,
                repo TEXT NOT NULL,
                pr_number INTEGER NOT NULL,
                source_ordinal INTEGER NOT NULL UNIQUE,
                source_row_sha256 TEXT NOT NULL,
                commit_shas_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS results(
                target_id TEXT PRIMARY KEY,
                repo TEXT NOT NULL,
                sha TEXT NOT NULL,
                first_source_ordinal INTEGER NOT NULL,
                status TEXT NOT NULL,
                terminal INTEGER NOT NULL,
                attempt_count INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(repo, sha)
            );
            CREATE INDEX IF NOT EXISTS results_status_idx ON results(status);
            """
        )
        self._db.commit()

    def __enter__(self) -> CommitPatchCheckpoint:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def bind_campaign(self, campaign: Mapping[str, Any]) -> None:
        value = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            **dict(campaign),
        }
        encoded = _canonical_json(value)
        prior = self._db.execute(
            "SELECT value_json FROM metadata WHERE key='campaign'"
        ).fetchone()
        if prior is not None:
            if str(prior["value_json"]) != encoded:
                raise SourceInventoryError(
                    "checkpoint belongs to a different source/query campaign"
                )
            return
        self._db.execute(
            "INSERT INTO metadata(key,value_json) VALUES('campaign',?)", (encoded,)
        )
        self._db.commit()

    def campaign(self) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT value_json FROM metadata WHERE key='campaign'"
        ).fetchone()
        return json.loads(row["value_json"]) if row is not None else None

    def bind_source_index(self, prs: Sequence[SourcePRCommits]) -> None:
        existing = int(
            self._db.execute("SELECT COUNT(*) FROM source_prs").fetchone()[0]
        )
        if existing:
            if existing != len(prs):
                raise SourceInventoryError(
                    f"source index count changed: {existing} != {len(prs)}"
                )
            return
        rows = [
            (
                item.episode_id,
                item.repo,
                item.number,
                item.source_ordinal,
                item.source_row_sha256,
                _canonical_json(item.commit_shas),
            )
            for item in prs
        ]
        with self._db:
            self._db.executemany(
                """
                INSERT INTO source_prs(
                  episode_id,repo,pr_number,source_ordinal,source_row_sha256,
                  commit_shas_json
                ) VALUES(?,?,?,?,?,?)
                """,
                rows,
            )

    def terminal_target_ids(self) -> set[str]:
        return {
            str(row["target_id"])
            for row in self._db.execute(
                "SELECT target_id FROM results WHERE terminal=1"
            )
        }

    def put_many(self, payloads: Iterable[Mapping[str, Any]]) -> int:
        now = _iso_z(_utc_now())
        rows: list[tuple[Any, ...]] = []
        for payload_value in payloads:
            payload = dict(payload_value)
            status = payload.get("status")
            if status not in RESULT_STATUSES:
                raise ValueError(f"invalid commit patch status: {status!r}")
            encoded = _canonical_json(payload)
            rows.append(
                (
                    payload["target_id"],
                    payload["repo"],
                    payload["sha"],
                    payload["first_source_ordinal"],
                    status,
                    int(status in TERMINAL_STATUSES),
                    encoded,
                    hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
                    now,
                )
            )
        if not rows:
            return 0
        with self._db:
            for row in rows:
                existing = self._db.execute(
                    """
                    SELECT repo,sha,first_source_ordinal,attempt_count
                    FROM results WHERE target_id=?
                    """,
                    (row[0],),
                ).fetchone()
                if existing is not None and (
                    str(existing["repo"]).casefold() != str(row[1]).casefold()
                    or str(existing["sha"]) != row[2]
                    or int(existing["first_source_ordinal"]) != row[3]
                ):
                    raise SourceInventoryError(
                        f"source binding changed for checkpoint row {row[0]}"
                    )
                attempt_count = (
                    int(existing["attempt_count"]) + 1 if existing is not None else 1
                )
                self._db.execute(
                    """
                    INSERT INTO results(
                      target_id,repo,sha,first_source_ordinal,status,terminal,
                      attempt_count,payload_json,payload_sha256,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(target_id) DO UPDATE SET
                      status=excluded.status,
                      terminal=excluded.terminal,
                      attempt_count=excluded.attempt_count,
                      payload_json=excluded.payload_json,
                      payload_sha256=excluded.payload_sha256,
                      updated_at=excluded.updated_at
                    """,
                    (*row[:6], attempt_count, *row[6:]),
                )
        return len(rows)

    def counts(self) -> dict[str, int]:
        counts = {
            str(row["status"]): int(row["n"])
            for row in self._db.execute(
                "SELECT status,COUNT(*) AS n FROM results GROUP BY status"
            )
        }
        counts["total"] = sum(counts.values())
        return counts

    @staticmethod
    def _verified_payload(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        encoded = str(row["payload_json"])
        if hashlib.sha256(encoded.encode("utf-8")).hexdigest() != row["payload_sha256"]:
            raise RuntimeError("checkpoint payload hash mismatch")
        payload = json.loads(encoded)
        if not isinstance(payload, dict):
            raise RuntimeError("checkpoint payload is not an object")
        return payload

    def get_commit(self, repo: str, sha: str) -> dict[str, Any] | None:
        return self._verified_payload(
            self._db.execute(
                """
                SELECT payload_json,payload_sha256 FROM results
                WHERE target_id=?
                """,
                (f"github:{repo.casefold()}:commit:{sha.lower()}",),
            ).fetchone()
        )

    def get_pr_binding(self, repo: str, number: int) -> dict[str, Any] | None:
        row = self._db.execute(
            """
            SELECT * FROM source_prs WHERE episode_id=?
            """,
            (f"github:{repo.casefold()}:pull:{number}",),
        ).fetchone()
        if row is None:
            return None
        return {
            "repo": row["repo"],
            "pr_number": int(row["pr_number"]),
            "source_ordinal": int(row["source_ordinal"]),
            "source_row_sha256": row["source_row_sha256"],
            "commit_shas": json.loads(row["commit_shas_json"]),
        }

    def export_jsonl(self, output_path: Path) -> dict[str, Any]:
        """Atomically export normalized commits in stable target-ID order."""

        output_path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        )
        temporary = Path(handle.name)
        output_hash = hashlib.sha256()
        count = 0
        try:
            for row in self._db.execute(
                """
                SELECT payload_json,payload_sha256 FROM results ORDER BY target_id
                """
            ):
                encoded = str(row["payload_json"]).encode("utf-8")
                if hashlib.sha256(encoded).hexdigest() != row["payload_sha256"]:
                    raise RuntimeError("checkpoint payload hash mismatch")
                line = encoded + b"\n"
                handle.write(line)
                output_hash.update(line)
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, output_path)
            directory_fd = os.open(output_path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
        return {
            "path": str(output_path.resolve()),
            "rows": count,
            "size_bytes": output_path.stat().st_size,
            "sha256": output_hash.hexdigest(),
            "status_counts": self.counts(),
        }


def attach_commit_patch_checkpoint(
    pr: Mapping[str, Any], checkpoint: CommitPatchCheckpoint
) -> dict[str, Any]:
    """Attach source-bound commit evidence without changing the source object."""

    repo = _valid_repo(pr.get("repo", pr.get("repository")))
    number = _valid_number(pr.get("number", pr.get("pr_number")))
    binding = checkpoint.get_pr_binding(repo, number)
    if binding is None:
        raise SourceInventoryError(f"PR is absent from commit sidecar: {repo}#{number}")
    source_sha = pr.get("_source_sha256")
    if source_sha is not None and source_sha != binding["source_row_sha256"]:
        raise SourceInventoryError("commit sidecar source row hash mismatch")
    raw_commits = pr.get("commits") or []
    shas = [
        _valid_sha(item.get("oid", item.get("sha")))
        for item in raw_commits
        if isinstance(item, Mapping)
    ]
    if shas != binding["commit_shas"]:
        raise SourceInventoryError("commit sidecar PR commit list mismatch")
    commits: dict[str, Any] = {}
    for sha in shas:
        record = checkpoint.get_commit(repo, sha)
        if record is None:
            raise SourceInventoryError(f"commit sidecar result missing: {repo}@{sha}")
        if record.get("schema_version") != SIDECAR_SCHEMA_VERSION:
            raise SourceInventoryError("commit sidecar schema mismatch")
        commits[sha] = {
            "parents": copy.deepcopy(record.get("parents") or []),
            "stats": copy.deepcopy(record.get("stats") or {}),
            "files": copy.deepcopy(record.get("files") or []),
            "commit": copy.deepcopy(record.get("commit") or {}),
            "completeness": copy.deepcopy(record.get("completeness") or {}),
            "request_pages": copy.deepcopy(record.get("request_receipts") or []),
        }
    enriched = copy.deepcopy(dict(pr))
    prior = enriched.get(ENRICHMENT_FIELD)
    namespace = copy.deepcopy(dict(prior)) if isinstance(prior, Mapping) else {}
    prior_commits = namespace.get("commits")
    merged_commits = (
        copy.deepcopy(dict(prior_commits)) if isinstance(prior_commits, Mapping) else {}
    )
    merged_commits.update(commits)
    namespace.update(
        {
            "schema_version": "github_evidence_enrichment",
            "repo": repo,
            "pr_number": number,
            "commits": merged_commits,
            "commit_patch_source": {
                "schema_version": SIDECAR_SCHEMA_VERSION,
                "source_ordinal": binding["source_ordinal"],
                "source_pr_sha256": binding["source_row_sha256"],
            },
        }
    )
    enriched[ENRICHMENT_FIELD] = namespace
    return enriched


__all__ = [
    "CAMPAIGN_SCHEMA_VERSION",
    "CHECKPOINT_SCHEMA_VERSION",
    "CommitPatchCheckpoint",
    "CommitPatchFetcher",
    "CommitSourceInventory",
    "CommitTarget",
    "DEFAULT_API_BASE",
    "GitHubRESTClient",
    "GitHubRESTError",
    "GITHUB_FILE_API_LIMIT",
    "RESULT_STATUSES",
    "RESTResult",
    "SIDECAR_SCHEMA_VERSION",
    "SourceInventoryError",
    "SourcePRCommits",
    "TERMINAL_STATUSES",
    "attach_commit_patch_checkpoint",
    "canonical_sha256",
    "load_tokens",
    "scan_commit_source",
    "verify_handoff",
]
