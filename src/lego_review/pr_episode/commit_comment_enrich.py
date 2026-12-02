"""PR-scoped GitHub commit-comment collection.

GitHub commit comments are repository objects, but the pull-request timeline
exposes the authoritative ``PullRequestCommitCommentThread`` association.  The
collector in this module deliberately uses that connection instead of walking
the (potentially truncated) commit inventory saved by historical miners.

The public helpers are intentionally small:

* :func:`scan_pr_source` binds a JSONL input to exact row hashes.
* :class:`GitHubGraphQLClient` provides conservative multi-token scheduling.
* :class:`CommitCommentFetcher` exhausts both timeline and nested-comment
  pagination and returns one strict sidecar payload per PR.
* :class:`CommitCommentCheckpoint` durably stores/replaces those payloads and
  can export them in original source order.

No credential, authorization header, or raw GraphQL error payload is ever
persisted in a sidecar result.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import sqlite3
import stat
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

SIDECAR_FIELD = "_crv2_commit_comment_threads"
SIDECAR_SCHEMA_VERSION = "pr_commit_comment_sidecar"
QUERY_CONTRACT_VERSION = "github_pr_commit_comment_threads.graphql"
DEFAULT_API_BASE = "https://api.github.com"
DEFAULT_TIMELINE_PAGE_SIZE = 10
DEFAULT_COMMENT_PAGE_SIZE = 100
RESULT_STATUSES = frozenset({"complete", "unavailable", "incomplete"})
TERMINAL_STATUSES = frozenset({"complete", "unavailable"})
_COMMIT_OID_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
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
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


@dataclass(frozen=True)
class SourcePR:
    """One PR identity bound to its exact source JSONL row."""

    source_ordinal: int
    repo: str
    number: int
    source_row_sha256: str

    @property
    def episode_id(self) -> str:
        return f"github:{self.repo}:pull:{self.number}"


@dataclass(frozen=True)
class SourceInventory:
    tasks: tuple[SourcePR, ...]
    source_path: str
    source_size_bytes: int
    source_sha256: str
    selected_rows: int
    full_file_scanned: bool

    def binding(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_size_bytes": self.source_size_bytes,
            "source_sha256": self.source_sha256,
            "selected_rows": self.selected_rows,
            "full_file_scanned": self.full_file_scanned,
        }


class SourceInventoryError(ValueError):
    """The frozen input cannot be parsed or uniquely identified."""


def _valid_repo(value: Any) -> str:
    if not isinstance(value, str):
        raise SourceInventoryError("repo must be an owner/name string")
    repo = value.strip()
    if repo.count("/") != 1 or any(not part for part in repo.split("/", 1)):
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


def scan_pr_source(path: Path, *, max_prs: int | None = None) -> SourceInventory:
    """Read a JSONL source once and retain only compact PR task identities.

    ``source_sha256`` covers every byte that was inspected.  For production
    (``max_prs is None``), that is the complete file.  A bounded canary is
    explicitly marked as a prefix and must use a separate checkpoint.
    """

    if max_prs is not None and max_prs < 1:
        raise ValueError("max_prs must be positive when supplied")
    if not path.is_file():
        raise FileNotFoundError(path)
    tasks: list[SourcePR] = []
    seen: set[tuple[str, int]] = set()
    hasher = hashlib.sha256()
    full_scan = True
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if max_prs is not None and len(tasks) >= max_prs:
                full_scan = False
                break
            hasher.update(raw_line)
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
            identity = (repo.casefold(), number)
            if identity in seen:
                raise SourceInventoryError(
                    f"duplicate PR identity on source line {line_number}: "
                    f"{repo}#{number}"
                )
            seen.add(identity)
            tasks.append(
                SourcePR(
                    source_ordinal=line_number,
                    repo=repo,
                    number=number,
                    source_row_sha256=hashlib.sha256(raw_line).hexdigest(),
                )
            )
    return SourceInventory(
        tasks=tuple(tasks),
        source_path=str(path.resolve()),
        source_size_bytes=path.stat().st_size,
        source_sha256=hasher.hexdigest(),
        selected_rows=len(tasks),
        full_file_scanned=full_scan,
    )


def verify_handoff(inventory: SourceInventory, handoff_path: Path) -> None:
    """Check a full source scan against the supplied handoff."""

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


def load_tokens(path: Path | None = None) -> list[str]:
    """Load unique tokens without ever returning them in diagnostics."""

    values: list[str] = []
    if path is not None:
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            raise PermissionError(
                f"token file must not be group/world accessible: {path} "
                f"(mode {mode:04o}; run chmod 600)"
            )
        for line in path.read_text(encoding="utf-8").splitlines():
            token = line.strip()
            if token and not token.startswith("#"):
                values.append(token)
    else:
        for name in ("GITHUB_TOKEN", "GH_TOKEN"):
            token = os.environ.get(name, "").strip()
            if token:
                values.append(token)
    unique = list(dict.fromkeys(values))
    if not unique:
        source = str(path) if path is not None else "GITHUB_TOKEN/GH_TOKEN"
        raise ValueError(f"no GitHub token found in {source}")
    return unique


@dataclass
class _Credential:
    token: str
    token_id: str
    principal: str
    remaining: int = 5_000
    reset_at: float = field(default_factory=lambda: time.time() + 3600)
    available_at: float = 0.0
    in_flight: bool = False
    valid: bool = True
    request_count: int = 0


@dataclass(frozen=True)
class GraphQLResult:
    data: dict[str, Any]
    receipt: dict[str, Any]


class GitHubRequestError(RuntimeError):
    def __init__(self, code: str, *, retryable: bool, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.retryable = retryable
        self.detail = detail


class GraphQLContractError(GitHubRequestError):
    """The static query is invalid for the target GitHub schema."""


class GitHubGraphQLClient:
    """Strict GraphQL transport with conservative principal-aware scheduling."""

    VALIDATION_QUERY = """
    query CommitCommentCollectorCredentialCheck {
      viewer { login }
      rateLimit { cost limit remaining resetAt }
    }
    """

    def __init__(
        self,
        tokens: Sequence[str],
        *,
        api_base: str = DEFAULT_API_BASE,
        concurrency: int = 32,
        requests_per_second: float = 10.0,
        max_retries: int = 5,
        reserve_points: int = 50,
        timeout_seconds: float = 45.0,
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
        if reserve_points < 0:
            raise ValueError("reserve_points cannot be negative")
        if client is not None and transport is not None:
            raise ValueError("client and transport are mutually exclusive")
        self.graphql_url = f"{api_base.rstrip('/')}/graphql"
        self.max_retries = max_retries
        self.reserve_points = reserve_points
        self._configured_concurrency = concurrency
        self._request_sem = asyncio.Semaphore(concurrency)
        self._pace_interval = 1.0 / requests_per_second
        self._pace_lock = asyncio.Lock()
        self._next_request_at = 0.0
        self._condition = asyncio.Condition()
        self._global_available_at = 0.0
        self._cursor = 0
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
                    "User-Agent": "lego-review-pr-commit-comment-collector",
                },
                timeout=timeout_seconds,
                follow_redirects=False,
                transport=transport,
            )

    async def __aenter__(self) -> GitHubGraphQLClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @property
    def principal_count(self) -> int:
        return sum(item.valid for item in self._credentials)

    def stats(self) -> dict[str, Any]:
        return {
            "configured_concurrency": self._configured_concurrency,
            "valid_principals": self.principal_count,
            "credentials": [
                {
                    "token_id": item.token_id,
                    "principal": item.principal,
                    "valid": item.valid,
                    "remaining": item.remaining,
                    "request_count": item.request_count,
                }
                for item in self._credentials
            ],
        }

    async def validate(self, *, validation_concurrency: int = 8) -> dict[str, Any]:
        """Validate tokens and collapse PATs belonging to the same viewer."""

        semaphore = asyncio.Semaphore(max(1, validation_concurrency))

        async def check(item: _Credential) -> tuple[_Credential, str | None]:
            try:
                async with semaphore:
                    response = await self._client.post(
                        self.graphql_url,
                        headers={"Authorization": f"Bearer {item.token}"},
                        json={"query": self.VALIDATION_QUERY, "variables": {}},
                    )
            except httpx.HTTPError as exc:
                return item, f"network:{type(exc).__name__}"
            if response.status_code == 401:
                return item, "invalid_credential"
            if response.status_code != 200:
                return item, f"github_http_{response.status_code}"
            try:
                envelope = response.json()
            except (json.JSONDecodeError, ValueError):
                return item, "response_not_json"
            if not isinstance(envelope, Mapping) or envelope.get("errors"):
                return item, "graphql_validation_error"
            data = envelope.get("data")
            viewer = data.get("viewer") if isinstance(data, Mapping) else None
            login = viewer.get("login") if isinstance(viewer, Mapping) else None
            if not isinstance(login, str) or not login:
                return item, "viewer_unavailable"
            item.principal = login.casefold()
            self._update_quota(item, response.headers, data)
            return item, None

        checked = await asyncio.gather(*(check(item) for item in self._credentials))
        valid: list[_Credential] = []
        failures: dict[str, int] = defaultdict(int)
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
        valid.extend(by_principal.values())
        if not valid:
            raise GitHubRequestError(
                "no_valid_credentials",
                retryable=False,
                detail=_canonical_json(dict(failures)),
            )
        async with self._condition:
            self._credentials = valid
            self._cursor = 0
            self._condition.notify_all()
        return {
            "tokens_supplied": len(checked),
            "valid_principals": len(valid),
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
                        if item.remaining <= self.reserve_points:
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
                        raise GitHubRequestError(
                            "no_valid_credentials", retryable=False
                        )
                    if future:
                        sleep_for = max(0.05, min(future))
            await asyncio.sleep(min(sleep_for, 60.0))
        await self._pace()
        return selected

    async def _release(
        self,
        item: _Credential,
        *,
        headers: Mapping[str, str] | None = None,
        data: Mapping[str, Any] | None = None,
        invalidate: bool = False,
        credential_cooldown: float = 0.0,
        global_cooldown: float = 0.0,
    ) -> None:
        async with self._condition:
            if headers is not None:
                self._update_quota(item, headers, data)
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
    def _update_quota(
        item: _Credential,
        headers: Mapping[str, str],
        data: Mapping[str, Any] | None,
    ) -> None:
        remaining: Any = headers.get("x-ratelimit-remaining")
        reset: Any = headers.get("x-ratelimit-reset")
        rate = data.get("rateLimit") if isinstance(data, Mapping) else None
        if isinstance(rate, Mapping):
            remaining = rate.get("remaining", remaining)
            reset = rate.get("resetAt", reset)
        if isinstance(remaining, str) and remaining.isdigit():
            remaining = int(remaining)
        if isinstance(remaining, int) and not isinstance(remaining, bool):
            # Only one request per principal may be in flight, so an older
            # response can never overwrite a newer quota observation.
            item.remaining = remaining
        parsed_reset = _parse_reset(reset)
        if parsed_reset is not None:
            item.reset_at = parsed_reset

    @staticmethod
    def _safe_receipt(
        response: httpx.Response,
        *,
        data: Mapping[str, Any] | None,
        token_id: str,
    ) -> dict[str, Any]:
        rate = data.get("rateLimit") if isinstance(data, Mapping) else None
        return {
            "status_code": response.status_code,
            "github_request_id": response.headers.get("x-github-request-id"),
            "token_id": token_id,
            "rate_limit": {
                "resource": response.headers.get("x-ratelimit-resource"),
                "remaining": response.headers.get("x-ratelimit-remaining"),
                "reset": response.headers.get("x-ratelimit-reset"),
                "retry_after": response.headers.get("retry-after"),
                "graphql_cost": rate.get("cost")
                if isinstance(rate, Mapping)
                else None,
            },
        }

    @staticmethod
    def _graphql_error_code(errors: Any) -> tuple[str, str]:
        if not isinstance(errors, list) or not errors:
            return "graphql_error", ""
        codes: list[str] = []
        messages: list[str] = []
        for error in errors[:8]:
            if not isinstance(error, Mapping):
                continue
            error_type = error.get("type")
            extensions = error.get("extensions")
            extension_type = (
                extensions.get("type") if isinstance(extensions, Mapping) else None
            )
            if error_type or extension_type:
                codes.append(str(error_type or extension_type))
            message = error.get("message")
            if isinstance(message, str):
                messages.append(message.replace("\n", " ")[:240])
        text = " | ".join(messages)
        lowered = (" ".join(codes) + " " + text).lower()
        if "rate limit" in lowered or "rate_limited" in lowered:
            return "graphql_rate_limited", text
        if any(
            marker in lowered
            for marker in (
                "undefinedfield",
                "undefined field",
                "validation",
                "variablemismatch",
            )
        ):
            return "graphql_contract_error", text
        return "graphql_error", text

    async def request(self, query: str, variables: Mapping[str, Any]) -> GraphQLResult:
        """Execute one all-or-nothing query; GraphQL partial data is rejected."""

        last_error: GitHubRequestError | None = None
        for attempt in range(self.max_retries + 1):
            item = await self._acquire()
            response: httpx.Response | None = None
            data: Mapping[str, Any] | None = None
            try:
                async with self._request_sem:
                    response = await self._client.post(
                        self.graphql_url,
                        headers={"Authorization": f"Bearer {item.token}"},
                        json={"query": query, "variables": dict(variables)},
                    )
                try:
                    envelope = response.json()
                except (json.JSONDecodeError, ValueError):
                    envelope = None
                if isinstance(envelope, Mapping):
                    candidate = envelope.get("data")
                    data = candidate if isinstance(candidate, Mapping) else None

                if response.status_code == 401:
                    await self._release(
                        item, headers=response.headers, data=data, invalidate=True
                    )
                    last_error = GitHubRequestError(
                        "invalid_credential", retryable=True
                    )
                    continue
                if response.status_code in {403, 429}:
                    remaining = response.headers.get("x-ratelimit-remaining")
                    retry_after = response.headers.get("retry-after")
                    body_text = response.text.lower()[:2_000]
                    if remaining == "0" and response.status_code == 403:
                        reset = _parse_reset(
                            response.headers.get("x-ratelimit-reset")
                        ) or time.time() + 60
                        cooldown = max(1.0, reset - time.time())
                        await self._release(
                            item,
                            headers=response.headers,
                            data=data,
                            credential_cooldown=cooldown,
                        )
                        last_error = GitHubRequestError(
                            "primary_rate_limited", retryable=True
                        )
                    elif (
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
                            data=data,
                            credential_cooldown=cooldown,
                            global_cooldown=cooldown,
                        )
                        last_error = GitHubRequestError(
                            "secondary_rate_limited", retryable=True
                        )
                    else:
                        await self._release(
                            item, headers=response.headers, data=data
                        )
                        raise GitHubRequestError(
                            "github_forbidden", retryable=False
                        )
                    continue
                if response.status_code in {408, 502, 503, 504}:
                    await self._release(item, headers=response.headers, data=data)
                    last_error = GitHubRequestError(
                        f"github_http_{response.status_code}", retryable=True
                    )
                elif response.status_code != 200:
                    await self._release(item, headers=response.headers, data=data)
                    raise GitHubRequestError(
                        f"github_http_{response.status_code}", retryable=False
                    )
                elif not isinstance(envelope, Mapping):
                    await self._release(item, headers=response.headers, data=data)
                    last_error = GitHubRequestError(
                        "github_response_not_object", retryable=True
                    )
                elif envelope.get("errors"):
                    code, detail = self._graphql_error_code(envelope.get("errors"))
                    if code == "graphql_rate_limited":
                        await self._release(
                            item,
                            headers=response.headers,
                            data=data,
                            credential_cooldown=60,
                            global_cooldown=60,
                        )
                        last_error = GitHubRequestError(
                            code, retryable=True, detail=detail
                        )
                    elif code == "graphql_contract_error":
                        await self._release(
                            item, headers=response.headers, data=data
                        )
                        raise GraphQLContractError(
                            code, retryable=False, detail=detail
                        )
                    else:
                        await self._release(
                            item, headers=response.headers, data=data
                        )
                        raise GitHubRequestError(
                            code, retryable=False, detail=detail
                        )
                elif data is None:
                    await self._release(item, headers=response.headers, data=data)
                    last_error = GitHubRequestError(
                        "graphql_data_unavailable", retryable=True
                    )
                else:
                    receipt = self._safe_receipt(
                        response, data=data, token_id=item.token_id
                    )
                    await self._release(item, headers=response.headers, data=data)
                    return GraphQLResult(data=dict(data), receipt=receipt)
            except httpx.HTTPError as exc:
                await self._release(item)
                last_error = GitHubRequestError(
                    f"network_{type(exc).__name__}", retryable=True
                )

            if attempt < self.max_retries:
                # Full jitter prevents dozens of credentials from retrying in
                # lockstep after a shared transient GitHub failure.
                await asyncio.sleep(random.uniform(0, min(2**attempt, 16)))
        assert last_error is not None
        raise last_error


_COMMENT_FIELDS = """
id
databaseId
author { __typename login }
authorAssociation
body
commit { oid }
createdAt
createdViaEmail
editor { __typename login }
includesCreatedEdit
isMinimized
lastEditedAt
minimizedReason
path
position
publishedAt
updatedAt
url
"""


def _thread_connection_selection(
    *, timeline_page_size: int, comment_page_size: int, cursor: str | None
) -> str:
    after = ", after: $cursor" if cursor is not None else ""
    return f"""
    commitCommentThreads: timelineItems(
      first: {timeline_page_size}{after},
      itemTypes: [PULL_REQUEST_COMMIT_COMMENT_THREAD]
    ) {{
      totalCount
      filteredCount
      pageCount
      updatedAt
      pageInfo {{ hasNextPage endCursor }}
      nodes {{
        __typename
        ... on PullRequestCommitCommentThread {{
          id
          commit {{ oid }}
          path
          position
          comments(first: {comment_page_size}) {{
            totalCount
            pageInfo {{ hasNextPage endCursor }}
            nodes {{ {_COMMENT_FIELDS} }}
          }}
        }}
      }}
    }}
    """


def build_batch_query(
    count: int,
    *,
    timeline_page_size: int = DEFAULT_TIMELINE_PAGE_SIZE,
    comment_page_size: int = DEFAULT_COMMENT_PAGE_SIZE,
) -> str:
    if count < 1:
        raise ValueError("batch query requires at least one PR")
    declarations = ", ".join(f"$number{i}: Int!" for i in range(count))
    selection = _thread_connection_selection(
        timeline_page_size=timeline_page_size,
        comment_page_size=comment_page_size,
        cursor=None,
    )
    aliases = "\n".join(
        f"pr{i}: pullRequest(number: $number{i}) {{ number {selection} }}"
        for i in range(count)
    )
    return f"""
    query CommitCommentBatch($owner: String!, $name: String!, {declarations}) {{
      rateLimit {{ cost limit remaining resetAt }}
      repository(owner: $owner, name: $name) {{
        id
        nameWithOwner
        {aliases}
      }}
    }}
    """


def build_timeline_page_query(
    *,
    timeline_page_size: int = DEFAULT_TIMELINE_PAGE_SIZE,
    comment_page_size: int = DEFAULT_COMMENT_PAGE_SIZE,
) -> str:
    selection = _thread_connection_selection(
        timeline_page_size=timeline_page_size,
        comment_page_size=comment_page_size,
        cursor="variable",
    )
    return f"""
    query CommitCommentTimelinePage(
      $owner: String!, $name: String!, $number: Int!, $cursor: String!
    ) {{
      rateLimit {{ cost limit remaining resetAt }}
      repository(owner: $owner, name: $name) {{
        id
        nameWithOwner
        pullRequest(number: $number) {{ number {selection} }}
      }}
    }}
    """


def build_comment_page_query(
    *, comment_page_size: int = DEFAULT_COMMENT_PAGE_SIZE
) -> str:
    return f"""
    query CommitCommentThreadPage($threadId: ID!, $cursor: String!) {{
      rateLimit {{ cost limit remaining resetAt }}
      node(id: $threadId) {{
        __typename
        ... on PullRequestCommitCommentThread {{
          id
          comments(first: {comment_page_size}, after: $cursor) {{
            totalCount
            pageInfo {{ hasNextPage endCursor }}
            nodes {{ {_COMMENT_FIELDS} }}
          }}
        }}
      }}
    }}
    """


class CollectionShapeError(ValueError):
    """A successful GraphQL envelope violates the collection contract."""


def _page_info(connection: Mapping[str, Any], *, label: str) -> tuple[bool, str | None]:
    page_info = connection.get("pageInfo")
    if not isinstance(page_info, Mapping):
        raise CollectionShapeError(f"{label}:page_info_unavailable")
    has_next = page_info.get("hasNextPage")
    if not isinstance(has_next, bool):
        raise CollectionShapeError(f"{label}:has_next_page_not_boolean")
    cursor = page_info.get("endCursor")
    if has_next and (not isinstance(cursor, str) or not cursor):
        raise CollectionShapeError(f"{label}:next_cursor_missing")
    return has_next, cursor if isinstance(cursor, str) and cursor else None


def _total_count(connection: Mapping[str, Any], *, label: str) -> int:
    value = connection.get("totalCount")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CollectionShapeError(f"{label}:total_count_invalid")
    return value


def _nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CollectionShapeError(f"{label}:invalid")
    return value


def _actor(value: Any) -> tuple[str | None, str, str | None]:
    if not isinstance(value, Mapping):
        return None, "Unknown", None
    login = value.get("login")
    typename = value.get("__typename")
    rendered_login = login if isinstance(login, str) and login else None
    rendered_typename = typename if isinstance(typename, str) else None
    if rendered_typename == "Bot" or (
        rendered_login and rendered_login.casefold().endswith("[bot]")
    ):
        actor_type = "Bot"
    elif rendered_login:
        actor_type = "User"
    else:
        actor_type = "Unknown"
    return rendered_login, actor_type, rendered_typename


def _normalize_comment(node: Any) -> dict[str, Any]:
    if not isinstance(node, Mapping):
        raise CollectionShapeError("commit_comment_not_object")
    node_id = node.get("id")
    if not isinstance(node_id, str) or not node_id:
        raise CollectionShapeError("commit_comment_node_id_missing")
    created_at = node.get("createdAt")
    updated_at = node.get("updatedAt")
    body = node.get("body")
    if not isinstance(created_at, str) or not created_at:
        raise CollectionShapeError(f"commit_comment:{node_id}:created_at_missing")
    if not isinstance(updated_at, str) or not updated_at:
        raise CollectionShapeError(f"commit_comment:{node_id}:updated_at_missing")
    if not isinstance(body, str):
        raise CollectionShapeError(f"commit_comment:{node_id}:body_not_string")
    author, author_type, author_typename = _actor(node.get("author"))
    editor, _editor_type, editor_typename = _actor(node.get("editor"))
    commit = node.get("commit")
    commit_id = commit.get("oid") if isinstance(commit, Mapping) else None
    if commit_id is not None and (
        not isinstance(commit_id, str) or not _COMMIT_OID_RE.fullmatch(commit_id)
    ):
        raise CollectionShapeError(f"commit_comment:{node_id}:commit_oid_invalid")
    return {
        "node_id": node_id,
        "database_id": node.get("databaseId"),
        "author": author,
        "author_type": author_type,
        "author_typename": author_typename,
        "author_association": node.get("authorAssociation"),
        "body": body,
        "commit_id": commit_id,
        "created_at": created_at,
        "created_via_email": node.get("createdViaEmail"),
        "editor": editor,
        "editor_typename": editor_typename,
        "includes_created_edit": node.get("includesCreatedEdit"),
        "is_minimized": node.get("isMinimized"),
        "last_edited_at": node.get("lastEditedAt"),
        "minimized_reason": node.get("minimizedReason"),
        "path": node.get("path"),
        "position": node.get("position"),
        "published_at": node.get("publishedAt"),
        "updated_at": updated_at,
        "url": node.get("url"),
    }


@dataclass
class _ThreadState:
    thread_id: str
    commit_id: str | None
    path: str | None
    position: int | None
    comments: list[dict[str, Any]]
    comment_total: int
    comment_pages: int
    comments_has_next: bool
    comments_cursor: str | None
    seen_comment_cursors: set[str] = field(default_factory=set)

    def payload(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "commit_id": self.commit_id,
            "path": self.path,
            "position": self.position,
            "comments": self.comments,
        }

    def receipt(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "hasNextPage": self.comments_has_next,
            "fetched": len(self.comments),
            "total": self.comment_total,
            "pages_fetched": self.comment_pages,
            "pagination_complete": (
                not self.comments_has_next
                and len(self.comments) == self.comment_total
            ),
        }


def _parse_thread(node: Any) -> _ThreadState:
    if not isinstance(node, Mapping):
        raise CollectionShapeError("commit_comment_thread_not_object")
    if node.get("__typename") != "PullRequestCommitCommentThread":
        raise CollectionShapeError("unexpected_timeline_node_type")
    thread_id = node.get("id")
    if not isinstance(thread_id, str) or not thread_id:
        raise CollectionShapeError("commit_comment_thread_id_missing")
    commit = node.get("commit")
    commit_id = commit.get("oid") if isinstance(commit, Mapping) else None
    if commit_id is not None and (
        not isinstance(commit_id, str) or not _COMMIT_OID_RE.fullmatch(commit_id)
    ):
        raise CollectionShapeError(f"thread:{thread_id}:commit_oid_invalid")
    comments_connection = node.get("comments")
    if not isinstance(comments_connection, Mapping):
        raise CollectionShapeError(f"thread:{thread_id}:comments_unavailable")
    total = _total_count(comments_connection, label=f"thread:{thread_id}:comments")
    has_next, cursor = _page_info(
        comments_connection, label=f"thread:{thread_id}:comments"
    )
    raw_comments = comments_connection.get("nodes")
    if not isinstance(raw_comments, list):
        raise CollectionShapeError(f"thread:{thread_id}:comments_not_list")
    comments = [_normalize_comment(comment) for comment in raw_comments]
    seen: dict[str, dict[str, Any]] = {}
    for comment in comments:
        comment_id = comment["node_id"]
        prior = seen.get(comment_id)
        if prior is not None and prior != comment:
            raise CollectionShapeError(
                f"thread:{thread_id}:conflicting_comment:{comment_id}"
            )
        seen[comment_id] = comment
    comments = list(seen.values())
    return _ThreadState(
        thread_id=thread_id,
        commit_id=commit_id if isinstance(commit_id, str) else None,
        path=node.get("path") if isinstance(node.get("path"), str) else None,
        position=(
            node.get("position")
            if isinstance(node.get("position"), int)
            and not isinstance(node.get("position"), bool)
            else None
        ),
        comments=comments,
        comment_total=total,
        comment_pages=1,
        comments_has_next=has_next,
        comments_cursor=cursor,
        seen_comment_cursors={cursor} if cursor else set(),
    )


@dataclass
class _PRState:
    task: SourcePR
    resolved_repo: str
    repository_node_id: str
    threads: list[_ThreadState]
    thread_total: int
    timeline_item_total: int
    thread_pages: int
    threads_has_next: bool
    threads_cursor: str | None
    timeline_updated_at: str | None
    seen_thread_cursors: set[str] = field(default_factory=set)
    request_receipts: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _parse_pr_seed(
    task: SourcePR,
    value: Any,
    receipt: dict[str, Any],
    *,
    resolved_repo: str,
    repository_node_id: str,
) -> _PRState:
    if value is None:
        return _PRState(
            task=task,
            resolved_repo=resolved_repo,
            repository_node_id=repository_node_id,
            threads=[],
            thread_total=0,
            timeline_item_total=0,
            thread_pages=0,
            threads_has_next=False,
            threads_cursor=None,
            timeline_updated_at=None,
            request_receipts=[receipt],
            errors=["pull_request_unavailable"],
        )
    if not isinstance(value, Mapping) or value.get("number") != task.number:
        raise CollectionShapeError("pull_request_binding_mismatch")
    connection = value.get("commitCommentThreads")
    if not isinstance(connection, Mapping):
        raise CollectionShapeError("commit_comment_thread_connection_unavailable")
    # PullRequestTimelineItemsConnection.totalCount is the count of the whole
    # timeline even when itemTypes is supplied.  On the cursor-free first page,
    # filteredCount is the authoritative count for the selected item type.
    timeline_item_total = _total_count(connection, label="timeline_items")
    total = _nonnegative_int(
        connection.get("filteredCount"),
        label="commit_comment_threads:filtered_count",
    )
    has_next, cursor = _page_info(connection, label="commit_comment_threads")
    raw_threads = connection.get("nodes")
    if not isinstance(raw_threads, list):
        raise CollectionShapeError("commit_comment_threads_not_list")
    page_count = _nonnegative_int(
        connection.get("pageCount"), label="commit_comment_threads:page_count"
    )
    if page_count != len(raw_threads):
        raise CollectionShapeError("commit_comment_threads_page_count_mismatch")
    threads = [_parse_thread(node) for node in raw_threads]
    return _PRState(
        task=task,
        resolved_repo=resolved_repo,
        repository_node_id=repository_node_id,
        threads=threads,
        thread_total=total,
        timeline_item_total=timeline_item_total,
        thread_pages=1,
        threads_has_next=has_next,
        threads_cursor=cursor,
        timeline_updated_at=(
            connection.get("updatedAt")
            if isinstance(connection.get("updatedAt"), str)
            else None
        ),
        seen_thread_cursors={cursor} if cursor else set(),
        request_receipts=[receipt],
    )


class CommitCommentFetcher:
    """Collect complete PR-native commit-comment threads."""

    def __init__(
        self,
        graphql: GitHubGraphQLClient,
        *,
        captured_at: datetime,
        timeline_page_size: int = DEFAULT_TIMELINE_PAGE_SIZE,
        comment_page_size: int = DEFAULT_COMMENT_PAGE_SIZE,
        max_timeline_pages: int = 100,
        max_comment_pages: int = 100,
    ) -> None:
        if timeline_page_size < 1 or timeline_page_size > 100:
            raise ValueError("timeline_page_size must be in [1, 100]")
        if comment_page_size < 1 or comment_page_size > 100:
            raise ValueError("comment_page_size must be in [1, 100]")
        if max_timeline_pages < 1 or max_comment_pages < 1:
            raise ValueError("pagination limits must be positive")
        self.graphql = graphql
        self.captured_at = captured_at
        self.timeline_page_size = timeline_page_size
        self.comment_page_size = comment_page_size
        self.max_timeline_pages = max_timeline_pages
        self.max_comment_pages = max_comment_pages
        self._timeline_page_query = build_timeline_page_query(
            timeline_page_size=timeline_page_size,
            comment_page_size=comment_page_size,
        )
        self._comment_page_query = build_comment_page_query(
            comment_page_size=comment_page_size
        )

    @property
    def contract(self) -> dict[str, Any]:
        value = {
            "version": QUERY_CONTRACT_VERSION,
            "timeline_page_size": self.timeline_page_size,
            "comment_page_size": self.comment_page_size,
            "max_timeline_pages": self.max_timeline_pages,
            "max_comment_pages": self.max_comment_pages,
            "association_source": (
                "PullRequest.timelineItems:"
                "PULL_REQUEST_COMMIT_COMMENT_THREAD"
            ),
        }
        return {**value, "sha256": canonical_sha256(value)}

    async def fetch_batch(self, tasks: Sequence[SourcePR]) -> list[dict[str, Any]]:
        if not tasks:
            return []
        repo = tasks[0].repo
        if any(task.repo.casefold() != repo.casefold() for task in tasks):
            raise ValueError("a GraphQL alias batch must belong to one repository")
        query = build_batch_query(
            len(tasks),
            timeline_page_size=self.timeline_page_size,
            comment_page_size=self.comment_page_size,
        )
        owner, name = repo.split("/", 1)
        variables: dict[str, Any] = {"owner": owner, "name": name}
        variables.update(
            {f"number{index}": task.number for index, task in enumerate(tasks)}
        )
        result = await self.graphql.request(query, variables)
        repository = result.data.get("repository")
        if repository is None:
            return [
                self._unavailable(task, "repository_unavailable", result.receipt)
                for task in tasks
            ]
        if not isinstance(repository, Mapping):
            raise CollectionShapeError("repository_not_object")
        returned_name = repository.get("nameWithOwner")
        repository_node_id = repository.get("id")
        if not isinstance(returned_name, str) or not returned_name:
            raise CollectionShapeError("repository_name_unavailable")
        if not isinstance(repository_node_id, str) or not repository_node_id:
            raise CollectionShapeError("repository_node_id_unavailable")

        states: list[_PRState] = []
        immediate: dict[str, dict[str, Any]] = {}
        for index, task in enumerate(tasks):
            try:
                state = _parse_pr_seed(
                    task,
                    repository.get(f"pr{index}"),
                    result.receipt,
                    resolved_repo=returned_name,
                    repository_node_id=repository_node_id,
                )
            except CollectionShapeError as exc:
                immediate[task.episode_id] = self._incomplete(
                    task, [str(exc)], [result.receipt]
                )
                continue
            if state.errors == ["pull_request_unavailable"]:
                immediate[task.episode_id] = self._unavailable(
                    task, "pull_request_unavailable", result.receipt
                )
            else:
                states.append(state)

        completed = await asyncio.gather(
            *(self._complete_state(state) for state in states)
        )
        by_episode = {row["episode_id"]: row for row in completed}
        by_episode.update(immediate)
        return [by_episode[task.episode_id] for task in tasks]

    async def _complete_state(self, state: _PRState) -> dict[str, Any]:
        try:
            await self._paginate_threads(state)
            await asyncio.gather(
                *(self._paginate_comments(state, thread) for thread in state.threads)
            )
            self._validate_complete_state(state)
        except (CollectionShapeError, GitHubRequestError) as exc:
            state.errors.append(
                exc.code if isinstance(exc, GitHubRequestError) else str(exc)
            )
        return self._payload(state)

    async def _paginate_threads(self, state: _PRState) -> None:
        owner, name = state.task.repo.split("/", 1)
        while state.threads_has_next:
            if state.thread_pages >= self.max_timeline_pages:
                raise CollectionShapeError("timeline_page_cap_reached")
            cursor = state.threads_cursor
            if not cursor:
                raise CollectionShapeError("timeline_next_cursor_missing")
            result = await self.graphql.request(
                self._timeline_page_query,
                {
                    "owner": owner,
                    "name": name,
                    "number": state.task.number,
                    "cursor": cursor,
                },
            )
            state.request_receipts.append(result.receipt)
            repository = result.data.get("repository")
            pr = (
                repository.get("pullRequest")
                if isinstance(repository, Mapping)
                else None
            )
            if not isinstance(pr, Mapping) or pr.get("number") != state.task.number:
                raise CollectionShapeError("timeline_page_pr_binding_mismatch")
            if (
                not isinstance(repository, Mapping)
                or repository.get("id") != state.repository_node_id
                or repository.get("nameWithOwner") != state.resolved_repo
            ):
                raise CollectionShapeError("timeline_page_repository_binding_mismatch")
            connection = pr.get("commitCommentThreads")
            if not isinstance(connection, Mapping):
                raise CollectionShapeError("timeline_page_connection_unavailable")
            if (
                _total_count(connection, label="timeline_items")
                != state.timeline_item_total
            ):
                raise CollectionShapeError("timeline_total_count_changed")
            raw_threads = connection.get("nodes")
            if not isinstance(raw_threads, list):
                raise CollectionShapeError("timeline_page_nodes_not_list")
            page_count = _nonnegative_int(
                connection.get("pageCount"),
                label="commit_comment_threads:page_count",
            )
            filtered_count = _nonnegative_int(
                connection.get("filteredCount"),
                label="commit_comment_threads:filtered_count",
            )
            if page_count != len(raw_threads) or filtered_count < page_count:
                raise CollectionShapeError(
                    "timeline_filtered_or_page_count_mismatch"
                )
            page_threads = [_parse_thread(node) for node in raw_threads]
            existing = {thread.thread_id: thread for thread in state.threads}
            for thread in page_threads:
                prior = existing.get(thread.thread_id)
                if prior is not None:
                    if prior.payload() != thread.payload():
                        raise CollectionShapeError(
                            f"conflicting_thread:{thread.thread_id}"
                        )
                    continue
                existing[thread.thread_id] = thread
                state.threads.append(thread)
            state.thread_pages += 1
            has_next, next_cursor = _page_info(
                connection, label="commit_comment_threads"
            )
            if next_cursor and next_cursor in state.seen_thread_cursors:
                raise CollectionShapeError("timeline_cursor_repeated")
            state.threads_has_next = has_next
            state.threads_cursor = next_cursor
            if next_cursor:
                state.seen_thread_cursors.add(next_cursor)

    async def _paginate_comments(
        self, state: _PRState, thread: _ThreadState
    ) -> None:
        while thread.comments_has_next:
            if thread.comment_pages >= self.max_comment_pages:
                raise CollectionShapeError(
                    f"thread:{thread.thread_id}:comment_page_cap_reached"
                )
            cursor = thread.comments_cursor
            if not cursor:
                raise CollectionShapeError(
                    f"thread:{thread.thread_id}:comment_next_cursor_missing"
                )
            result = await self.graphql.request(
                self._comment_page_query,
                {"threadId": thread.thread_id, "cursor": cursor},
            )
            state.request_receipts.append(result.receipt)
            node = result.data.get("node")
            if (
                not isinstance(node, Mapping)
                or node.get("__typename") != "PullRequestCommitCommentThread"
                or node.get("id") != thread.thread_id
            ):
                raise CollectionShapeError(
                    f"thread:{thread.thread_id}:comment_page_binding_mismatch"
                )
            connection = node.get("comments")
            if not isinstance(connection, Mapping):
                raise CollectionShapeError(
                    f"thread:{thread.thread_id}:comment_page_unavailable"
                )
            if (
                _total_count(connection, label=f"thread:{thread.thread_id}:comments")
                != thread.comment_total
            ):
                raise CollectionShapeError(
                    f"thread:{thread.thread_id}:comment_total_changed"
                )
            raw_comments = connection.get("nodes")
            if not isinstance(raw_comments, list):
                raise CollectionShapeError(
                    f"thread:{thread.thread_id}:comment_page_nodes_not_list"
                )
            existing = {comment["node_id"]: comment for comment in thread.comments}
            for raw in raw_comments:
                comment = _normalize_comment(raw)
                comment_id = comment["node_id"]
                prior = existing.get(comment_id)
                if prior is not None:
                    if prior != comment:
                        raise CollectionShapeError(
                            f"thread:{thread.thread_id}:conflicting_comment:{comment_id}"
                        )
                    continue
                existing[comment_id] = comment
                thread.comments.append(comment)
            thread.comment_pages += 1
            has_next, next_cursor = _page_info(
                connection, label=f"thread:{thread.thread_id}:comments"
            )
            if next_cursor and next_cursor in thread.seen_comment_cursors:
                raise CollectionShapeError(
                    f"thread:{thread.thread_id}:comment_cursor_repeated"
                )
            thread.comments_has_next = has_next
            thread.comments_cursor = next_cursor
            if next_cursor:
                thread.seen_comment_cursors.add(next_cursor)

    @staticmethod
    def _validate_complete_state(state: _PRState) -> None:
        if state.threads_has_next or len(state.threads) != state.thread_total:
            raise CollectionShapeError("thread_count_mismatch")
        seen_threads: set[str] = set()
        seen_comments: dict[str, str] = {}
        for thread in state.threads:
            if thread.thread_id in seen_threads:
                raise CollectionShapeError(f"duplicate_thread:{thread.thread_id}")
            seen_threads.add(thread.thread_id)
            if thread.comments_has_next or len(thread.comments) != thread.comment_total:
                raise CollectionShapeError(
                    f"thread:{thread.thread_id}:comment_count_mismatch"
                )
            for comment in thread.comments:
                comment_id = comment["node_id"]
                comment_commit_id = comment.get("commit_id")
                if (
                    thread.commit_id is not None
                    and comment_commit_id is not None
                    and comment_commit_id != thread.commit_id
                ):
                    raise CollectionShapeError(
                        f"thread:{thread.thread_id}:comment:{comment_id}:"
                        "commit_binding_mismatch"
                    )
                owner = seen_comments.get(comment_id)
                if owner is not None and owner != thread.thread_id:
                    raise CollectionShapeError(
                        f"comment_in_multiple_threads:{comment_id}"
                    )
                seen_comments[comment_id] = thread.thread_id

    def _base(self, task: SourcePR) -> dict[str, Any]:
        return {
            "schema_version": SIDECAR_SCHEMA_VERSION,
            "episode_id": task.episode_id,
            "repo": task.repo,
            "pr_number": task.number,
            "source_ordinal": task.source_ordinal,
            "source_pr_sha256": task.source_row_sha256,
            "captured_at": _iso_z(self.captured_at),
            "query_contract": self.contract,
        }

    def _payload(self, state: _PRState) -> dict[str, Any]:
        thread_receipts = [thread.receipt() for thread in state.threads]
        complete = not state.errors and all(
            item["pagination_complete"] for item in thread_receipts
        ) and (
            not state.threads_has_next
            and len(state.threads) == state.thread_total
        )
        status = "complete" if complete else "incomplete"
        return {
            **self._base(state.task),
            "github_repository_name_with_owner": state.resolved_repo,
            "github_repository_node_id": state.repository_node_id,
            "status": status,
            "threads": [thread.payload() for thread in state.threads],
            "collection_receipt": {
                "overall": status,
                "pagination_complete": complete,
                "timeline_updated_at": state.timeline_updated_at,
                "thread_connection": {
                    "hasNextPage": state.threads_has_next,
                    "fetched": len(state.threads),
                    "total": state.thread_total,
                    "unfiltered_timeline_total": state.timeline_item_total,
                    "pages_fetched": state.thread_pages,
                },
                "thread_comments": thread_receipts,
                "observed_comment_count": sum(
                    len(thread.comments) for thread in state.threads
                ),
                "request_count": len(state.request_receipts),
                "errors": list(dict.fromkeys(state.errors)),
            },
            "request_receipts": state.request_receipts,
        }

    def _unavailable(
        self, task: SourcePR, error: str, receipt: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            **self._base(task),
            "status": "unavailable",
            "threads": [],
            "collection_receipt": {
                "overall": "unavailable",
                "pagination_complete": False,
                "timeline_updated_at": None,
                "thread_connection": {
                    "hasNextPage": None,
                    "fetched": 0,
                    "total": None,
                    "pages_fetched": 0,
                },
                "thread_comments": [],
                "observed_comment_count": 0,
                "request_count": 1,
                "errors": [error],
            },
            "request_receipts": [receipt],
        }

    def _incomplete(
        self,
        task: SourcePR,
        errors: Sequence[str],
        receipts: Sequence[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        return {
            **self._base(task),
            "status": "incomplete",
            "threads": [],
            "collection_receipt": {
                "overall": "incomplete",
                "pagination_complete": False,
                "timeline_updated_at": None,
                "thread_connection": {
                    "hasNextPage": None,
                    "fetched": 0,
                    "total": None,
                    "pages_fetched": 0,
                },
                "thread_comments": [],
                "observed_comment_count": 0,
                "request_count": len(receipts),
                "errors": list(dict.fromkeys(errors)),
            },
            "request_receipts": list(receipts),
        }

    def incomplete_from_error(
        self, task: SourcePR, error: BaseException
    ) -> dict[str, Any]:
        code = (
            error.code
            if isinstance(error, GitHubRequestError)
            else type(error).__name__
        )
        return self._incomplete(task, [str(code)])


class CommitCommentCheckpoint:
    """SQLite result-as-checkpoint store with deterministic JSONL export."""

    DB_SCHEMA_VERSION = "pr_commit_comment_checkpoint"

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata(
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS results(
                episode_id TEXT PRIMARY KEY,
                repo TEXT NOT NULL,
                pr_number INTEGER NOT NULL,
                source_ordinal INTEGER NOT NULL UNIQUE,
                source_pr_sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                terminal INTEGER NOT NULL,
                attempt_count INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS results_status_idx ON results(status);
            """
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> CommitCommentCheckpoint:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def bind_campaign(self, campaign: Mapping[str, Any]) -> None:
        value = {
            "db_schema_version": self.DB_SCHEMA_VERSION,
            **dict(campaign),
        }
        encoded = _canonical_json(value)
        prior = self._db.execute(
            "SELECT value_json FROM metadata WHERE key='campaign'"
        ).fetchone()
        if prior is not None:
            if str(prior["value_json"]) != encoded:
                raise SourceInventoryError(
                    "checkpoint belongs to a different input/query campaign"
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

    def terminal_bindings(self) -> dict[str, str]:
        return {
            str(row["episode_id"]): str(row["source_pr_sha256"])
            for row in self._db.execute(
                "SELECT episode_id,source_pr_sha256 FROM results WHERE terminal=1"
            )
        }

    def put_many(self, payloads: Iterable[Mapping[str, Any]]) -> int:
        rows: list[tuple[Any, ...]] = []
        now = _iso_z(_utc_now())
        for payload_value in payloads:
            payload = dict(payload_value)
            status = payload.get("status")
            if status not in RESULT_STATUSES:
                raise ValueError(f"invalid sidecar status: {status!r}")
            encoded = _canonical_json(payload)
            rows.append(
                (
                    payload["episode_id"],
                    payload["repo"],
                    payload["pr_number"],
                    payload["source_ordinal"],
                    payload["source_pr_sha256"],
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
                    SELECT source_ordinal,source_pr_sha256,attempt_count
                    FROM results WHERE episode_id=?
                    """,
                    (row[0],),
                ).fetchone()
                if existing is not None and (
                    int(existing["source_ordinal"]) != row[3]
                    or str(existing["source_pr_sha256"]) != row[4]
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
                      episode_id,repo,pr_number,source_ordinal,source_pr_sha256,
                      status,terminal,attempt_count,payload_json,payload_sha256,
                      updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(episode_id) DO UPDATE SET
                      status=excluded.status,
                      terminal=excluded.terminal,
                      attempt_count=excluded.attempt_count,
                      payload_json=excluded.payload_json,
                      payload_sha256=excluded.payload_sha256,
                      updated_at=excluded.updated_at
                    """,
                    (*row[:7], attempt_count, *row[7:]),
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

    def get(self, episode_id: str) -> dict[str, Any] | None:
        """Return one verified latest payload for materialization."""

        row = self._db.execute(
            """
            SELECT payload_json,payload_sha256
            FROM results WHERE episode_id=?
            """,
            (episode_id,),
        ).fetchone()
        if row is None:
            return None
        encoded = str(row["payload_json"])
        if hashlib.sha256(encoded.encode("utf-8")).hexdigest() != row[
            "payload_sha256"
        ]:
            raise RuntimeError("checkpoint payload hash mismatch")
        payload = json.loads(encoded)
        if not isinstance(payload, dict):
            raise RuntimeError("checkpoint payload is not an object")
        return payload

    def export_jsonl(self, output_path: Path) -> dict[str, Any]:
        """Atomically export latest results in source order and verify hashes."""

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
                SELECT payload_json,payload_sha256
                FROM results ORDER BY source_ordinal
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


def group_repo_batches(
    tasks: Iterable[SourcePR], *, batch_size: int
) -> list[tuple[SourcePR, ...]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    by_repo: dict[str, list[SourcePR]] = defaultdict(list)
    repo_order: list[str] = []
    for task in tasks:
        key = task.repo.casefold()
        if key not in by_repo:
            repo_order.append(key)
        by_repo[key].append(task)
    batches: list[tuple[SourcePR, ...]] = []
    for key in repo_order:
        values = by_repo[key]
        batches.extend(
            tuple(values[index : index + batch_size])
            for index in range(0, len(values), batch_size)
        )
    return batches


def attach_commit_comment_sidecar(
    pr: Mapping[str, Any], sidecar: Mapping[str, Any]
) -> dict[str, Any]:
    """Join one sidecar to its exact PR row without mutating either input.

    If the caller retained ``_source_sha256`` while reading the JSONL, the
    exact source-row binding is also enforced.  This helper is the intended
    bridge into the episode builder/Markdown renderer; the 7 GB accepted file
    itself remains immutable.
    """

    repo = _valid_repo(pr.get("repo", pr.get("repository")))
    number = _valid_number(pr.get("number", pr.get("pr_number")))
    if sidecar.get("schema_version") != SIDECAR_SCHEMA_VERSION:
        raise ValueError("unsupported commit-comment sidecar schema")
    if str(sidecar.get("repo") or "").casefold() != repo.casefold():
        raise ValueError("commit-comment sidecar repository binding mismatch")
    if sidecar.get("pr_number") != number:
        raise ValueError("commit-comment sidecar PR-number binding mismatch")
    expected_episode = f"github:{repo}:pull:{number}"
    if str(sidecar.get("episode_id") or "").casefold() != expected_episode.casefold():
        raise ValueError("commit-comment sidecar episode binding mismatch")
    source_hash = pr.get("_source_sha256")
    if source_hash is not None and sidecar.get("source_pr_sha256") != source_hash:
        raise ValueError("commit-comment sidecar source-row hash mismatch")
    if SIDECAR_FIELD in pr:
        raise ValueError(f"PR row already contains {SIDECAR_FIELD}")
    return {**dict(pr), SIDECAR_FIELD: dict(sidecar)}
