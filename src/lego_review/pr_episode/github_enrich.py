"""Cacheable GitHub REST enrichment for action-first PR episodes.

The scaled mining records intentionally contain only commit summaries.  This
module adds a namespaced evidence payload without changing or deleting any of
the mined fields.  It retrieves the parent graph and per-file details for each
observed commit, plus check-runs for the observed head snapshot.

Completeness is deliberately granular: finishing file pagination does not make
patch text complete because GitHub omits ``patch`` for binary or oversized
diffs.  Authentication is accepted only from process environment variables and
is never included in returned data or the on-disk response cache.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx

ENRICHMENT_FIELD = "_crv2_github_enrichment"
ENRICHMENT_SCHEMA_VERSION = "github_evidence_enrichment"
DEFAULT_API_BASE = "https://api.github.com"
GITHUB_FILE_API_LIMIT = 3_000
_SENSITIVE_QUERY_NAMES = {
    "access_token",
    "api_key",
    "apikey",
    "auth",
    "authorization",
    "key",
    "token",
}
_SAFE_RESPONSE_HEADERS = (
    "x-github-request-id",
    "x-ratelimit-limit",
    "x-ratelimit-remaining",
    "x-ratelimit-reset",
    "x-ratelimit-resource",
    "x-ratelimit-used",
    "retry-after",
    "link",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_z(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _sanitized_url(value: str) -> str:
    """Remove common credential query parameters before persistence."""

    split = urlsplit(value)
    query = [
        (name, item)
        for name, item in parse_qsl(split.query, keep_blank_values=True)
        if name.lower() not in _SENSITIVE_QUERY_NAMES
    ]
    return urlunsplit((split.scheme, split.netloc, split.path, urlencode(query), ""))


def _safe_headers(headers: httpx.Headers) -> dict[str, str]:
    safe = {name: headers[name] for name in _SAFE_RESPONSE_HEADERS if name in headers}
    if "link" in safe:
        safe["link"] = _sanitized_link_header(safe["link"])
    return safe


def _sanitized_link_header(value: str) -> str:
    sanitized: list[str] = []
    for item in value.split(","):
        left = item.find("<")
        right = item.find(">", left + 1)
        if left < 0 or right < 0:
            sanitized.append(item)
            continue
        url = _sanitized_url(item[left + 1 : right])
        sanitized.append(f"{item[: left + 1]}{url}{item[right:]}")
    return ",".join(sanitized)


def _redact_environment_tokens(value: Any) -> Any:
    """Recursively prevent process GitHub tokens from entering evidence/cache."""

    secrets = tuple(
        secret
        for secret in (os.environ.get("GITHUB_TOKEN"), os.environ.get("GH_TOKEN"))
        if secret
    )
    if not secrets:
        return value
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, list):
        return [_redact_environment_tokens(item) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _redact_environment_tokens(item) for key, item in value.items()
        }
    return value


def _rate_limit_record(headers: Mapping[str, str]) -> dict[str, str | None]:
    return {
        "resource": headers.get("x-ratelimit-resource"),
        "limit": headers.get("x-ratelimit-limit"),
        "remaining": headers.get("x-ratelimit-remaining"),
        "used": headers.get("x-ratelimit-used"),
        "reset": headers.get("x-ratelimit-reset"),
        "retry_after": headers.get("retry-after"),
    }


def _next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    for item in link_header.split(","):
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


def _error_message(body: Any, status_code: int) -> str:
    if isinstance(body, Mapping) and isinstance(body.get("message"), str):
        message = str(body["message"]).replace("\n", " ")[:500]
        return f"github_http_{status_code}:{message}"
    return f"github_http_{status_code}"


@dataclass(frozen=True)
class _Page:
    url: str
    status_code: int | None
    headers: dict[str, str]
    body: Any
    error: str | None
    from_cache: bool

    @property
    def successful(self) -> bool:
        return self.status_code is not None and 200 <= self.status_code < 300

    @property
    def permission_limited(self) -> bool | None:
        if self.status_code in {401, 403}:
            return True
        if self.status_code == 404:
            # GitHub may intentionally return 404 for an inaccessible repo.
            return None
        return False

    @property
    def rate_limited(self) -> bool:
        return self.status_code in {403, 429} and (
            self.headers.get("x-ratelimit-remaining") == "0"
            or "retry-after" in self.headers
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "status_code": self.status_code,
            "from_cache": self.from_cache,
            "github_request_id": self.headers.get("x-github-request-id"),
            "rate_limit": _rate_limit_record(self.headers),
            "permission_limited": self.permission_limited,
            "rate_limited": self.rate_limited,
            "error": self.error,
        }


class GitHubEvidenceEnricher:
    """Fetch and cache GitHub evidence for one mined PR record.

    If ``client`` is omitted, a client is created with an optional token read
    from ``GITHUB_TOKEN`` (falling back to ``GH_TOKEN``).  There is no token
    argument by design.  ``transport`` exists for deterministic
    :class:`httpx.MockTransport` tests and cannot be combined with ``client``.
    """

    def __init__(
        self,
        *,
        cache_dir: Path | str,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        api_base: str = DEFAULT_API_BASE,
        timeout_seconds: float = 30.0,
        force_refresh: bool = False,
        max_pages: int = 100,
    ) -> None:
        if client is not None and transport is not None:
            raise ValueError("client and transport are mutually exclusive")
        if max_pages < 1:
            raise ValueError("max_pages must be positive")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_base = api_base.rstrip("/")
        self.force_refresh = force_refresh
        self.max_pages = max_pages
        self._api_origin = self._origin(self.api_base)
        self._owns_client = client is None
        if client is not None:
            self.client = client
        else:
            headers = {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "lego-review-pr-episode-enricher",
            }
            token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
            if token:
                headers["Authorization"] = f"Bearer {token}"
            self.client = httpx.Client(
                headers=headers,
                timeout=timeout_seconds,
                transport=transport,
            )

    @staticmethod
    def _origin(value: str) -> tuple[str, str, int | None]:
        split = urlsplit(value)
        return (split.scheme.lower(), (split.hostname or "").lower(), split.port)

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> GitHubEvidenceEnricher:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(_sanitized_url(url).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, url: str) -> _Page | None:
        if self.force_refresh:
            return None
        path = self._cache_path(url)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None
        if not isinstance(record, Mapping):
            return None
        if record.get("cache_schema") != "github_http_page":
            return None
        if record.get("url") != _sanitized_url(url):
            return None
        status = record.get("status_code")
        if not isinstance(status, int) or not 200 <= status < 300:
            return None
        return _Page(
            url=str(record["url"]),
            status_code=status,
            headers=dict(record.get("headers") or {}),
            body=record.get("body"),
            error=None,
            from_cache=True,
        )

    def _write_cache(self, page: _Page) -> None:
        if not page.successful:
            return
        record = {
            "cache_schema": "github_http_page",
            "url": page.url,
            "status_code": page.status_code,
            "headers": page.headers,
            "body": page.body,
            "cached_at": _iso_z(_utc_now()),
        }
        path = self._cache_path(page.url)
        temporary = path.with_suffix(f".tmp-{os.getpid()}")
        temporary.write_text(
            json.dumps(record, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    def _allowed_url(self, value: str) -> bool:
        return self._origin(value) == self._api_origin

    def _fetch(self, url: str) -> _Page:
        absolute_url = urljoin(f"{self.api_base}/", url)
        safe_url = _sanitized_url(absolute_url)
        if not self._allowed_url(absolute_url):
            return _Page(
                url=safe_url,
                status_code=None,
                headers={},
                body=None,
                error="pagination_url_outside_api_origin",
                from_cache=False,
            )
        cached = self._read_cache(absolute_url)
        if cached is not None:
            return cached
        try:
            response = self.client.get(absolute_url)
        except httpx.HTTPError as exc:
            return _Page(
                url=safe_url,
                status_code=None,
                headers={},
                body=None,
                error=f"network_error:{type(exc).__name__}",
                from_cache=False,
            )

        headers = _safe_headers(response.headers)
        try:
            body = _redact_environment_tokens(response.json())
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = None
        error = (
            None if response.is_success else _error_message(body, response.status_code)
        )
        page = _Page(
            url=safe_url,
            status_code=response.status_code,
            headers=headers,
            body=body,
            error=error,
            from_cache=False,
        )
        self._write_cache(page)
        return page

    def _endpoint(self, path: str) -> str:
        return f"{self.api_base}/{path.lstrip('/')}"

    def _fetch_commit(self, repo: str, sha: str) -> dict[str, Any]:
        url: str | None = self._endpoint(
            f"repos/{repo}/commits/{sha}?per_page=100&page=1"
        )
        pages: list[_Page] = []
        files: list[dict[str, Any]] = []
        seen_files: set[tuple[str, str]] = set()
        parents: list[str] = []
        stats: dict[str, Any] = {}
        pagination_complete = False
        errors: list[str] = []

        while url is not None and len(pages) < self.max_pages:
            page = self._fetch(url)
            pages.append(page)
            if not page.successful:
                errors.append(page.error or "github_request_failed")
                break
            if not isinstance(page.body, Mapping):
                errors.append("invalid_commit_response:not_an_object")
                break
            if not parents:
                parents = [
                    str(parent.get("sha"))
                    for parent in page.body.get("parents") or []
                    if isinstance(parent, Mapping) and parent.get("sha")
                ]
            if not stats and isinstance(page.body.get("stats"), Mapping):
                stats = dict(page.body["stats"])
            raw_files = page.body.get("files")
            if not isinstance(raw_files, list):
                errors.append("invalid_commit_response:files_not_a_list")
                break
            for raw_file in raw_files:
                if not isinstance(raw_file, Mapping) or not raw_file.get("filename"):
                    errors.append("invalid_commit_response:malformed_file")
                    continue
                path = str(raw_file["filename"])
                previous_path = str(raw_file.get("previous_filename") or "")
                key = (path, previous_path)
                if key in seen_files:
                    continue
                seen_files.add(key)
                patch = raw_file.get("patch")
                files.append(
                    {
                        "path": path,
                        "previous_path": previous_path or None,
                        "status": raw_file.get("status"),
                        "additions": raw_file.get("additions"),
                        "deletions": raw_file.get("deletions"),
                        "changes": raw_file.get("changes"),
                        "blob_url": raw_file.get("blob_url"),
                        "raw_url": raw_file.get("raw_url"),
                        "contents_url": raw_file.get("contents_url"),
                        "patch": patch if isinstance(patch, str) else None,
                        "patch_available": isinstance(patch, str),
                    }
                )

            next_url = _next_link(page.headers.get("link"))
            if next_url is None:
                pagination_complete = True
                url = None
            elif not self._allowed_url(urljoin(page.url, next_url)):
                errors.append("pagination_url_outside_api_origin")
                url = None
            else:
                url = urljoin(page.url, next_url)

        if url is not None and len(pages) >= self.max_pages:
            errors.append(f"pagination_page_limit:{self.max_pages}")

        any_success = any(page.successful for page in pages)
        if pagination_complete and len(files) < GITHUB_FILE_API_LIMIT and not errors:
            file_status = "complete"
        elif len(files) >= GITHUB_FILE_API_LIMIT:
            file_status = "possibly_truncated"
            errors.append(f"github_commit_files_api_limit:{GITHUB_FILE_API_LIMIT}")
        elif files:
            file_status = "partial"
        else:
            file_status = "unavailable"

        missing_patches = [
            item["path"] for item in files if not item["patch_available"]
        ]
        if file_status == "complete" and not missing_patches:
            patch_status = "complete"
        elif any(item["patch_available"] for item in files):
            patch_status = "partial"
        elif file_status == "complete" and not files:
            patch_status = "complete"
        else:
            patch_status = "unavailable"

        parent_status = "complete" if any_success else "unavailable"
        overall = (
            "complete"
            if parent_status == file_status == patch_status == "complete"
            else "partial"
            if any_success
            else "unavailable"
        )
        return {
            "sha": sha,
            "parents": parents,
            "stats": stats,
            "files": files,
            "completeness": {
                "overall": overall,
                "parents": parent_status,
                "file_list": file_status,
                "patches": patch_status,
                "pagination_complete": pagination_complete,
                "pages_fetched": len(pages),
                "observed_file_count": len(files),
                "missing_patch_paths": missing_patches,
                "errors": list(dict.fromkeys(errors)),
                "permission_limited": any(
                    page.permission_limited is True for page in pages
                ),
                "permission_ambiguous": any(
                    page.permission_limited is None for page in pages
                ),
                "rate_limited": any(page.rate_limited for page in pages),
            },
            "request_pages": [page.provenance() for page in pages],
        }

    def _fetch_head_checks(self, repo: str, head_sha: str | None) -> dict[str, Any]:
        if not head_sha:
            return {
                "head_sha": None,
                "check_runs": [],
                "completeness": {
                    "overall": "unavailable",
                    "pagination_complete": False,
                    "pages_fetched": 0,
                    "reported_total_count": None,
                    "observed_count": 0,
                    "errors": ["missing_head_sha"],
                    "permission_limited": False,
                    "permission_ambiguous": False,
                    "rate_limited": False,
                },
                "request_pages": [],
            }

        url: str | None = self._endpoint(
            f"repos/{repo}/commits/{head_sha}/check-runs?filter=all&per_page=100&page=1"
        )
        pages: list[_Page] = []
        runs: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        total_count: int | None = None
        pagination_complete = False
        errors: list[str] = []

        while url is not None and len(pages) < self.max_pages:
            page = self._fetch(url)
            pages.append(page)
            if not page.successful:
                errors.append(page.error or "github_request_failed")
                break
            if not isinstance(page.body, Mapping):
                errors.append("invalid_check_runs_response:not_an_object")
                break
            if total_count is None and isinstance(page.body.get("total_count"), int):
                total_count = int(page.body["total_count"])
            raw_runs = page.body.get("check_runs")
            if not isinstance(raw_runs, list):
                errors.append("invalid_check_runs_response:check_runs_not_a_list")
                break
            for index, raw_run in enumerate(raw_runs):
                if not isinstance(raw_run, Mapping):
                    errors.append("invalid_check_runs_response:malformed_run")
                    continue
                identity = str(
                    raw_run.get("id")
                    or raw_run.get("node_id")
                    or f"page:{len(pages)}:index:{index}"
                )
                if identity in seen_ids:
                    continue
                seen_ids.add(identity)
                runs.append(copy.deepcopy(dict(raw_run)))

            next_url = _next_link(page.headers.get("link"))
            if next_url is None:
                pagination_complete = True
                url = None
            elif not self._allowed_url(urljoin(page.url, next_url)):
                errors.append("pagination_url_outside_api_origin")
                url = None
            else:
                url = urljoin(page.url, next_url)

        if url is not None and len(pages) >= self.max_pages:
            errors.append(f"pagination_page_limit:{self.max_pages}")

        any_success = any(page.successful for page in pages)
        count_matches = total_count is None or len(runs) >= total_count
        if pagination_complete and count_matches and not errors:
            overall = "complete"
        elif any_success and runs:
            overall = "partial"
        elif any_success:
            overall = "possibly_truncated"
        else:
            overall = "unavailable"
        if pagination_complete and total_count is not None and len(runs) < total_count:
            errors.append(
                f"check_run_count_mismatch:reported={total_count}:observed={len(runs)}"
            )
            overall = "possibly_truncated" if runs else "unavailable"

        return {
            "head_sha": head_sha,
            "check_runs": runs,
            "completeness": {
                "overall": overall,
                "pagination_complete": pagination_complete,
                "pages_fetched": len(pages),
                "reported_total_count": total_count,
                "observed_count": len(runs),
                "errors": list(dict.fromkeys(errors)),
                "permission_limited": any(
                    page.permission_limited is True for page in pages
                ),
                "permission_ambiguous": any(
                    page.permission_limited is None for page in pages
                ),
                "rate_limited": any(page.rate_limited for page in pages),
            },
            "request_pages": [page.provenance() for page in pages],
        }

    def enrich(self, pr: Mapping[str, Any]) -> dict[str, Any]:
        """Return a copy of ``pr`` with namespaced GitHub evidence attached."""

        repo = str(pr.get("repo") or "")
        if "/" not in repo:
            raise ValueError("PR record must contain repo as owner/name")
        commit_shas = list(
            dict.fromkeys(
                str(commit.get("oid"))
                for commit in (pr.get("commits") or [])
                if isinstance(commit, Mapping) and commit.get("oid")
            )
        )
        commits = {sha: self._fetch_commit(repo, sha) for sha in commit_shas}
        head_sha = str(pr.get("head_commit") or "") or None
        checks = self._fetch_head_checks(repo, head_sha)
        all_completeness = [item["completeness"] for item in commits.values()] + [
            checks["completeness"]
        ]
        request_pages = [
            page
            for item in commits.values()
            for page in item.get("request_pages") or []
        ] + list(checks.get("request_pages") or [])
        enrichment = {
            "schema_version": ENRICHMENT_SCHEMA_VERSION,
            "captured_at": _iso_z(_utc_now()),
            "repo": repo,
            "pr_number": int(pr.get("number") or 0),
            "commits": commits,
            "head_checks": checks,
            "request_summary": {
                "page_count": len(request_pages),
                "error_count": sum(
                    len(item.get("errors") or []) for item in all_completeness
                ),
                "permission_limited": any(
                    item.get("permission_limited") is True for item in all_completeness
                ),
                "permission_ambiguous": any(
                    item.get("permission_ambiguous") is True
                    for item in all_completeness
                ),
                "rate_limited": any(
                    item.get("rate_limited") is True for item in all_completeness
                ),
                "rate_limit_observations": [
                    page["rate_limit"]
                    for page in request_pages
                    if any(page.get("rate_limit", {}).values())
                ],
            },
        }
        enriched = copy.deepcopy(dict(pr))
        enriched[ENRICHMENT_FIELD] = enrichment
        return enriched


def enrich_pr(
    pr: Mapping[str, Any],
    *,
    cache_dir: Path | str,
    client: httpx.Client | None = None,
    transport: httpx.BaseTransport | None = None,
    api_base: str = DEFAULT_API_BASE,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper that closes an internally created HTTP client."""

    with GitHubEvidenceEnricher(
        cache_dir=cache_dir,
        client=client,
        transport=transport,
        api_base=api_base,
        force_refresh=force_refresh,
    ) as enricher:
        return enricher.enrich(pr)
