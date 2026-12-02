from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from lego_review.pr_episode.commit_comment_enrich import (
    CommitCommentCheckpoint,
    CommitCommentFetcher,
    GitHubGraphQLClient,
    GitHubRequestError,
    GraphQLResult,
    SourceInventoryError,
    SourcePR,
    build_batch_query,
    load_tokens,
    scan_pr_source,
    verify_handoff,
)

CAPTURED_AT = datetime(2025, 2, 3, 4, 5, 6, tzinfo=timezone.utc)
RECEIPT = {
    "status_code": 200,
    "github_request_id": "request-1",
    "token_id": "safe-token-id",
    "rate_limit": {"graphql_cost": 1},
}


class _QueuedGraphQL:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def request(
        self, query: str, variables: dict[str, Any]
    ) -> GraphQLResult:
        self.calls.append((query, dict(variables)))
        if not self.responses:
            raise AssertionError(f"unexpected GraphQL call: {variables}")
        return GraphQLResult(data=self.responses.pop(0), receipt=dict(RECEIPT))


def _task(number: int = 7, *, ordinal: int = 1) -> SourcePR:
    return SourcePR(
        source_ordinal=ordinal,
        repo="acme/widgets",
        number=number,
        source_row_sha256=f"source-hash-{number}",
    )


def _connection(
    nodes: list[dict[str, Any]],
    *,
    total: int | None = None,
    has_next: bool = False,
    cursor: str | None = None,
) -> dict[str, Any]:
    return {
        "totalCount": len(nodes) if total is None else total,
        "filteredCount": len(nodes) if total is None else total,
        "pageCount": len(nodes),
        "updatedAt": "2025-02-03T04:00:00Z",
        "pageInfo": {"hasNextPage": has_next, "endCursor": cursor},
        "nodes": nodes,
    }


def _comment(
    node_id: str,
    *,
    body: str | None = None,
    commit_id: str = "a" * 40,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "databaseId": 123,
        "author": {"__typename": "User", "login": "reviewer"},
        "authorAssociation": "MEMBER",
        "body": body or f"body for {node_id}",
        "commit": {"oid": commit_id},
        "createdAt": "2025-02-03T03:00:00Z",
        "createdViaEmail": False,
        "editor": None,
        "includesCreatedEdit": False,
        "isMinimized": False,
        "lastEditedAt": None,
        "minimizedReason": None,
        "path": "src/widget.py",
        "position": 4,
        "publishedAt": "2025-02-03T03:00:00Z",
        "updatedAt": "2025-02-03T03:00:00Z",
        "url": f"https://github.example/comments/{node_id}",
    }


def _thread(
    thread_id: str,
    comments: list[dict[str, Any]],
    *,
    comment_total: int | None = None,
    comments_have_next: bool = False,
    comment_cursor: str | None = None,
) -> dict[str, Any]:
    return {
        "__typename": "PullRequestCommitCommentThread",
        "id": thread_id,
        "commit": {"oid": "a" * 40},
        "path": "src/widget.py",
        "position": 4,
        "comments": _connection(
            comments,
            total=comment_total,
            has_next=comments_have_next,
            cursor=comment_cursor,
        ),
    }


def _batch_data(
    prs: list[dict[str, Any] | None],
    *,
    repository_available: bool = True,
) -> dict[str, Any]:
    if not repository_available:
        return {"repository": None, "rateLimit": {"cost": 1}}
    repository: dict[str, Any] = {
        "id": "repository-node-1",
        "nameWithOwner": "acme/widgets",
    }
    for index, pr in enumerate(prs):
        repository[f"pr{index}"] = pr
    return {"repository": repository, "rateLimit": {"cost": 1}}


def _pr(number: int, connection: dict[str, Any]) -> dict[str, Any]:
    return {"number": number, "commitCommentThreads": connection}


def _timeline_page(number: int, connection: dict[str, Any]) -> dict[str, Any]:
    return {
        "repository": {
            "id": "repository-node-1",
            "nameWithOwner": "acme/widgets",
            "pullRequest": _pr(number, connection),
        },
        "rateLimit": {"cost": 1},
    }


def _comment_page(thread_id: str, connection: dict[str, Any]) -> dict[str, Any]:
    return {
        "node": {
            "__typename": "PullRequestCommitCommentThread",
            "id": thread_id,
            "comments": connection,
        },
        "rateLimit": {"cost": 1},
    }


def _fetcher(graphql: _QueuedGraphQL, **kwargs: Any) -> CommitCommentFetcher:
    return CommitCommentFetcher(  # type: ignore[arg-type]
        graphql,
        captured_at=CAPTURED_AT,
        timeline_page_size=kwargs.pop("timeline_page_size", 1),
        comment_page_size=kwargs.pop("comment_page_size", 1),
        **kwargs,
    )


def _checkpoint_payload(task: SourcePR, status: str) -> dict[str, Any]:
    return {
        "schema_version": "pr_commit_comment_sidecar",
        "episode_id": task.episode_id,
        "repo": task.repo,
        "pr_number": task.number,
        "source_ordinal": task.source_ordinal,
        "source_pr_sha256": task.source_row_sha256,
        "status": status,
        "threads": [],
        "collection_receipt": {"overall": status},
    }


def test_source_scan_binds_exact_rows_and_verifies_handoff(tmp_path: Path) -> None:
    source = tmp_path / "accepted.jsonl"
    first = b'{"repo":"Acme/Widgets","number":7,"extra":"kept"}\n'
    second = b'{"repository":"other/repo","pr_number":9}\n'
    source.write_bytes(first + second)

    inventory = scan_pr_source(source)

    assert [(item.repo, item.number) for item in inventory.tasks] == [
        ("Acme/Widgets", 7),
        ("other/repo", 9),
    ]
    assert inventory.tasks[0].source_ordinal == 1
    assert inventory.tasks[0].source_row_sha256 == hashlib.sha256(first).hexdigest()
    assert inventory.source_sha256 == hashlib.sha256(first + second).hexdigest()
    assert inventory.full_file_scanned is True

    handoff = tmp_path / "FINAL_HANDOFF.json"
    handoff.write_text(
        json.dumps(
            {
                "canonical_pr_episode_input": {
                    "rows": 2,
                    "size_bytes": len(first + second),
                    "sha256": inventory.source_sha256,
                }
            }
        ),
        encoding="utf-8",
    )
    verify_handoff(inventory, handoff)

    handoff.write_text(
        json.dumps(
            {
                "canonical_pr_episode_input": {
                    "rows": 3,
                    "size_bytes": len(first + second),
                    "sha256": inventory.source_sha256,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SourceInventoryError, match="handoff mismatch"):
        verify_handoff(inventory, handoff)


def test_source_scan_rejects_duplicate_pr_and_prefix_cannot_verify_handoff(
    tmp_path: Path,
) -> None:
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(
        '{"repo":"Acme/Repo","number":1}\n'
        '{"repo":"acme/repo","number":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(SourceInventoryError, match="duplicate PR identity"):
        scan_pr_source(duplicate)

    source = tmp_path / "source.jsonl"
    source.write_text(
        '{"repo":"acme/repo","number":1}\n'
        '{"repo":"acme/repo","number":2}\n',
        encoding="utf-8",
    )
    prefix = scan_pr_source(source, max_prs=1)
    assert prefix.selected_rows == 1
    assert prefix.full_file_scanned is False
    with pytest.raises(SourceInventoryError, match="prefix canary"):
        verify_handoff(prefix, tmp_path / "does-not-matter.json")


def test_token_file_mode_deduplicates_and_requires_private_permissions(
    tmp_path: Path,
) -> None:
    token_file = tmp_path / "github_tokens.txt"
    token_file.write_text(
        "# collector credentials\n token-a \n\ntoken-b\ntoken-a\n",
        encoding="utf-8",
    )
    token_file.chmod(0o600)
    assert load_tokens(token_file) == ["token-a", "token-b"]

    token_file.chmod(0o640)
    with pytest.raises(PermissionError, match="chmod 600"):
        load_tokens(token_file)


def test_batch_query_has_one_alias_per_pr_and_only_commit_comment_threads() -> None:
    query = build_batch_query(2, timeline_page_size=7, comment_page_size=13)

    assert "$number0: Int!" in query
    assert "$number1: Int!" in query
    assert "pr0: pullRequest(number: $number0)" in query
    assert "pr1: pullRequest(number: $number1)" in query
    assert query.count("PULL_REQUEST_COMMIT_COMMENT_THREAD") == 2
    assert query.count("comments(first: 13)") == 2
    assert query.count("timelineItems(\n      first: 7") == 2


@pytest.mark.asyncio
async def test_alias_batch_with_no_threads_is_complete_not_unavailable() -> None:
    first = _task(7, ordinal=1)
    second = _task(8, ordinal=2)
    graphql = _QueuedGraphQL(
        [
            _batch_data(
                [
                    _pr(7, _connection([])),
                    _pr(8, _connection([])),
                ]
            )
        ]
    )

    rows = await _fetcher(graphql).fetch_batch([first, second])

    assert [row["status"] for row in rows] == ["complete", "complete"]
    for row in rows:
        assert row["threads"] == []
        assert row["collection_receipt"]["pagination_complete"] is True
        assert row["collection_receipt"]["thread_connection"] == {
            "hasNextPage": False,
            "fetched": 0,
            "total": 0,
            "unfiltered_timeline_total": 0,
            "pages_fetched": 1,
        }
        assert row["collection_receipt"]["request_count"] == 1
    assert graphql.calls[0][1] == {
        "owner": "acme",
        "name": "widgets",
        "number0": 7,
        "number1": 8,
    }


@pytest.mark.asyncio
async def test_unfiltered_timeline_total_does_not_create_phantom_threads() -> None:
    connection = _connection([])
    connection["totalCount"] = 37
    connection["filteredCount"] = 0
    graphql = _QueuedGraphQL([_batch_data([_pr(7, connection)])])

    row = (await _fetcher(graphql).fetch_batch([_task()]))[0]

    assert row["status"] == "complete"
    receipt = row["collection_receipt"]["thread_connection"]
    assert receipt["total"] == 0
    assert receipt["unfiltered_timeline_total"] == 37


@pytest.mark.asyncio
async def test_repository_rename_is_recorded_without_breaking_source_binding() -> None:
    data = _batch_data([_pr(7, _connection([]))])
    data["repository"]["nameWithOwner"] = "new-owner/widgets"
    graphql = _QueuedGraphQL([data])

    row = (await _fetcher(graphql).fetch_batch([_task()]))[0]

    assert row["status"] == "complete"
    assert row["repo"] == "acme/widgets"
    assert row["github_repository_name_with_owner"] == "new-owner/widgets"
    assert row["github_repository_node_id"] == "repository-node-1"


@pytest.mark.asyncio
async def test_fetcher_exhausts_thread_and_nested_comment_pagination() -> None:
    task = _task()
    first_thread = _thread(
        "thread-1",
        [_comment("comment-1")],
        comment_total=2,
        comments_have_next=True,
        comment_cursor="comment-cursor-1",
    )
    second_thread = _thread("thread-2", [_comment("comment-3")])
    graphql = _QueuedGraphQL(
        [
            _batch_data(
                [
                    _pr(
                        7,
                        _connection(
                            [first_thread],
                            total=2,
                            has_next=True,
                            cursor="timeline-cursor-1",
                        ),
                    )
                ]
            ),
            _timeline_page(7, _connection([second_thread], total=2)),
            _comment_page(
                "thread-1",
                _connection([_comment("comment-2")], total=2),
            ),
        ]
    )

    row = (await _fetcher(graphql).fetch_batch([task]))[0]

    assert row["status"] == "complete"
    assert [item["thread_id"] for item in row["threads"]] == [
        "thread-1",
        "thread-2",
    ]
    assert [
        comment["node_id"] for comment in row["threads"][0]["comments"]
    ] == ["comment-1", "comment-2"]
    receipt = row["collection_receipt"]
    assert receipt["thread_connection"] == {
        "hasNextPage": False,
        "fetched": 2,
        "total": 2,
        "unfiltered_timeline_total": 2,
        "pages_fetched": 2,
    }
    assert receipt["observed_comment_count"] == 3
    assert receipt["request_count"] == 3
    assert receipt["thread_comments"][0]["pages_fetched"] == 2
    assert [variables for _query, variables in graphql.calls[1:]] == [
        {
            "owner": "acme",
            "name": "widgets",
            "number": 7,
            "cursor": "timeline-cursor-1",
        },
        {"threadId": "thread-1", "cursor": "comment-cursor-1"},
    ]


@pytest.mark.asyncio
async def test_repeated_timeline_cursor_fails_closed() -> None:
    graphql = _QueuedGraphQL(
        [
            _batch_data(
                [
                    _pr(
                        7,
                        _connection(
                            [_thread("thread-1", [])],
                            total=3,
                            has_next=True,
                            cursor="same-cursor",
                        ),
                    )
                ]
            ),
            _timeline_page(
                7,
                _connection(
                    [_thread("thread-2", [])],
                    total=3,
                    has_next=True,
                    cursor="same-cursor",
                ),
            ),
        ]
    )

    row = (await _fetcher(graphql).fetch_batch([_task()]))[0]

    assert row["status"] == "incomplete"
    assert row["collection_receipt"]["pagination_complete"] is False
    assert "timeline_cursor_repeated" in row["collection_receipt"]["errors"]


@pytest.mark.asyncio
async def test_repeated_nested_comment_cursor_fails_closed() -> None:
    first_thread = _thread(
        "thread-1",
        [_comment("comment-1")],
        comment_total=3,
        comments_have_next=True,
        comment_cursor="same-comment-cursor",
    )
    graphql = _QueuedGraphQL(
        [
            _batch_data([_pr(7, _connection([first_thread]))]),
            _comment_page(
                "thread-1",
                _connection(
                    [_comment("comment-2")],
                    total=3,
                    has_next=True,
                    cursor="same-comment-cursor",
                ),
            ),
        ]
    )

    row = (await _fetcher(graphql).fetch_batch([_task()]))[0]

    assert row["status"] == "incomplete"
    assert row["collection_receipt"]["pagination_complete"] is False
    assert (
        "thread:thread-1:comment_cursor_repeated"
        in row["collection_receipt"]["errors"]
    )


@pytest.mark.asyncio
async def test_count_mismatch_fails_closed_even_when_page_says_complete() -> None:
    graphql = _QueuedGraphQL(
        [
            _batch_data(
                [
                    _pr(
                        7,
                        _connection(
                            [_thread("thread-1", [])],
                            total=2,
                            has_next=False,
                        ),
                    )
                ]
            )
        ]
    )

    row = (await _fetcher(graphql).fetch_batch([_task()]))[0]

    assert row["status"] == "incomplete"
    assert row["collection_receipt"]["pagination_complete"] is False
    assert "thread_count_mismatch" in row["collection_receipt"]["errors"]


@pytest.mark.asyncio
async def test_nested_comment_count_mismatch_fails_closed() -> None:
    first_thread = _thread(
        "thread-1",
        [_comment("comment-1")],
        comment_total=2,
        comments_have_next=False,
    )
    graphql = _QueuedGraphQL(
        [_batch_data([_pr(7, _connection([first_thread]))])]
    )

    row = (await _fetcher(graphql).fetch_batch([_task()]))[0]

    assert row["status"] == "incomplete"
    assert row["collection_receipt"]["pagination_complete"] is False
    assert (
        "thread:thread-1:comment_count_mismatch"
        in row["collection_receipt"]["errors"]
    )


@pytest.mark.asyncio
async def test_thread_and_comment_commit_binding_mismatch_fails_closed() -> None:
    thread = _thread(
        "thread-1",
        [_comment("comment-1", commit_id="b" * 40)],
    )
    graphql = _QueuedGraphQL([_batch_data([_pr(7, _connection([thread]))])])

    row = (await _fetcher(graphql).fetch_batch([_task()]))[0]

    assert row["status"] == "incomplete"
    assert (
        "thread:thread-1:comment:comment-1:commit_binding_mismatch"
        in row["collection_receipt"]["errors"]
    )


@pytest.mark.asyncio
async def test_invalid_commit_oid_fails_closed() -> None:
    thread = _thread("thread-1", [_comment("comment-1")])
    thread["commit"] = {"oid": "not-a-full-commit-oid"}
    graphql = _QueuedGraphQL([_batch_data([_pr(7, _connection([thread]))])])

    row = (await _fetcher(graphql).fetch_batch([_task()]))[0]

    assert row["status"] == "incomplete"
    assert (
        "thread:thread-1:commit_oid_invalid"
        in row["collection_receipt"]["errors"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "expected_error"),
    [
        (_batch_data([], repository_available=False), "repository_unavailable"),
        (_batch_data([None]), "pull_request_unavailable"),
    ],
)
async def test_repository_and_pr_unavailability_are_explicit_terminal_results(
    data: dict[str, Any], expected_error: str
) -> None:
    row = (await _fetcher(_QueuedGraphQL([data])).fetch_batch([_task()]))[0]

    assert row["status"] == "unavailable"
    assert row["threads"] == []
    assert row["collection_receipt"]["pagination_complete"] is False
    assert row["collection_receipt"]["errors"] == [expected_error]


def test_checkpoint_resumes_updates_and_exports_latest_rows_in_source_order(
    tmp_path: Path,
) -> None:
    database = tmp_path / "checkpoint.sqlite3"
    export = tmp_path / "commit_comments.jsonl"
    campaign = {"captured_at": "2025-02-03T04:05:06Z", "source": "fixture"}
    first = _task(7, ordinal=1)
    second = _task(8, ordinal=2)

    with CommitCommentCheckpoint(database) as checkpoint:
        checkpoint.bind_campaign(campaign)
        checkpoint.put_many(
            [
                _checkpoint_payload(second, "unavailable"),
                _checkpoint_payload(first, "incomplete"),
            ]
        )
        assert checkpoint.terminal_bindings() == {
            second.episode_id: second.source_row_sha256
        }

    with CommitCommentCheckpoint(database) as resumed:
        assert resumed.campaign() == {
            "db_schema_version": "pr_commit_comment_checkpoint",
            **campaign,
        }
        resumed.bind_campaign(campaign)
        resumed.put_many([_checkpoint_payload(first, "complete")])
        assert resumed.counts() == {"complete": 1, "unavailable": 1, "total": 2}
        assert resumed.terminal_bindings() == {
            first.episode_id: first.source_row_sha256,
            second.episode_id: second.source_row_sha256,
        }
        receipt = resumed.export_jsonl(export)

    rows = [json.loads(line) for line in export.read_text().splitlines()]
    assert [row["episode_id"] for row in rows] == [
        first.episode_id,
        second.episode_id,
    ]
    assert [row["status"] for row in rows] == ["complete", "unavailable"]
    assert receipt["rows"] == 2
    assert receipt["status_counts"] == {
        "complete": 1,
        "unavailable": 1,
        "total": 2,
    }
    assert receipt["sha256"] == hashlib.sha256(export.read_bytes()).hexdigest()

    changed_binding = {
        **_checkpoint_payload(first, "complete"),
        "source_pr_sha256": "changed-source-row",
    }
    with CommitCommentCheckpoint(database) as resumed:
        with pytest.raises(SourceInventoryError, match="source binding changed"):
            resumed.put_many([changed_binding])
        with pytest.raises(SourceInventoryError, match="different input"):
            resumed.bind_campaign({**campaign, "source": "different"})


@pytest.mark.asyncio
async def test_validation_deduplicates_same_principal_and_classifies_401() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        token = request.headers["authorization"].removeprefix("Bearer ")
        if token == "bad-token":
            return httpx.Response(401, json={"message": "Bad credentials"})
        remaining = 900 if token == "token-a" else 800
        return httpx.Response(
            200,
            json={
                "data": {
                    "viewer": {"login": "SameOwner"},
                    "rateLimit": {
                        "cost": 1,
                        "limit": 5_000,
                        "remaining": remaining,
                        "resetAt": "2030-01-01T00:00:00Z",
                    },
                }
            },
        )

    async with GitHubGraphQLClient(
        ["token-a", "token-b", "bad-token", "token-a"],
        requests_per_second=1_000_000,
        max_retries=0,
        transport=httpx.MockTransport(handler),
    ) as client:
        result = await client.validate()
        stats = client.stats()

    assert result == {
        "tokens_supplied": 3,
        "valid_principals": 1,
        "duplicate_principal_tokens_ignored": 1,
        "failures": {"invalid_credential": 1},
    }
    assert stats["valid_principals"] == 1
    assert stats["credentials"][0]["principal"] == "sameowner"
    serialized = json.dumps(stats)
    assert "token-a" not in serialized
    assert "token-b" not in serialized
    assert "bad-token" not in serialized


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "headers", "body", "expected_code"),
    [
        (401, {}, {"message": "Bad credentials"}, "invalid_credential"),
        (
            429,
            {"retry-after": "1"},
            {"message": "secondary rate limit"},
            "secondary_rate_limited",
        ),
    ],
)
async def test_transport_classifies_credential_and_secondary_failures(
    status_code: int,
    headers: dict[str, str],
    body: dict[str, str],
    expected_code: str,
) -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            status_code,
            headers=headers,
            json=body,
        )
    )
    async with GitHubGraphQLClient(
        ["secret-token"],
        requests_per_second=1_000_000,
        max_retries=0,
        transport=transport,
    ) as client:
        with pytest.raises(GitHubRequestError) as caught:
            await client.request("query Test { viewer { login } }", {})

    assert caught.value.code == expected_code
    assert caught.value.retryable is True
