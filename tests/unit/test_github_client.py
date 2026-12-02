from __future__ import annotations

from typing import Any

import pytest

from lego_review.github.client import (
    GITHUB_COLLECTION_RECEIPT_SCHEMA_VERSION,
    GitHubClient,
    _connection_page_info,
    _nested_connection_page_info,
    github_collection_receipt,
)


def test_collection_page_info_never_defaults_missing_proof_to_complete() -> None:
    missing = {"hasNextPage": None, "fetched": None, "total": None}

    assert _connection_page_info(None) == missing
    assert _connection_page_info({"nodes": [], "totalCount": 0}) == {
        "hasNextPage": None,
        "fetched": 0,
        "total": 0,
    }
    assert _nested_connection_page_info([{"comments": {}}], "comments") == missing


def test_nested_comment_page_info_is_aggregated_into_the_source_receipt() -> None:
    nested = _nested_connection_page_info(
        [
            {
                "comments": {
                    "nodes": [{"id": 1}, {"id": 2}],
                    "totalCount": 2,
                    "pageInfo": {"hasNextPage": False},
                }
            },
            {
                "comments": {
                    "nodes": [{"id": 3}],
                    "totalCount": 4,
                    "pageInfo": {"hasNextPage": True},
                }
            },
        ],
        "comments",
    )
    receipt = github_collection_receipt({"review_thread_comments": nested})

    assert nested == {"hasNextPage": True, "fetched": 3, "total": 6}
    assert receipt == {
        "schema_version": GITHUB_COLLECTION_RECEIPT_SCHEMA_VERSION,
        "collections": {"review_thread_comments": nested},
    }


def _connection(
    nodes: list[dict[str, Any]],
    *,
    total: int,
    has_next: bool = False,
    cursor: str | None = None,
) -> dict[str, Any]:
    return {
        "totalCount": total,
        "nodes": nodes,
        "pageInfo": {"hasNextPage": has_next, "endCursor": cursor},
    }


def _review_comment(comment_id: int) -> dict[str, Any]:
    return {
        "databaseId": comment_id,
        "body": f"comment {comment_id}",
        "path": "src/value.py",
        "line": comment_id,
        "originalLine": comment_id,
        "startLine": None,
        "diffHunk": "@@ -1 +1 @@",
        "originalCommit": {"oid": "a" * 40},
        "commit": {"oid": "b" * 40},
        "createdAt": "2024-01-01T00:00:00Z",
        "author": {"login": "reviewer"},
        "outdated": False,
        "replyTo": None,
    }


def _review(node_id: str, database_id: int, comments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": node_id,
        "databaseId": database_id,
        "author": {"login": f"reviewer-{database_id}"},
        "state": "COMMENTED",
        "body": f"review {database_id}",
        "submittedAt": "2024-01-01T00:00:00Z",
        "commit": {"oid": "b" * 40},
        "comments": comments,
    }


def _thread(node_id: str, comments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": node_id,
        "isResolved": False,
        "isOutdated": False,
        "comments": comments,
    }


def _commit(oid: str) -> dict[str, Any]:
    return {
        "commit": {
            "oid": oid,
            "message": f"commit {oid[0]}",
            "committedDate": "2024-01-01T00:00:00Z",
            "author": {"user": {"login": "author"}, "name": "Author"},
            "additions": 1,
            "deletions": 1,
            "changedFilesIfAvailable": 1,
        }
    }


def _issue_comment(comment_id: int) -> dict[str, Any]:
    return {
        "databaseId": comment_id,
        "author": {"login": "commenter"},
        "body": f"issue comment {comment_id}",
        "createdAt": "2024-01-01T00:00:00Z",
    }


def _force_push_commit(
    oid: str, *, message: str, subject: str, login: str | None, name: str
) -> dict[str, Any]:
    return {
        "oid": oid,
        "message": message,
        "messageHeadline": subject,
        "committedDate": "2024-01-01T00:00:00Z",
        "author": {
            "user": {"login": login} if login is not None else None,
            "name": name,
        },
    }


def _pr(connections: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "number": 7,
        "title": "Pagination",
        "body": "",
        "url": "https://github.com/org/repo/pull/7",
        "state": "OPEN",
        "merged": False,
        "mergedAt": None,
        "createdAt": "2024-01-01T00:00:00Z",
        "closedAt": None,
        "additions": 1,
        "deletions": 1,
        "changedFiles": 1,
        "baseRefOid": "a" * 40,
        "headRefOid": "b" * 40,
        "author": {"login": "author"},
        "mergedBy": None,
        **connections,
    }


def _complete_empty_connections() -> dict[str, dict[str, Any]]:
    return {
        field: _connection([], total=0)
        for field in (
            "labels",
            "commits",
            "reviews",
            "reviewThreads",
            "comments",
            "timelineItems",
        )
    }


@pytest.mark.parametrize(
    "query",
    [
        GitHubClient.PR_LIFECYCLE_QUERY,
        GitHubClient.COMPLETE_PR_LIFECYCLE_QUERY,
        GitHubClient.PR_CONNECTION_PAGE_QUERY,
    ],
)
def test_lifecycle_queries_request_force_push_transition_details(query: str) -> None:
    compact = " ".join(query.split())

    assert compact.count("... on HeadRefForcePushedEvent {") == 1
    assert "... on HeadRefForcePushedEvent { id actor { login } createdAt" in compact
    assert "ref { id name prefix }" in compact
    assert compact.count("messageHeadline") >= 2
    assert compact.count("author { user { login } name }") >= 2
    assert "beforeCommit { oid message messageHeadline committedDate" in compact
    assert "afterCommit { oid message messageHeadline committedDate" in compact


@pytest.mark.asyncio
async def test_parse_force_push_event_preserves_complete_transition() -> None:
    before_message = "Before subject\n\nFull before body."
    after_message = "After subject\n\nFull after body."
    event = {
        "__typename": "HeadRefForcePushedEvent",
        "id": "force-push-node",
        "actor": {"login": "pusher"},
        "createdAt": "2024-01-02T03:04:05Z",
        "ref": {"id": "ref-node", "name": "feature", "prefix": "refs/heads/"},
        "beforeCommit": _force_push_commit(
            "a" * 40,
            message=before_message,
            subject="Before subject",
            login="before-author",
            name="Before Author",
        ),
        "afterCommit": _force_push_commit(
            "b" * 40,
            message=after_message,
            subject="After subject",
            login=None,
            name="After Author",
        ),
    }
    connections = _complete_empty_connections()
    connections["timelineItems"] = _connection([event], total=1)
    client = GitHubClient(token="test")
    try:
        parsed = client._parse_pr("org/repo", _pr(connections))
    finally:
        await client.close()

    parsed_event = parsed.timeline_events[0]
    assert parsed_event.event_type == "HeadRefForcePushedEvent"
    assert parsed_event.actor == "pusher"
    assert parsed_event.details == {
        "id": "force-push-node",
        "ref": {
            "id": "ref-node",
            "name": "feature",
            "prefix": "refs/heads/",
            "qualified_name": "refs/heads/feature",
        },
        "before_commit": {
            "oid": "a" * 40,
            "message": before_message,
            "subject": "Before subject",
            "committed_date": "2024-01-01T00:00:00Z",
            "author": {"login": "before-author", "name": "Before Author"},
        },
        "after_commit": {
            "oid": "b" * 40,
            "message": after_message,
            "subject": "After subject",
            "committed_date": "2024-01-01T00:00:00Z",
            "author": {"name": "After Author"},
        },
    }


@pytest.mark.asyncio
async def test_parse_force_push_event_accepts_null_and_legacy_payloads() -> None:
    events = [
        {
            "__typename": "HeadRefForcePushedEvent",
            "actor": {"login": "legacy-pusher"},
            "createdAt": "2024-01-01T00:00:00Z",
        },
        {
            "__typename": "HeadRefForcePushedEvent",
            "id": None,
            "actor": None,
            "createdAt": "2024-01-02T00:00:00Z",
            "ref": None,
            "beforeCommit": None,
            "afterCommit": None,
        },
    ]
    connections = _complete_empty_connections()
    connections["timelineItems"] = _connection(events, total=2)
    client = GitHubClient(token="test")
    try:
        parsed = client._parse_pr("org/repo", _pr(connections))
    finally:
        await client.close()

    assert [event.details for event in parsed.timeline_events] == [{}, {}]
    assert [event.actor for event in parsed.timeline_events] == ["legacy-pusher", ""]


@pytest.mark.asyncio
async def test_paginated_exhausts_top_level_and_nested_cursor_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = GitHubClient(token="test")
    initial = _pr(
        {
            "labels": _connection(
                [{"name": "first"}], total=2, has_next=True, cursor="label:1"
            ),
            "commits": _connection(
                [_commit("a" * 40)], total=3, has_next=True, cursor="commit:1"
            ),
            "reviews": _connection(
                [
                    _review(
                        "review:1",
                        1,
                        _connection(
                            [_review_comment(11)],
                            total=2,
                            has_next=True,
                            cursor="review-comment:1",
                        ),
                    )
                ],
                total=2,
                has_next=True,
                cursor="review:1",
            ),
            "reviewThreads": _connection(
                [
                    _thread(
                        "thread:1",
                        _connection(
                            [_review_comment(21)],
                            total=2,
                            has_next=True,
                            cursor="thread-comment:1",
                        ),
                    )
                ],
                total=2,
                has_next=True,
                cursor="thread:1",
            ),
            "comments": _connection(
                [_issue_comment(31)], total=2, has_next=True, cursor="issue:1"
            ),
            "timelineItems": _connection(
                [
                    {
                        "__typename": "ClosedEvent",
                        "actor": {"login": "closer"},
                        "createdAt": "2024-01-01T00:00:00Z",
                    }
                ],
                total=2,
                has_next=True,
                cursor="timeline:1",
            ),
        }
    )
    top_page = _pr(
        {
            "labels": _connection([{"name": "second"}], total=2),
            "commits": _connection(
                [_commit("b" * 40)], total=3, has_next=True, cursor="commit:2"
            ),
            "reviews": _connection(
                [_review("review:2", 2, _connection([], total=0))], total=2
            ),
            "reviewThreads": _connection(
                [_thread("thread:2", _connection([], total=0))], total=2
            ),
            "comments": _connection([_issue_comment(32)], total=2),
            "timelineItems": _connection(
                [
                    {
                        "__typename": "ReadyForReviewEvent",
                        "actor": {"login": "author"},
                        "createdAt": "2024-01-01T00:01:00Z",
                    }
                ],
                total=2,
            ),
        }
    )
    calls: list[str] = []

    async def graphql(query: str, variables: dict | None = None) -> dict[str, Any]:
        calls.append(query)
        if query == client.COMPLETE_PR_LIFECYCLE_QUERY:
            return {"repository": {"pullRequest": initial}}
        if query == client.PR_CONNECTION_PAGE_QUERY:
            assert variables is not None
            if variables["commitsCursor"] == "commit:1":
                assert all(
                    variables[f"fetch{suffix}"]
                    for suffix in (
                        "Labels",
                        "Commits",
                        "Reviews",
                        "ReviewThreads",
                        "Comments",
                        "TimelineItems",
                    )
                )
                return {"repository": {"pullRequest": top_page}}
            assert variables["commitsCursor"] == "commit:2"
            assert variables["fetchCommits"] is True
            assert all(
                variables[f"fetch{suffix}"] is False
                for suffix in (
                    "Labels",
                    "Reviews",
                    "ReviewThreads",
                    "Comments",
                    "TimelineItems",
                )
            )
            return {
                "repository": {
                    "pullRequest": {
                        "number": 7,
                        "commits": _connection([_commit("c" * 40)], total=3),
                    }
                }
            }
        if query == client.REVIEW_COMMENTS_PAGE_QUERY:
            return {
                "node": {
                    "id": "review:1",
                    "comments": _connection([_review_comment(12)], total=2),
                }
            }
        if query == client.REVIEW_THREAD_COMMENTS_PAGE_QUERY:
            return {
                "node": {
                    "id": "thread:1",
                    "comments": _connection([_review_comment(22)], total=2),
                }
            }
        raise AssertionError("unexpected GraphQL query")

    monkeypatch.setattr(client, "graphql", graphql)
    try:
        pr_data, page_info = await client.fetch_complete_pr_lifecycle("org", "repo", 7)
    finally:
        await client.close()

    assert pr_data is not None
    assert len(calls) == 5
    assert pr_data.labels == ["first", "second"]
    assert [commit.oid for commit in pr_data.commits] == [
        "a" * 40,
        "b" * 40,
        "c" * 40,
    ]
    assert [commit.changed_files_count for commit in pr_data.commits] == [1, 1, 1]
    assert [review.id for review in pr_data.reviews] == [1, 2]
    assert [comment.id for comment in pr_data.reviews[0].comments] == [11, 12]
    assert [thread.id for thread in pr_data.review_threads] == [
        "thread:1",
        "thread:2",
    ]
    assert [comment.id for comment in pr_data.review_threads[0].comments] == [21, 22]
    assert [comment.id for comment in pr_data.issue_comments] == [31, 32]
    assert len(pr_data.timeline_events) == 2
    assert page_info["commits"] == {
        "hasNextPage": False,
        "fetched": 3,
        "total": 3,
    }
    assert all(
        page_info[field] == {"hasNextPage": False, "fetched": 2, "total": 2}
        for field in (
            "labels",
            "reviews",
            "reviewThreads",
            "comments",
            "timelineItems",
            "review_comments",
            "review_thread_comments",
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing_cursor", "request_error"])
async def test_paginated_top_level_pagination_failure_is_receipt_fail_closed(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    client = GitHubClient(token="test")
    connections = _complete_empty_connections()
    connections["commits"] = _connection(
        [_commit("a" * 40)],
        total=2,
        has_next=True,
        cursor=None if failure == "missing_cursor" else "commit:1",
    )
    initial = _pr(connections)
    calls = 0

    async def graphql(query: str, variables: dict | None = None) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if query == client.COMPLETE_PR_LIFECYCLE_QUERY:
            return {"repository": {"pullRequest": initial}}
        raise RuntimeError("pagination failed")

    monkeypatch.setattr(client, "graphql", graphql)
    try:
        pr_data, page_info = await client.fetch_complete_pr_lifecycle("org", "repo", 7)
    finally:
        await client.close()

    assert pr_data is not None
    assert len(pr_data.commits) == 1
    assert page_info["commits"] == {
        "hasNextPage": None,
        "fetched": 1,
        "total": 2,
    }
    assert calls == (1 if failure == "missing_cursor" else 2)


@pytest.mark.asyncio
async def test_paginated_nested_page_parent_mismatch_is_receipt_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = GitHubClient(token="test")
    connections = _complete_empty_connections()
    connections["reviews"] = _connection(
        [
            _review(
                "review:1",
                1,
                _connection(
                    [_review_comment(11)],
                    total=2,
                    has_next=True,
                    cursor="review-comment:1",
                ),
            )
        ],
        total=1,
    )
    initial = _pr(connections)

    async def graphql(query: str, variables: dict | None = None) -> dict[str, Any]:
        if query == client.COMPLETE_PR_LIFECYCLE_QUERY:
            return {"repository": {"pullRequest": initial}}
        if query == client.REVIEW_COMMENTS_PAGE_QUERY:
            return {
                "node": {
                    "id": "review:wrong",
                    "comments": _connection([_review_comment(12)], total=2),
                }
            }
        raise AssertionError("unexpected GraphQL query")

    monkeypatch.setattr(client, "graphql", graphql)
    try:
        pr_data, page_info = await client.fetch_complete_pr_lifecycle("org", "repo", 7)
    finally:
        await client.close()

    assert pr_data is not None
    assert [comment.id for comment in pr_data.reviews[0].comments] == [11]
    assert page_info["reviews"] == {
        "hasNextPage": False,
        "fetched": 1,
        "total": 1,
    }
    assert page_info["review_comments"] == {
        "hasNextPage": None,
        "fetched": None,
        "total": None,
    }
