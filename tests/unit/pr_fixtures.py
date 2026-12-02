"""One small pull request that exercises every clean-route label.

Shared by the renderer and verifier tests so that a change to the fixture
changes both readings of it. It is deliberately minimal: two approvals at the
final head (one with words, one without), one at an older head, one by the
author, one by a bot, one inline objection at the head, one PR-level comment
that carries no snapshot at all.
"""

from __future__ import annotations

from typing import Any

HEAD = "e7bdddd9c9c4b9f4f44420f3c7eeaef44f0c82ff"
OLD = "0123456789abcdef0123456789abcdef01234567"

CALLBACK_CARD: dict[str, Any] = {
    "schema_version": "unsupported_callback_schema",
    "collected_at": "2024-08-01T00:00:00Z",
    "horizon_days": 180,
    "timeline_complete": True,
    "omitted_callback_count": 0,
    "callbacks": [{
        "callback_id": "cb-1",
        "occurred_at": "2024-02-01T00:00:00Z",
        "issue_repo": "owner/repo",
        "issue_number": 42,
        "issue_url": "https://example.test/issues/42",
        "title_verbatim": "Regression after #7",
        "body_verbatim": ("Since #7 merged the handle leaks and the daemon "
                          "dies.\n\nSteps: run it."),
        "reference_texts_verbatim": [
            "Since #7 merged the handle leaks and the daemon dies."],
        "same_repository": True,
        "body_truncated": False,
        "reference_texts_truncated": False,
    }],
}


def review(rid: int, author: str, state: str, commit: str, body: str = "",
           *, author_type: str = "User", when: str = "2024-01-02T00:00:00Z",
           comments: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"id": rid, "author": author, "author_type": author_type,
            "state": state, "commit_id": commit, "submitted_at": when,
            "body": body, "comments": comments or []}


def clean_pr(**extra: Any) -> dict[str, Any]:
    pr: dict[str, Any] = {
        "repo": "owner/repo", "number": 7, "title": "Example",
        "author": "author", "created_at": "2024-01-01T00:00:00Z",
        "head_commit": HEAD, "base_commit": "b" * 40,
        "merged": True, "merged_at": "2024-01-05T00:00:00Z", "state": "MERGED",
        "additions": 1, "deletions": 0, "changed_files": 1,
        "labels": [], "languages": [], "url": "https://example.test/pull/7",
        "reviews": [
            review(1, "alice", "APPROVED", HEAD, "Looks good to me, merging.",
                   when="2024-01-03T10:00:00Z"),
            review(2, "bob", "APPROVED", HEAD, when="2024-01-03T11:00:00Z"),
            review(3, "carol", "APPROVED", OLD, "LGTM",
                   when="2024-01-02T09:00:00Z"),
            review(4, "author", "APPROVED", HEAD, "self-approving",
                   when="2024-01-03T12:00:00Z"),
            review(5, "coderabbitai[bot]", "COMMENTED", HEAD,
                   "**Actionable comments posted: 0**", author_type="Bot",
                   when="2024-01-03T13:00:00Z"),
            review(6, "dave", "COMMENTED", HEAD, when="2024-01-03T14:00:00Z",
                   comments=[{
                       "id": 61, "author": "dave", "author_type": "User",
                       "body": "This leaks the handle.",
                       "created_at": "2024-01-03T14:00:00Z",
                       "path": "src/io.py", "line": 12, "original_line": 12,
                       "original_commit_id": HEAD, "commit_id": HEAD,
                       "in_reply_to_id": None}]),
        ],
        "review_threads": [],
        "issue_comments": [{
            "id": 900, "author": "erin", "author_type": "User",
            "body": "Great work", "created_at": "2024-01-04T00:00:00Z"}],
        "commits": [{
            "oid": HEAD, "message": "final", "author": "author",
            "committed_date": "2024-01-02T00:00:00Z",
            # A list, as the frozen pool records it (empty on every row seen).
            "additions": 1, "deletions": 0, "changed_files": []}],
        "timeline_events": [],
    }
    pr.update(extra)
    return pr


REVERT_CARDS: dict[str, Any] = {
    "schema_version": "post_merge_issue_callbacks",
    "collected_at": "2024-08-01T00:00:00Z",
    "horizon_days": 180,
    "observed_through": "2024-07-30T00:00:00Z",
    "observed_days": 180,
    "horizon_matured": True,
    "timeline_complete": True,
    "timeline_errors": [],
    "omitted_callback_count": 0,
    "card_kinds": {"issue": 0, "revert_pull_request": 1, "revert_commit": 1},
    "merged_revert_count": 2,
    "callbacks": [{
        "kind": "revert_pull_request",
        "callback_id": "rp-1",
        "occurred_at": "2024-02-03T00:00:00Z",
        "pull_repo": "owner/repo",
        "pull_number": 50,
        "pull_url": "https://example.test/pull/50",
        "revert_merged": True,
        "revert_merged_at": "2024-02-04T00:00:00Z",
        "revert_state": "MERGED",
        "title_verbatim": "Revert \"Add handle cache (#7)\"",
        "body_verbatim": "Reverts owner/repo#7\n\nThe daemon dies under load.",
        "reference_texts_verbatim": ["Reverts owner/repo#7"],
        "same_repository": True,
        "body_truncated": False,
        "reference_texts_truncated": False,
    }, {
        "kind": "revert_commit",
        "callback_id": "rc-1",
        "occurred_at": "2024-02-05T00:00:00Z",
        "commit_repo": "owner/repo",
        "commit_oid": "0123456789abcdef0123456789abcdef01234567",
        "commit_url": "https://example.test/commit/0123456",
        "committed_at": "2024-02-05T00:00:00Z",
        "is_direct_reference": True,
        "title_verbatim": "Revert \"Add handle cache (#7)\"",
        "body_verbatim": "Revert \"Add handle cache (#7)\"\n\nThis reverts commit abc.",
        "reference_texts_verbatim": ["Revert \"Add handle cache (#7)\""],
        "same_repository": True,
        "body_truncated": False,
        "reference_texts_truncated": False,
    }],
}
