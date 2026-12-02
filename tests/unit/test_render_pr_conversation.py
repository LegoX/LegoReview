"""Snapshot numbering of the PR conversation renderer.

A commit becomes a reviewed snapshot when any review or comment targeted it
-- the PR author's own included (self-review is normal), and review bots'.
The final head is always the last row.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.pipeline.render_pr_conversation import (  # noqa: E402
    Context,
    order_snapshots,
)

A, B, C, HEAD = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)


def _pr(reviews: list[dict], threads: list[dict] | None = None) -> dict:
    return {"author": "alice", "head_commit": HEAD, "reviews": reviews,
            "review_threads": threads or []}


def _review(author: str, sha: str, when: str, comments: list[dict] | None = None,
            author_type: str = "User") -> dict:
    return {"author": author, "author_type": author_type, "commit_id": sha,
            "submitted_at": when, "state": "COMMENTED", "comments": comments or []}


def _comment(author: str, sha: str, when: str) -> dict:
    return {"author": author, "original_commit_id": sha, "created_at": when}


def sids(pr: dict) -> list[tuple[str, str]]:
    return [(s.sid, s.sha) for s in order_snapshots(pr, Context())]


def test_reviewer_comments_order_snapshots_and_head_is_last() -> None:
    pr = _pr([_review("bob", B, "2026-01-02T00:00:00Z"),
              _review("carol", A, "2026-01-01T00:00:00Z")])
    assert sids(pr) == [("S1", A), ("S2", B), ("S3", HEAD)]


def test_the_authors_own_comments_make_snapshots_too() -> None:
    pr = _pr([_review("bob", A, "2026-01-01T00:00:00Z"),
              # the author answers in the thread from a later commit
              _review("alice", B, "2026-01-02T00:00:00Z",
                      [_comment("alice", B, "2026-01-02T00:00:00Z")])],
             threads=[{"comments": [_comment("alice", C, "2026-01-03T00:00:00Z")]}])
    assert sids(pr) == [("S1", A), ("S2", B), ("S3", C), ("S4", HEAD)]


def test_an_author_self_review_can_be_s1() -> None:
    pr = _pr([_review("alice", A, "2026-01-01T00:00:00Z"),
              _review("bob", B, "2026-01-02T00:00:00Z")])
    assert sids(pr)[0] == ("S1", A)


def test_a_review_bot_counts_as_a_reviewer() -> None:
    pr = _pr([_review("coderabbitai[bot]", A, "2026-01-01T00:00:00Z",
                      author_type="Bot")])
    assert sids(pr) == [("S1", A), ("S2", HEAD)]


def test_a_head_reviewed_first_is_s1() -> None:
    pr = _pr([_review("bob", HEAD, "2026-01-01T00:00:00Z")])
    assert sids(pr) == [("S1", HEAD)]
