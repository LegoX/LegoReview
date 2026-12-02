"""Message-to-snapshot recovery used by the code-aware binder."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

sys.path.insert(0, str(PROJECT_ROOT / "tests" / "unit"))

from pr_fixtures import HEAD, OLD, clean_pr, review  # noqa: E402

from scripts.pipeline.classifier_snapshot_utils import (  # noqa: E402
    message_index,
)


def _inline(cid: int, author: str, body: str, when: str, snapshot: str) -> dict:
    return {"id": cid, "author": author, "author_type": "User", "body": body,
            "created_at": when, "path": "src/io.py", "line": 3,
            "original_line": 3, "original_commit_id": snapshot,
            "commit_id": HEAD, "in_reply_to_id": None}

def _commit(oid: str, when: str) -> dict:
    return {"oid": oid, "message": "c", "author": "author",
            "committed_date": when, "additions": 1, "deletions": 0,
            "changed_files": []}

def _defect_pr() -> dict:
    """One inline objection at OLD (fixed later), one at HEAD, and a PR-level
    comment that binds to no snapshot."""

    return clean_pr(
        reviews=[
            review(1, "carol", "CHANGES_REQUESTED", OLD,
                   when="2024-01-02T09:00:00Z",
                   comments=[_inline(11, "carol", "Null check missing.",
                                     "2024-01-02T09:00:00Z", OLD)]),
            review(2, "dave", "COMMENTED", HEAD, when="2024-01-03T14:00:00Z",
                   comments=[_inline(21, "dave", "This leaks the handle.",
                                     "2024-01-03T14:00:00Z", HEAD)]),
        ],
        issue_comments=[{"id": 900, "author": "erin", "author_type": "User",
                         "body": "Docs are stale.",
                         "created_at": "2024-01-04T00:00:00Z"}],
        commits=[_commit(OLD, "2024-01-01T12:00:00Z"),
                 _commit(HEAD, "2024-01-03T00:00:00Z")],
    )

def test_message_index_recovers_each_message_snapshot() -> None:
    snaps = {m["actor"]: m["snapshot"] for m in message_index(_defect_pr()).values()}
    assert snaps["carol"] == OLD           # original_commit_id, not commit_id
    assert snaps["dave"] == HEAD
    assert snaps["erin"] is None
