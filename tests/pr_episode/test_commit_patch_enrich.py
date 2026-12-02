"""Tests for resumable commit file/patch sidecar collection."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from lego_review.pr_episode.commit_patch_enrich import (
    SIDECAR_SCHEMA_VERSION,
    CommitPatchCheckpoint,
    CommitPatchFetcher,
    CommitTarget,
    GitHubRESTClient,
    SourceInventoryError,
    attach_commit_patch_checkpoint,
    scan_commit_source,
    verify_handoff,
)
from lego_review.pr_episode.github_enrich import ENRICHMENT_FIELD

SHA = "a" * 40
PARENT = "b" * 40


def _pr(number: int) -> dict:
    return {
        "repo": "acme/widgets",
        "number": number,
        "commits": [
            {
                "oid": SHA,
                "message": "Fix the worker",
                "committed_date": "2026-01-01T00:00:00Z",
            }
        ],
    }


def _source(path: Path) -> tuple[list[dict], list[bytes]]:
    rows = [_pr(1), _pr(2)]
    lines = [
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        for row in rows
    ]
    path.write_bytes(b"".join(lines))
    return rows, lines


def test_scan_deduplicates_commits_and_verifies_exact_handoff(tmp_path: Path) -> None:
    source = tmp_path / "accepted.jsonl"
    _, lines = _source(source)
    inventory = scan_commit_source(source)

    assert inventory.selected_rows == 2
    assert inventory.commit_references == 2
    assert len(inventory.tasks) == 1
    assert inventory.tasks[0].target_id.endswith(SHA)
    assert inventory.prs[0].source_row_sha256 == hashlib.sha256(lines[0]).hexdigest()

    handoff = tmp_path / "handoff.json"
    handoff.write_text(
        json.dumps(
            {
                "canonical_pr_episode_input": {
                    "rows": 2,
                    "size_bytes": source.stat().st_size,
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                }
            }
        ),
        encoding="utf-8",
    )
    verify_handoff(inventory, handoff)

    prefix = scan_commit_source(source, max_prs=1)
    assert prefix.full_file_scanned is False
    with pytest.raises(SourceInventoryError, match="prefix canary"):
        verify_handoff(prefix, handoff)


@pytest.mark.asyncio
async def test_fetches_paginated_files_without_persisting_token() -> None:
    secret = "github_pat_do_not_persist"
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {secret}"
        page = int(request.url.params.get("page", "2"))
        calls.append(page)
        if page == 1:
            return httpx.Response(
                200,
                headers={
                    "Link": (
                        f"<https://api.github.test/repos/acme/widgets/commits/{SHA}"
                        '?per_page=100&page=2>; rel="next"'
                    ),
                    "X-RateLimit-Remaining": "4998",
                    "X-RateLimit-Reset": "1900000000",
                    "X-GitHub-Request-Id": "page-one",
                },
                json={
                    "sha": SHA,
                    "commit": {
                        "message": "Fix the worker",
                        "author": {
                            "name": "Author",
                            "email": "author@example.test",
                            "date": "2026-01-01T00:00:00Z",
                        },
                        "committer": {
                            "name": "Author",
                            "email": "author@example.test",
                            "date": "2026-01-01T00:00:00Z",
                        },
                        "tree": {"sha": "c" * 40},
                        "comment_count": 0,
                    },
                    "author": {"login": "author"},
                    "committer": {"login": "author"},
                    "parents": [{"sha": PARENT}],
                    "stats": {"additions": 4, "deletions": 1, "total": 5},
                    "files": [
                        {
                            "filename": "src/worker.py",
                            "status": "modified",
                            "additions": 3,
                            "deletions": 1,
                            "changes": 4,
                            "patch": "@@ -1 +1 @@\n-old\n+new",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            headers={"X-GitHub-Request-Id": "page-two"},
            json={
                "sha": SHA,
                "commit": {},
                "parents": [{"sha": PARENT}],
                "files": [
                    {
                        "filename": "assets/logo.bin",
                        "status": "modified",
                        "additions": 1,
                        "deletions": 0,
                        "changes": 1,
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(
        transport=transport,
        headers={"Accept": "application/vnd.github+json"},
    )
    async with GitHubRESTClient(
        [secret],
        api_base="https://api.github.test",
        client=client,
        concurrency=1,
        requests_per_second=1_000,
    ) as github:
        fetcher = CommitPatchFetcher(
            github,
            captured_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        )
        target = CommitTarget(repo="acme/widgets", sha=SHA, first_source_ordinal=1)
        result = await fetcher.fetch(target)
    await client.aclose()

    assert calls == [1, 2]
    assert result["status"] == "partial"
    assert result["parents"] == [PARENT]
    assert result["completeness"]["file_list"] == "complete"
    assert result["completeness"]["patches"] == "partial"
    assert result["completeness"]["missing_patch_count"] == 1
    assert [item["path"] for item in result["files"]] == [
        "src/worker.py",
        "assets/logo.bin",
    ]
    assert secret not in json.dumps(result)


def test_checkpoint_resume_and_exact_pr_attachment(tmp_path: Path) -> None:
    source = tmp_path / "accepted.jsonl"
    rows, _ = _source(source)
    inventory = scan_commit_source(source)
    target = inventory.tasks[0]
    payload = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "target_id": target.target_id,
        "repo": target.repo,
        "sha": target.sha,
        "first_source_ordinal": target.first_source_ordinal,
        "captured_at": "2026-01-02T00:00:00Z",
        "status": "complete",
        "parents": [PARENT],
        "stats": {"additions": 1, "deletions": 1, "total": 2},
        "commit": {"message": "Fix the worker"},
        "files": [
            {
                "path": "src/worker.py",
                "previous_path": None,
                "status": "modified",
                "additions": 1,
                "deletions": 1,
                "changes": 2,
                "patch": "@@ patch",
                "patch_available": True,
            }
        ],
        "completeness": {
            "overall": "complete",
            "commit_metadata": "complete",
            "parents": "complete",
            "file_list": "complete",
            "patches": "complete",
            "pagination_complete": True,
            "pages_fetched": 1,
            "observed_file_count": 1,
            "missing_patch_count": 0,
            "possibly_truncated_at_github_limit": False,
            "errors": [],
        },
        "request_receipts": [],
    }
    database = tmp_path / "checkpoint.sqlite3"
    campaign = {"schema_version": "campaign", "source": inventory.binding()}
    with CommitPatchCheckpoint(database) as checkpoint:
        checkpoint.bind_campaign(campaign)
        checkpoint.bind_source_index(inventory.prs)
        assert checkpoint.put_many([payload]) == 1
        assert checkpoint.terminal_target_ids() == {target.target_id}

        source_pr = {
            **rows[0],
            "_source_sha256": inventory.prs[0].source_row_sha256,
        }
        enriched = attach_commit_patch_checkpoint(source_pr, checkpoint)
        commit = enriched[ENRICHMENT_FIELD]["commits"][SHA]
        assert commit["files"][0]["path"] == "src/worker.py"
        assert commit["completeness"]["patches"] == "complete"

        wrong = {**source_pr, "_source_sha256": "0" * 64}
        with pytest.raises(SourceInventoryError, match="row hash mismatch"):
            attach_commit_patch_checkpoint(wrong, checkpoint)

        export = checkpoint.export_jsonl(tmp_path / "commits.jsonl")
        assert export["rows"] == 1
        assert export["status_counts"]["complete"] == 1

    with CommitPatchCheckpoint(database) as checkpoint:
        checkpoint.bind_campaign(campaign)
        checkpoint.bind_source_index(inventory.prs)
        assert checkpoint.terminal_target_ids() == {target.target_id}
        with pytest.raises(SourceInventoryError, match="different source"):
            checkpoint.bind_campaign({"schema_version": "different"})
