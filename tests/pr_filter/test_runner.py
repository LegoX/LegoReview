from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from lego_review.github.client import github_collection_receipt
from lego_review.pr_filter.cli import main
from lego_review.pr_filter.gate import (
    COMPLETE_EVIDENCE_FILTER_POLICY,
    QUORUM_FILTER_POLICY,
    FilterPolicy,
)
from lego_review.pr_filter.runner import (
    FilterRunError,
    expand_inputs,
    run_filter,
    verify_output,
)

HEAD = "b" * 40


def _pr(number: int, *, active: bool, receipt: bool) -> dict:
    comment = {
        "id": number * 10,
        "body": "This branch returns the wrong value for empty inputs.",
        "author": "reviewer",
        "created_at": "2026-01-01T01:00:00Z",
        "in_reply_to_id": None,
        "path": "src/value.py",
        "line": 4,
        "commit_id": HEAD,
        "original_commit_id": HEAD,
        "is_outdated": False,
    }
    review = {
        "id": number * 100,
        "author": "reviewer",
        "author_type": "User",
        "state": "COMMENTED",
        "body": "",
        "submitted_at": "2026-01-01T01:00:00Z",
        "commit_id": HEAD,
        "comments": [deepcopy(comment)],
    }
    thread = {
        "id": f"thread-{number}",
        "is_resolved": active,
        "is_outdated": False,
        "comments": [comment],
    }
    value = {
        "repo": "acme/widgets",
        "number": number,
        "url": f"https://github.com/acme/widgets/pull/{number}",
        "title": "Fix widget",
        "body": "",
        "author": "author",
        "state": "MERGED",
        "merged": True,
        "created_at": "2026-01-01T00:00:00Z",
        "merged_at": "2026-01-02T00:00:00Z",
        "base_commit": "0" * 40,
        "head_commit": HEAD,
        "commits": [],
        "reviews": [review],
        "review_threads": [thread],
        "issue_comments": [],
        "timeline_events": [],
        "languages": ["Python"],
        "labels": [],
    }
    if receipt:
        value["_crv2_github_collection_receipt"] = github_collection_receipt(
            {
                "reviews": {"hasNextPage": False, "fetched": 1, "total": 1},
                "review_comments": {
                    "hasNextPage": False,
                    "fetched": 1,
                    "total": 1,
                },
                "reviewThreads": {
                    "hasNextPage": False,
                    "fetched": 1,
                    "total": 1,
                },
                "review_thread_comments": {
                    "hasNextPage": False,
                    "fetched": 1,
                    "total": 1,
                },
                "comments": {"hasNextPage": False, "fetched": 0, "total": 0},
            }
        )
    return value


def _clean_candidate_pr(number: int, *, approver_count: int) -> dict:
    value = _pr(number, active=False, receipt=False)
    value["reviews"] = [
        {
            "id": number * 100 + index,
            "author": f"approver-{index}",
            "author_type": "User",
            "state": "APPROVED",
            "body": "",
            "submitted_at": f"2026-01-01T0{index + 1}:00:00Z",
            "commit_id": HEAD,
            "comments": [],
        }
        for index in range(approver_count)
    ]
    value["review_threads"] = []
    return value


def _write_rows(path: Path, rows: list[object | str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            if isinstance(row, str):
                handle.write(row + "\n")
            else:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_runner_partitions_rows_and_verifies_receipts(tmp_path: Path) -> None:
    ready = _pr(1, active=True, receipt=True)
    rejected = _pr(2, active=False, receipt=True)
    accepted_without_receipt = _pr(3, active=True, receipt=False)
    source = tmp_path / "input.jsonl"
    _write_rows(source, [ready, rejected, accepted_without_receipt, ready, "{broken"])
    output = tmp_path / "filtered"

    manifest = run_filter(
        inputs=[source],
        output=output,
        policy=FilterPolicy(policy_version=QUORUM_FILTER_POLICY),
        progress_every=100,
        progress=lambda _message: None,
        created_at=datetime(2026, 1, 3, tzinfo=timezone.utc),
    )

    assert manifest["counts"] == {
        "active_defect": 2,
        "activity_removed": 1,
        "clean_quorum": 0,
        "duplicate_rows": 1,
        "episode_ready": 2,
        "has_qualifying_defect_source": 3,
        "input_rows": 5,
        "invalid_rows": 1,
        "quality_accepted": 2,
        "quality_rejected": 1,
        "refetch_required": 0,
        "supervisory_candidates": 3,
        "unique_prs": 3,
    }
    assert [row["number"] for row in _read_jsonl(output / "accepted.jsonl")] == [
        1,
        3,
    ]
    assert [row["number"] for row in _read_jsonl(output / "episode_input.jsonl")] == [
        1,
        3,
    ]
    assert len(_read_jsonl(output / "decisions.jsonl")) == 3
    assert len(_read_jsonl(output / "rejected.jsonl")) == 1
    assert len(_read_jsonl(output / "refetch_required.jsonl")) == 0
    assert len(_read_jsonl(output / "invalid.jsonl")) == 1
    assert len(_read_jsonl(output / "duplicates.jsonl")) == 1
    assert verify_output(output)["counts"] == manifest["counts"]
    # The canonical handoff is plain JSONL of accepted rows; the classifier line
    # consumes it directly (`prepare_classifier_corpus.py --pool ...`).
    accepted = _read_jsonl(output / "episode_input.jsonl")
    assert [(row["repo"], row["number"]) for row in accepted] == [
        ("acme/widgets", 1),
        ("acme/widgets", 3),
    ]


def test_candidate_receipts_record_one_and_two_approver_candidate_profiles(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.jsonl"
    _write_rows(
        source,
        [
            _clean_candidate_pr(11, approver_count=1),
            _clean_candidate_pr(12, approver_count=2),
        ],
    )
    output = tmp_path / "filtered"

    manifest = run_filter(inputs=[source], output=output, progress_every=100)

    assert manifest["counts"]["clean_candidate_admission"] == 2
    assert manifest["counts"]["clean_exact_head_eligible_at_1"] == 2
    assert manifest["counts"]["clean_exact_head_eligible_at_2"] == 1
    assert manifest["policy"]["clean_candidate_min_approvers"] == 1
    assert manifest["policy"]["clean_default_certification_min_approvers"] == 2
    decisions = _read_jsonl(output / "decisions.jsonl")
    assert [item["quality"]["exact_head_approver_count"] for item in decisions] == [
        1,
        2,
    ]
    assert [
        item["quality"]["clean_exact_head_approver_thresholds"] for item in decisions
    ] == [
        {
            "default_certification_minimum": 2,
            "eligible_at_1": True,
            "eligible_at_2": False,
        },
        {
            "default_certification_minimum": 2,
            "eligible_at_1": True,
            "eligible_at_2": True,
        },
    ]
    assert verify_output(output)["counts"] == manifest["counts"]


def test_complete_evidence_output_remains_verifiable(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    _write_rows(source, [_pr(1, active=True, receipt=False)])
    output = tmp_path / "legacy-filtered"

    manifest = run_filter(
        inputs=[source],
        output=output,
        policy=FilterPolicy(policy_version=COMPLETE_EVIDENCE_FILTER_POLICY),
        progress_every=100,
    )

    assert manifest["policy_version"] == COMPLETE_EVIDENCE_FILTER_POLICY
    assert manifest["counts"]["quality_accepted"] == 1
    assert manifest["counts"]["episode_ready"] == 0
    assert manifest["counts"]["refetch_required"] == 1
    assert verify_output(output)["policy_version"] == COMPLETE_EVIDENCE_FILTER_POLICY


def test_directory_input_discovers_only_mined_prs_files(tmp_path: Path) -> None:
    language = tmp_path / "python"
    language.mkdir()
    mined = language / "mined_prs.jsonl"
    enriched = language / "enriched_prs.jsonl"
    _write_rows(mined, [_pr(1, active=True, receipt=True)])
    _write_rows(enriched, [{"different": "schema"}])

    assert expand_inputs([tmp_path]) == (mined.resolve(),)


def test_verify_rejects_tampered_output(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    _write_rows(source, [_pr(1, active=True, receipt=True)])
    output = tmp_path / "filtered"
    run_filter(inputs=[source], output=output, progress_every=100)
    with (output / "accepted.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")

    with pytest.raises(FilterRunError, match="output receipt differs"):
        verify_output(output)


def test_conflicting_duplicate_aborts_without_publishing(tmp_path: Path) -> None:
    first = _pr(1, active=True, receipt=True)
    second = deepcopy(first)
    second["title"] = "Conflicting title"
    source = tmp_path / "input.jsonl"
    _write_rows(source, [first, second])
    output = tmp_path / "filtered"

    with pytest.raises(FilterRunError, match="conflicting duplicate"):
        run_filter(inputs=[source], output=output)
    assert not output.exists()
    assert not list(tmp_path.glob(".filtered.tmp-*"))


def test_create_only_output_is_never_overwritten(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    _write_rows(source, [_pr(1, active=True, receipt=True)])
    output = tmp_path / "filtered"
    output.mkdir()
    sentinel = output / "sentinel"
    sentinel.write_text("preserve", encoding="utf-8")

    with pytest.raises(FilterRunError, match="create-only"):
        run_filter(inputs=[source], output=output)
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_fail_on_invalid_aborts_publication(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    _write_rows(source, [_pr(1, active=True, receipt=True), "{broken"])
    output = tmp_path / "filtered"

    with pytest.raises(FilterRunError, match="invalid JSON"):
        run_filter(inputs=[source], output=output, fail_on_invalid=True)
    assert not output.exists()


def test_cli_run_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "input.jsonl"
    _write_rows(source, [_pr(1, active=True, receipt=True)])
    output = tmp_path / "filtered"

    assert (
        main(
            [
                "run",
                "--input",
                str(source),
                "--output",
                str(output),
                "--progress-every",
                "100",
            ]
        )
        == 0
    )
    run_stdout = json.loads(capsys.readouterr().out)
    assert run_stdout["counts"]["episode_ready"] == 1

    assert main(["verify", "--output", str(output)]) == 0
    verify_stdout = json.loads(capsys.readouterr().out)
    assert verify_stdout["verified"] is True
