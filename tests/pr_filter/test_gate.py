from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from lego_review.github.client import github_collection_receipt
from lego_review.pr_filter.gate import (
    COMPLETE_EVIDENCE_FILTER_POLICY,
    QUORUM_FILTER_POLICY,
    FilterPolicy,
    evaluate_pr,
)

HEAD = "b" * 40
OLD = "a" * 40


def _comment(
    comment_id: int,
    body: str,
    *,
    author: str = "reviewer",
    created_at: str = "2026-01-01T01:00:00Z",
    in_reply_to_id: int | None = None,
    commit_id: str | None = HEAD,
    original_commit_id: str | None = HEAD,
    is_outdated: bool = False,
) -> dict[str, Any]:
    return {
        "id": comment_id,
        "body": body,
        "author": author,
        "created_at": created_at,
        "in_reply_to_id": in_reply_to_id,
        "path": "src/value.py",
        "line": 4,
        "commit_id": commit_id,
        "original_commit_id": original_commit_id,
        "is_outdated": is_outdated,
    }


def _review(
    review_id: int,
    *,
    author: str,
    state: str,
    body: str = "",
    submitted_at: str = "2026-01-01T01:00:00Z",
    commit_id: str | None = HEAD,
    author_type: str = "User",
    comments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": review_id,
        "author": author,
        "author_type": author_type,
        "state": state,
        "body": body,
        "submitted_at": submitted_at,
        "commit_id": commit_id,
        "comments": comments or [],
    }


def _pr() -> dict[str, Any]:
    return {
        "repo": "acme/widgets",
        "number": 7,
        "url": "https://github.com/acme/widgets/pull/7",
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
        "reviews": [],
        "review_threads": [],
        "issue_comments": [],
        "timeline_events": [],
        "languages": ["Python"],
        "labels": [],
    }


def _complete_receipt(pr: dict[str, Any]) -> None:
    reviews = pr["reviews"]
    threads = pr["review_threads"]
    counts = {
        "reviews": len(reviews),
        "review_comments": sum(len(item["comments"]) for item in reviews),
        "reviewThreads": len(threads),
        "review_thread_comments": sum(len(item["comments"]) for item in threads),
        "comments": len(pr["issue_comments"]),
    }
    pr["_crv2_github_collection_receipt"] = github_collection_receipt(
        {
            name: {"hasNextPage": False, "fetched": count, "total": count}
            for name, count in counts.items()
        }
    )


def _single_thread_pr(
    *,
    resolved: bool = False,
    outdated: bool = False,
    snapshot: str | None = HEAD,
) -> dict[str, Any]:
    pr = _pr()
    root = _comment(
        11,
        "This branch returns the wrong value for empty inputs.",
        commit_id=snapshot,
        original_commit_id=snapshot,
        is_outdated=outdated,
    )
    pr["reviews"] = [
        _review(
            21,
            author="reviewer",
            state="COMMENTED",
            comments=[root],
            commit_id=snapshot,
        )
    ]
    pr["review_threads"] = [
        {
            "id": "thread-1",
            "is_resolved": resolved,
            "is_outdated": outdated,
            "comments": [deepcopy(root)],
        }
    ]
    return pr


def test_direct_merge_with_one_unanswered_source_is_rejected() -> None:
    decision = evaluate_pr(_single_thread_pr())

    assert decision.quality_status == "rejected"
    assert decision.reason_codes == ("inactive_single_source",)
    assert decision.readiness_status == "not_applicable"
    assert decision.readiness_reasons == ()
    assert len(decision.source_units) == 1
    assert decision.source_units[0].activity_signals == ()


def test_reply_by_another_actor_activates_single_source() -> None:
    pr = _single_thread_pr()
    reply = _comment(
        12,
        "Fixed in the latest commit, thank you for catching this.",
        author="author",
        created_at="2026-01-01T02:00:00Z",
        in_reply_to_id=11,
    )
    pr["reviews"][0]["comments"].append(deepcopy(reply))
    pr["review_threads"][0]["comments"].append(reply)

    decision = evaluate_pr(pr)

    assert decision.quality_route == "active_defect"
    assert decision.source_units[0].activity_signals == ("reply_by_other_actor",)


@pytest.mark.parametrize(
    ("mutation", "expected_signal"),
    [
        (
            lambda pr: pr["review_threads"][0].update(is_resolved=True),
            "thread_resolved",
        ),
        (
            lambda pr: pr["review_threads"][0].update(is_outdated=True),
            "source_outdated",
        ),
        (
            lambda pr: (
                pr["reviews"][0].update(commit_id=OLD),
                pr["reviews"][0]["comments"][0].update(
                    original_commit_id=OLD, commit_id=OLD
                ),
                pr["review_threads"][0]["comments"][0].update(
                    original_commit_id=OLD, commit_id=OLD
                ),
            ),
            "nonfinal_snapshot",
        ),
    ],
)
def test_structural_followup_signals_activate_single_source(
    mutation: Any, expected_signal: str
) -> None:
    pr = _single_thread_pr()
    mutation(pr)

    decision = evaluate_pr(pr)

    assert decision.accepted
    assert expected_signal in decision.source_units[0].activity_signals


def test_later_independent_review_decision_activates_single_source() -> None:
    pr = _single_thread_pr()
    pr["reviews"].append(
        _review(
            22,
            author="second-reviewer",
            state="APPROVED",
            submitted_at="2026-01-01T03:00:00Z",
        )
    )

    decision = evaluate_pr(pr)

    assert decision.accepted
    assert "later_independent_review_decision" in (
        decision.source_units[0].activity_signals
    )


def test_two_sources_are_active_without_followup() -> None:
    pr = _single_thread_pr()
    second = _comment(
        13,
        "Please also preserve the exception type in this code path.",
        author="second-reviewer",
    )
    pr["reviews"].append(
        _review(
            22,
            author="second-reviewer",
            state="COMMENTED",
            comments=[second],
        )
    )
    pr["review_threads"].append(
        {
            "id": "thread-2",
            "is_resolved": False,
            "is_outdated": False,
            "comments": [deepcopy(second)],
        }
    )

    decision = evaluate_pr(pr)

    assert decision.accepted
    assert len(decision.source_units) == 2


def test_thread_and_review_occurrences_are_one_source_unit() -> None:
    pr = _single_thread_pr(resolved=True)

    decision = evaluate_pr(pr)

    assert [unit.kind for unit in decision.source_units] == ["review_thread"]
    assert decision.raw_review_unit_count == 1


def test_orphan_inline_component_is_one_source_with_reply_activity() -> None:
    pr = _pr()
    root = _comment(31, "This condition should use greater-than-or-equal here.")
    reply = _comment(
        32,
        "Updated the comparison in the next commit.",
        author="author",
        in_reply_to_id=31,
    )
    pr["reviews"] = [
        _review(
            41,
            author="reviewer",
            state="COMMENTED",
            comments=[root, reply],
        )
    ]

    decision = evaluate_pr(pr)

    assert decision.accepted
    assert len(decision.source_units) == 1
    assert decision.source_units[0].kind == "orphan_inline"
    assert "reply_by_other_actor" in decision.source_units[0].activity_signals


def test_non_source_message_types_are_excluded() -> None:
    pr = _pr()
    pr["reviews"] = [
        _review(
            1,
            author="reviewer",
            state="APPROVED",
            body="This branch returns the wrong result and should be corrected.",
        ),
        _review(
            2,
            author="reviewer-two",
            state="COMMENTED",
            body=(
                "**No issues found** across 3 files "
                "<!-- very long generated attribution text -->"
            ),
        ),
        _review(
            3,
            author="author",
            state="COMMENTED",
            body="This branch returns the wrong result and should be corrected.",
        ),
        _review(
            4,
            author="reviewer-four",
            state="COMMENTED",
            body="These errors are REALLY nice. This is great!",
        ),
    ]
    pr["issue_comments"] = [
        {
            "id": 9,
            "author": "reviewer-three",
            "body": "This branch returns the wrong result and should be corrected.",
            "created_at": "2026-01-01T04:00:00Z",
        }
    ]

    decision = evaluate_pr(pr)

    assert not decision.source_units
    assert decision.accepted
    assert decision.quality_route == "clean_candidate"
    assert decision.reason_codes == ("clean_candidate_admission",)


def test_source_text_threshold_is_inclusive_and_configurable() -> None:
    pr = _pr()
    pr["reviews"] = [
        _review(
            1,
            author="reviewer",
            state="CHANGES_REQUESTED",
            body="one two three 1234567",
            commit_id=OLD,
        )
    ]
    assert evaluate_pr(pr).accepted
    assert not evaluate_pr(
        pr, policy=FilterPolicy(min_source_chars=40, min_source_tokens=3)
    ).accepted


def test_clean_candidate_admits_one_and_records_both_approver_thresholds() -> None:
    pr = _pr()
    pr["reviews"] = [
        _review(1, author="alice", state="APPROVED"),
        _review(2, author="alice", state="APPROVED"),
        _review(3, author="ci[bot]", state="APPROVED", author_type="Bot"),
        _review(4, author="bob", state="APPROVED", commit_id=OLD),
        _review(6, author="author", state="APPROVED"),
    ]
    one_approver = evaluate_pr(pr)
    assert one_approver.accepted
    assert one_approver.quality_route == "clean_candidate"
    assert one_approver.exact_head_approver_count == 1
    assert one_approver.clean_candidate_admission_satisfied
    assert one_approver.clean_exact_head_eligible_at_1
    assert not one_approver.clean_exact_head_eligible_at_2
    assert not one_approver.clean_quorum_satisfied
    assert one_approver.as_dict()["quality"][
        "clean_exact_head_approver_thresholds"
    ] == {
        "eligible_at_1": True,
        "eligible_at_2": False,
        "default_certification_minimum": 2,
    }

    pr["reviews"].append(_review(5, author="bob", state="APPROVED"))
    decision = evaluate_pr(pr)
    assert decision.quality_route == "clean_candidate"
    assert decision.exact_head_approver_count == 2
    assert decision.clean_exact_head_eligible_at_1
    assert decision.clean_exact_head_eligible_at_2


@pytest.mark.parametrize(
    "policy_version",
    [COMPLETE_EVIDENCE_FILTER_POLICY, QUORUM_FILTER_POLICY],
)
def test_historical_policies_still_require_two_exact_head_approvers(
    policy_version: str,
) -> None:
    pr = _pr()
    pr["reviews"] = [_review(1, author="alice", state="APPROVED")]
    policy = FilterPolicy(policy_version=policy_version)

    one_approver = evaluate_pr(pr, policy=policy)
    assert not one_approver.accepted
    assert not one_approver.clean_quorum_satisfied
    assert (
        "clean_candidate_admission_satisfied" not in (one_approver.as_dict()["quality"])
    )

    pr["reviews"].append(_review(2, author="bob", state="APPROVED"))
    two_approvers = evaluate_pr(pr, policy=policy)
    assert two_approvers.quality_route == "clean_quorum"
    assert two_approvers.clean_quorum_satisfied


def test_latest_exact_head_objector_blocks_clean_until_later_approval() -> None:
    pr = _pr()
    pr["reviews"] = [
        _review(1, author="alice", state="APPROVED"),
        _review(2, author="bob", state="APPROVED"),
        _review(
            3,
            author="carol",
            state="CHANGES_REQUESTED",
            submitted_at="2026-01-01T02:00:00Z",
        ),
    ]
    blocked = evaluate_pr(pr)
    assert not blocked.clean_quorum_satisfied
    assert blocked.latest_exact_head_objector_count == 1

    pr["reviews"].append(
        _review(
            4,
            author="carol",
            state="APPROVED",
            submitted_at="2026-01-01T03:00:00Z",
        )
    )
    assert evaluate_pr(pr).clean_quorum_satisfied


def test_later_comment_does_not_erase_an_exact_head_approval() -> None:
    pr = _pr()
    pr["reviews"] = [
        _review(1, author="alice", state="APPROVED"),
        _review(2, author="bob", state="APPROVED"),
        _review(
            3,
            author="bob",
            state="COMMENTED",
            submitted_at="2026-01-01T03:00:00Z",
        ),
    ]
    assert evaluate_pr(pr).clean_quorum_satisfied


def test_candidate_comment_does_not_clear_latest_exact_head_objector() -> None:
    pr = _pr()
    pr["reviews"] = [
        _review(1, author="alice", state="APPROVED"),
        _review(
            2,
            author="bob",
            state="CHANGES_REQUESTED",
            submitted_at="2026-01-01T02:00:00Z",
        ),
        _review(
            3,
            author="bob",
            state="COMMENTED",
            submitted_at="2026-01-01T03:00:00Z",
        ),
    ]

    decision = evaluate_pr(pr)

    assert not decision.clean_candidate_admission_satisfied
    assert not decision.clean_exact_head_eligible_at_1
    assert decision.latest_exact_head_objector_count == 1


def test_current_handoff_does_not_run_receipt_or_source_anchor_gates() -> None:
    missing_receipt = _single_thread_pr(resolved=True)
    decision = evaluate_pr(missing_receipt)
    assert decision.accepted
    assert decision.episode_ready
    assert decision.readiness_reasons == ()
    assert decision.collection_receipt_complete is None
    assert decision.source_anchor_ready is None

    unanchored_pr = _single_thread_pr(resolved=True, snapshot=None)
    unanchored_pr["reviews"] = []
    unanchored_pr["review_threads"][0]["comments"][0]["commit_id"] = None
    unanchored_pr["review_threads"][0]["comments"][0]["original_commit_id"] = None
    unanchored = evaluate_pr(unanchored_pr)
    assert unanchored.accepted
    assert unanchored.episode_ready
    assert unanchored.source_anchor_ready is None

    readiness = decision.as_dict()["readiness"]
    assert readiness == {
        "status": "ready",
        "reason_codes": [],
        "collection_receipt_required": False,
        "source_snapshot_anchor_required": False,
    }


def test_complete_evidence_readiness_requires_receipt_and_source_anchor() -> None:
    policy = FilterPolicy(policy_version=COMPLETE_EVIDENCE_FILTER_POLICY)
    missing_receipt = _single_thread_pr(resolved=True)
    decision = evaluate_pr(missing_receipt, policy=policy)
    assert decision.accepted
    assert decision.readiness_status == "refetch_required"
    assert decision.readiness_reasons == ("collection_receipt_missing",)

    _complete_receipt(missing_receipt)
    assert evaluate_pr(missing_receipt, policy=policy).episode_ready

    missing_anchor = _single_thread_pr(resolved=True, snapshot=None)
    missing_anchor["reviews"] = []
    missing_anchor["review_threads"][0]["comments"][0]["commit_id"] = None
    missing_anchor["review_threads"][0]["comments"][0]["original_commit_id"] = None
    _complete_receipt(missing_anchor)
    unanchored = evaluate_pr(missing_anchor, policy=policy)
    assert unanchored.accepted
    assert unanchored.source_anchor_ready is False
    assert unanchored.readiness_reasons == ("source_snapshot_anchor_missing",)


def test_incomplete_receipt_reports_each_missing_collection() -> None:
    pr = _single_thread_pr(resolved=True)
    _complete_receipt(pr)
    pr["_crv2_github_collection_receipt"]["collections"]["reviews"]["hasNextPage"] = (
        True
    )

    decision = evaluate_pr(
        pr, policy=FilterPolicy(policy_version=COMPLETE_EVIDENCE_FILTER_POLICY)
    )

    assert not decision.collection_receipt_complete
    assert decision.readiness_reasons == ("collection_incomplete:reviews",)
