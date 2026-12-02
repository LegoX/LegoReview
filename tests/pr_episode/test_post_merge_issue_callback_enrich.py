"""Tests for the minimal post-merge Issue callback JSONL enrichment."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pipeline.enrich_post_merge_issue_callbacks import (  # noqa: E402
    ENRICHMENT_FIELD,
    EnrichmentConfig,
    GitHubIssueCallbackClient,
    TimelineFetch,
    build_enrichment,
    enrich_jsonl,
    enrich_row,
)


def _issue_event(
    *,
    occurred_at: str,
    repo: str = "acme/widgets",
    number: int = 91,
    title: str = "Regression after rollout",
    body: str = "The regression was introduced by #7.",
) -> dict[str, Any]:
    return {
        "__typename": "CrossReferencedEvent",
        "createdAt": occurred_at,
        "source": {
            "__typename": "Issue",
            "number": number,
            "title": title,
            "body": body,
            "url": f"https://github.com/{repo}/issues/{number}",
            "repository": {"nameWithOwner": repo},
        },
    }


def _pull_event(
    *,
    occurred_at: str,
    repo: str = "acme/widgets",
    number: int = 50,
    title: str = 'Revert "Add cache (#7)"',
    body: str = "Reverts acme/widgets#7\n\nIt broke startup.",
    merged: bool = True,
    merged_at: str | None = "2026-01-05T00:00:00Z",
    state: str = "MERGED",
) -> dict[str, Any]:
    return {
        "__typename": "CrossReferencedEvent",
        "createdAt": occurred_at,
        "source": {
            "__typename": "PullRequest",
            "number": number,
            "title": title,
            "body": body,
            "url": f"https://github.com/{repo}/pull/{number}",
            "state": state,
            "merged": merged,
            "mergedAt": merged_at,
            "repository": {"nameWithOwner": repo},
        },
    }


def _commit_event(
    *,
    occurred_at: str,
    repo: str = "acme/widgets",
    oid: str = "0123456789abcdef0123456789abcdef01234567",
    headline: str = 'Revert "Add cache (#7)"',
    message: str = 'Revert "Add cache (#7)"\n\nThis reverts commit deadbeef.',
) -> dict[str, Any]:
    return {
        "__typename": "ReferencedEvent",
        "createdAt": occurred_at,
        "isDirectReference": True,
        "commitRepository": {"nameWithOwner": repo},
        "commit": {
            "oid": oid,
            "url": f"https://github.com/{repo}/commit/{oid}",
            "messageHeadline": headline,
            "message": message,
            "committedDate": occurred_at,
        },
    }


def _page(nodes: list[dict[str, Any]], *, next_cursor: str | None) -> dict[str, Any]:
    return {
        "data": {
            "repository": {
                "pullRequest": {
                    "timelineItems": {
                        "nodes": nodes,
                        "pageInfo": {
                            "hasNextPage": next_cursor is not None,
                            "endCursor": next_cursor,
                        },
                    }
                }
            }
        }
    }


@pytest.mark.asyncio
async def test_graphql_pagination_filters_and_emits_exact_strict_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "github_pat_callback_test_secret"
    monkeypatch.setenv("GITHUB_TOKEN", secret)
    requests: list[dict[str, Any]] = []
    long_body = (
        "prefix\n" + ("x" * 2_500) + " https://github.com/acme/widgets/pull/7 broke it"
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {secret}"
        payload = json.loads(request.content)
        assert ("itemTypes:[CROSS_REFERENCED_EVENT, REFERENCED_EVENT]"
                in payload["query"])
        variables = payload["variables"]
        requests.append(variables)
        if variables["cursor"] is None:
            return httpx.Response(
                200,
                json=_page(
                    [
                        # Outside the 180-day horizon.
                        _issue_event(occurred_at="2026-07-20T00:00:00Z", number=999),
                        # A source PR that does not revert the target is not
                        # a card.
                        _pull_event(occurred_at="2026-01-04T00:00:00Z",
                                    title="Follow-up to #7",
                                    body="Builds on acme/widgets#7."),
                        # External plain #7 is not assumed to name target PR #7.
                        _issue_event(
                            occurred_at="2026-01-05T00:00:00Z",
                            repo="outside/project",
                            number=12,
                            body=(
                                "Plain #7 is local.\n"
                                "https://github.com/acme/widgets/pull/7 caused a crash."
                            ),
                        ),
                    ],
                    next_cursor="cursor-2",
                ),
            )
        assert variables["cursor"] == "cursor-2"
        return httpx.Response(
            200,
            json=_page(
                [
                    # Deliberately earlier than the card returned on page one.
                    _issue_event(
                        occurred_at="2026-01-03T00:00:00Z",
                        number=11,
                        body=long_body,
                    ),
                    # Merge-time is excluded: the horizon starts strictly after merge.
                    _issue_event(occurred_at="2026-01-01T00:00:00Z", number=10),
                ],
                next_cursor=None,
            ),
        )

    async with GitHubIssueCallbackClient(
        transport=httpx.MockTransport(handler),
        api_base="https://api.github.test",
        max_retries=0,
    ) as github:
        enriched = await enrich_row(
            {
                "repo": "acme/widgets",
                "number": 7,
                "merged_at": "2026-01-01T00:00:00Z",
                "untouched": {"nested": True},
            },
            github=github,
            collected_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
            config=EnrichmentConfig(max_body_chars=48),
        )

    assert [request["cursor"] for request in requests] == [None, "cursor-2"]
    assert enriched["untouched"] == {"nested": True}
    payload = enriched[ENRICHMENT_FIELD]
    assert set(payload) == {
        "schema_version",
        "collected_at",
        "horizon_days",
        "observed_through",
        "observed_days",
        "horizon_matured",
        "timeline_complete",
        "timeline_errors",
        "callbacks",
        "omitted_callback_count",
        "card_kinds",
        "merged_revert_count",
    }
    assert payload["schema_version"] == "post_merge_issue_callbacks"
    assert payload["timeline_complete"] is True
    assert payload["card_kinds"] == {"issue": 2, "revert_pull_request": 0,
                                     "revert_commit": 0}
    assert payload["merged_revert_count"] == 0
    assert payload["observed_days"] == 180 and payload["horizon_matured"] is True
    assert payload["omitted_callback_count"] == 0
    assert [card["issue_number"] for card in payload["callbacks"]] == [11, 12]

    first, external = payload["callbacks"]
    assert set(first) == {
        "kind",
        "callback_id",
        "occurred_at",
        "issue_repo",
        "issue_number",
        "issue_url",
        "title_verbatim",
        "body_verbatim",
        "reference_texts_verbatim",
        "same_repository",
        "body_truncated",
        "reference_texts_truncated",
    }
    assert first["body_verbatim"] == long_body[:48]
    assert first["body_truncated"] is True
    # Reference extraction scans the original body, not only its retained prefix.
    assert len(first["reference_texts_verbatim"]) == 1
    assert len(first["reference_texts_verbatim"][0]) <= 2_000
    assert (
        "https://github.com/acme/widgets/pull/7" in first["reference_texts_verbatim"][0]
    )
    assert first["reference_texts_truncated"] is True
    assert external["same_repository"] is False
    assert external["reference_texts_verbatim"] == [
        "https://github.com/acme/widgets/pull/7 caused a crash."
    ]
    assert "Plain #7 is local." not in external["reference_texts_verbatim"]
    assert secret not in json.dumps(enriched)


def test_pure_builder_tracks_maturity_malformed_nodes_and_card_cap() -> None:
    merged_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    nodes = tuple(
        _issue_event(
            occurred_at=f"2026-01-{day:02d}T00:00:00Z",
            number=day,
        )
        for day in range(2, 12)
    )
    mature = build_enrichment(
        repo="acme/widgets",
        number=7,
        merged_at=merged_at,
        collected_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        fetch=TimelineFetch(
            nodes=nodes,
            pages_fetched=1,
            complete=True,
            has_next_page=False,
        ),
        config=EnrichmentConfig(),
    )
    assert mature["timeline_complete"] is False
    assert len(mature["callbacks"]) == 8
    assert mature["omitted_callback_count"] == 2
    assert [item["issue_number"] for item in mature["callbacks"]] == [
        2,
        3,
        4,
        5,
        8,
        9,
        10,
        11,
    ]

    immature = build_enrichment(
        repo="acme/widgets",
        number=7,
        merged_at=merged_at,
        collected_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
        fetch=TimelineFetch(
            nodes=(), pages_fetched=1, complete=True, has_next_page=False
        ),
        config=EnrichmentConfig(),
    )
    assert immature["callbacks"] == []
    assert immature["timeline_complete"] is False

    malformed = build_enrichment(
        repo="acme/widgets",
        number=7,
        merged_at=merged_at,
        collected_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        fetch=TimelineFetch(
            nodes=(
                {
                    "__typename": "CrossReferencedEvent",
                    "createdAt": None,
                    "source": {"__typename": "Issue"},
                },
            ),
            pages_fetched=1,
            complete=True,
            has_next_page=False,
        ),
        config=EnrichmentConfig(),
    )
    assert malformed["callbacks"] == []
    assert malformed["timeline_complete"] is False


@pytest.mark.parametrize(
    "source",
    [None, {}, {"__typename": "FutureReferencedSubject"}],
)
def test_missing_or_unknown_cross_reference_source_fails_closed(
    source: Any,
) -> None:
    payload = build_enrichment(
        repo="acme/widgets",
        number=7,
        merged_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        collected_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        fetch=TimelineFetch(
            nodes=(
                {
                    "__typename": "CrossReferencedEvent",
                    "createdAt": "2026-01-02T00:00:00Z",
                    "source": source,
                },
            ),
            pages_fetched=1,
            complete=True,
            has_next_page=False,
        ),
        config=EnrichmentConfig(),
    )
    assert payload["callbacks"] == []
    assert payload["timeline_complete"] is False


def _build(nodes: list[dict[str, Any]], **config: Any) -> dict[str, Any]:
    return build_enrichment(
        repo="acme/widgets",
        number=7,
        merged_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        collected_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        fetch=TimelineFetch(nodes=tuple(nodes), pages_fetched=1, complete=True,
                            has_next_page=False),
        config=EnrichmentConfig(**config),
    )


def test_a_pull_request_that_does_not_revert_the_target_is_ignored() -> None:
    payload = _build([
        _pull_event(occurred_at="2026-01-02T00:00:00Z", title="Follow-up",
                    body="See also acme/widgets#7."),
        # Names no target at all: not a card even though it says revert.
        _pull_event(occurred_at="2026-01-02T00:00:00Z", number=51,
                    title='Revert "Something else (#9)"', body=""),
        # "do not revert" is not a revert announcement.
        _pull_event(occurred_at="2026-01-02T00:00:00Z", number=52,
                    title="Do not revert #7 yet", body="Keep acme/widgets#7."),
    ])
    assert payload["callbacks"] == []
    assert payload["timeline_complete"] is True


def test_a_revert_pull_request_is_a_card_with_its_merge_fact() -> None:
    payload = _build([
        _pull_event(occurred_at="2026-01-02T00:00:00Z"),
        _pull_event(occurred_at="2026-01-03T00:00:00Z", number=53, merged=False,
                    merged_at=None, state="CLOSED",
                    title="cache follow-up",
                    body="This reverts acme/widgets#7 for now."),
    ])
    merged, unmerged = payload["callbacks"]
    assert merged["kind"] == "revert_pull_request"
    assert merged["pull_number"] == 50 and merged["revert_merged"] is True
    assert merged["revert_merged_at"] == "2026-01-05T00:00:00Z"
    # The title names the PR too (GitHub's own "(#7)"), so both lines are kept.
    assert merged["reference_texts_verbatim"] == [
        'Revert "Add cache (#7)"', "Reverts acme/widgets#7"]
    assert unmerged["revert_merged"] is False and unmerged["revert_state"] == "CLOSED"
    assert payload["card_kinds"]["revert_pull_request"] == 2
    assert payload["merged_revert_count"] == 1


def test_a_revert_commit_is_a_card_and_counts_as_merged() -> None:
    payload = _build([
        _commit_event(occurred_at="2026-01-02T00:00:00Z"),
        # The same commit referenced twice is one card.
        _commit_event(occurred_at="2026-01-02T01:00:00Z"),
        # A commit naming the target without reverting it is not a card.
        _commit_event(occurred_at="2026-01-02T00:00:00Z", oid="f" * 40,
                      headline="Tune cache (#7)", message="Tune cache (#7)"),
        # A revert of some other change is not a card.
        _commit_event(occurred_at="2026-01-02T00:00:00Z", oid="e" * 40,
                      headline='Revert "Other (#9)"', message='Revert "Other (#9)"'),
    ])
    (card,) = payload["callbacks"]
    assert card["kind"] == "revert_commit"
    assert card["commit_oid"].startswith("0123456789ab")
    assert card["is_direct_reference"] is True
    assert payload["card_kinds"] == {"issue": 0, "revert_pull_request": 0,
                                     "revert_commit": 1}
    assert payload["merged_revert_count"] == 1
    assert payload["timeline_complete"] is True


def test_unreadable_pull_or_commit_nodes_fail_closed() -> None:
    bare_pull = {
        "__typename": "CrossReferencedEvent",
        "createdAt": "2026-01-02T00:00:00Z",
        "source": {"__typename": "PullRequest"},
    }
    assert _build([bare_pull])["timeline_complete"] is False
    own_repo_commit_unreadable = {
        "__typename": "ReferencedEvent",
        "createdAt": "2026-01-02T00:00:00Z",
        "commitRepository": {"nameWithOwner": "acme/widgets"},
        "commit": None,
    }
    assert _build([own_repo_commit_unreadable])["timeline_complete"] is False
    other_repo_commit_unreadable = {
        **own_repo_commit_unreadable,
        "commitRepository": {"nameWithOwner": "someone/else"},
    }
    assert _build([other_repo_commit_unreadable])["timeline_complete"] is True
    # Outside the horizon nothing is read at all, whatever its shape.
    assert _build([{**bare_pull, "createdAt": "2027-01-02T00:00:00Z"}])[
        "timeline_complete"] is True


@pytest.mark.asyncio
async def test_page_cap_is_incomplete_and_jsonl_output_is_create_only(
    tmp_path: Path,
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        variables = json.loads(request.content)["variables"]
        return httpx.Response(
            200,
            json=_page(
                [
                    _issue_event(
                        occurred_at="2026-01-02T00:00:00Z",
                        number=variables["number"] + 100,
                    )
                ],
                next_cursor="not-fetched",
            ),
        )

    input_path = tmp_path / "input.jsonl"
    input_rows = [
        {
            "repo": "acme/widgets",
            "number": number,
            "merged_at": "2026-01-01T00:00:00Z",
            "title": f"PR {number}",
        }
        for number in (7, 8)
    ]
    input_path.write_text(
        "".join(json.dumps(row) + "\n" for row in input_rows), encoding="utf-8"
    )
    output_path = tmp_path / "output.jsonl"
    async with GitHubIssueCallbackClient(
        transport=httpx.MockTransport(handler),
        api_base="https://api.github.test",
        max_pages=1,
        max_retries=0,
    ) as github:
        counts = await enrich_jsonl(
            input_path=input_path,
            output_path=output_path,
            github=github,
            collected_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
            config=EnrichmentConfig(),
            concurrency=2,
        )
        with pytest.raises(FileExistsError):
            await enrich_jsonl(
                input_path=input_path,
                output_path=output_path,
                github=github,
                collected_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
                config=EnrichmentConfig(),
                concurrency=2,
            )

    output_rows = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert calls == 2
    assert [row["number"] for row in output_rows] == [7, 8]
    assert [row["title"] for row in output_rows] == ["PR 7", "PR 8"]
    assert all(
        row[ENRICHMENT_FIELD]["timeline_complete"] is False for row in output_rows
    )
    assert {key: counts[key] for key in (
        "rows", "timeline_complete", "timeline_incomplete",
        "callbacks_retained", "callbacks_omitted", "issue_cards",
        "skipped_not_selected", "skipped_already_done")} == {
        "rows": 2,
        "timeline_complete": 0,
        "timeline_incomplete": 2,
        "callbacks_retained": 2,
        "callbacks_omitted": 0,
        "issue_cards": 2,
        "skipped_not_selected": 0,
        "skipped_already_done": 0,
    }


@pytest.mark.asyncio
async def test_selection_resume_and_limit_only_do_the_missing_rows(
    tmp_path: Path,
) -> None:
    seen: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        number = json.loads(request.content)["variables"]["number"]
        seen.append(number)
        return httpx.Response(200, json=_page([], next_cursor=None))

    input_path = tmp_path / "input.jsonl"
    input_path.write_text("".join(
        json.dumps({"repo": "acme/widgets", "number": n,
                    "merged_at": "2026-01-01T00:00:00Z"}) + "\n"
        for n in (1, 2, 3, 4)), encoding="utf-8")
    output_path = tmp_path / "out.jsonl"
    wanted = {("acme/widgets", 2), ("acme/widgets", 3), ("acme/widgets", 4)}
    collected = datetime(2026, 8, 1, tzinfo=timezone.utc)
    async with GitHubIssueCallbackClient(
        transport=httpx.MockTransport(handler),
        api_base="https://api.github.test", max_retries=0,
    ) as github:
        first = await enrich_jsonl(
            input_path=input_path, output_path=output_path, github=github,
            collected_at=collected, config=EnrichmentConfig(), concurrency=1,
            wanted=wanted, limit=1)
        assert (first["rows"], first["skipped_not_selected"]) == (1, 1)
        assert seen == [2]
        # A crash mid-line leaves a partial row; resume drops it and continues.
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write('{"repo": "acme/widgets", "number": 3')
        second = await enrich_jsonl(
            input_path=input_path, output_path=output_path, github=github,
            collected_at=collected, config=EnrichmentConfig(), concurrency=1,
            wanted=wanted, resume=True)
    assert second["already_done_before_run"] == 1
    assert (second["rows"], second["skipped_already_done"]) == (2, 1)
    assert seen == [2, 3, 4]
    rows = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert [row["number"] for row in rows] == [2, 3, 4]
    assert all(ENRICHMENT_FIELD in row for row in rows)
