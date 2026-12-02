"""Conversation labels and callback coverage for the current renderer."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from pr_fixtures import CALLBACK_CARD, HEAD, clean_pr  # noqa: E402

from scripts.pipeline.classifier_documents import CALLBACKS_FIELD  # noqa: E402
from scripts.pipeline.render_pr_conversation import Context  # noqa: E402
from scripts.pipeline.render_pr_conversation import render as render_classifier  # noqa: E402


def render(pr, route="defect"):
    return render_classifier(pr, Context(), route=route)[0]


def _block(document: str, actor: str) -> str:
    """The message block whose byline ends with this actor."""

    found = re.search(
        rf"^#### M\d{{3}} · E\d{{3}} · [^\n]* · {re.escape(actor)}"
        rf"(?: \((?:PR author|bot)\))?\n(.*?)(?=^#{{3,4}} |\Z)",
        document, re.S | re.M)
    assert found, f"no message by {actor}"
    return found.group(1)


def test_defect_route_is_unchanged_by_the_clean_additions() -> None:
    document = render(clean_pr(**{CALLBACKS_FIELD: CALLBACK_CARD}))
    assert "route: clean" not in document
    assert "exact_head" not in document
    assert "## Post-merge callbacks" not in document


def test_clean_header_names_the_route_and_the_final_head() -> None:
    document = render(clean_pr(), route="clean")
    assert f"· route: clean · final head: {HEAD[:12]}" in document


def test_only_eligible_reviews_at_the_final_head_are_labelled() -> None:
    document = render(clean_pr(), route="clean")
    lines = document.splitlines()

    def review_line(actor: str) -> str:
        matches = [line for line in lines
                   if re.match(rf"^### E\d{{3}} · review submitted · [A-Z_]+ by "
                               rf"{re.escape(actor)} · on S\d+(?: · exact_head)?$",
                               line)]
        assert len(matches) == 1, (actor, matches)
        return matches[0]

    assert review_line("alice").endswith(" · exact_head")
    assert review_line("bob").endswith(" · exact_head")
    assert not review_line("carol").endswith("exact_head")      # older head
    assert not review_line("author").endswith("exact_head")     # the author
    assert not review_line("coderabbitai[bot]").endswith("exact_head")  # a bot


def test_a_review_body_is_labelled_whole_and_an_inline_comment_local() -> None:
    document = render(clean_pr(), route="clean")
    assert "- Labels: `exact_head`" in _block(document, "alice")
    assert "`exact_head (local)`" in _block(document, "dave")
    assert "exact_head" not in _block(document, "carol")
    assert "exact_head" not in _block(document, "author")
    # A PR-level comment has no snapshot; nobody can say which head it saw.
    assert "exact_head" not in _block(document, "erin")


def test_not_collected_is_said_and_is_not_an_absence() -> None:
    document = render(clean_pr(), route="clean")
    tail = document.split("## Post-merge callbacks", 1)[1]
    assert tail.lstrip().startswith("Not collected")
    assert "absence is not evidence" in tail


def test_a_complete_empty_horizon_is_said_differently() -> None:
    pr = clean_pr(**{CALLBACKS_FIELD: {**CALLBACK_CARD, "callbacks": []}})
    tail = render(pr, route="clean").split("## Post-merge callbacks", 1)[1]
    assert tail.lstrip().startswith("Collection complete")
    assert "180 days" in tail


def test_callback_cards_render_with_title_body_naming_lines_and_index() -> None:
    document = render(clean_pr(**{CALLBACKS_FIELD: CALLBACK_CARD}), route="clean")
    assert "### C001 · issue owner/repo#42 · 2024-02-01T00:00:00Z" in document
    assert "- title: Regression after #7" in document
    assert "> Since #7 merged the handle leaks and the daemon dies." in document
    assert "- lines naming this pull request:" in document
    # The card is a section, so the contents index points at it like any other.
    assert re.search(r"^- line \d+: C001 · issue owner/repo#42", document, re.M)


def test_an_unknown_route_is_refused() -> None:
    with pytest.raises(ValueError):
        render(clean_pr(), route="bogus")


def test_revert_cards_render_their_kind_and_platform_facts() -> None:
    from pr_fixtures import REVERT_CARDS

    document = render(clean_pr(**{CALLBACKS_FIELD: REVERT_CARDS}), route="clean")
    assert ("### C001 · revert pull request owner/repo#50 · 2024-02-03T00:00:00Z"
            in document)
    assert "- merged: yes · 2024-02-04T00:00:00Z" in document
    assert "### C002 · revert commit 0123456789ab · 2024-02-05T00:00:00Z" in document
    assert "- committed: 2024-02-05T00:00:00Z" in document
    assert "> Reverts owner/repo#7" in document
    assert re.search(r"^- line \d+: C002 · revert commit 0123456789ab", document,
                     re.M)
    # An unmerged revert says so, with the platform state.
    unmerged = {**REVERT_CARDS, "callbacks": [
        {**REVERT_CARDS["callbacks"][0], "revert_merged": False,
         "revert_merged_at": None, "revert_state": "CLOSED"}]}
    document = render(clean_pr(**{CALLBACKS_FIELD: unmerged}), route="clean")
    assert "- merged: no · state CLOSED" in document
