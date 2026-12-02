"""Clean-route evidence checks against the current code-aware renderer."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pr_fixtures import CALLBACK_CARD, clean_pr  # noqa: E402

from scripts.pipeline.classifier_documents import CALLBACKS_FIELD  # noqa: E402
from scripts.pipeline.render_pr_conversation import Context  # noqa: E402
from scripts.pipeline.render_pr_conversation import render as render_classifier  # noqa: E402
from scripts.pipeline.verify_classifier_output import (  # noqa: E402
    check as check_classifier,
)
from scripts.pipeline.verify_classifier_output import (  # noqa: E402
    project_clean,
    route_of,
)


def render(pr, route="defect"):
    return render_classifier(pr, Context(), route=route)[0]


def check(result, document):
    return check_classifier(result, document, {})


_BYLINE = re.compile(
    r"^#### (M\d{3}) · E\d{3} · [^\n]* · ([^\n(]+?)(?: \((?:PR author|bot)\))?$",
    re.M)


def _refs(document: str) -> dict[str, str]:
    """Actor -> message ref, for a fixture where every actor speaks once."""

    return {actor.strip(): ref for ref, actor in _BYLINE.findall(document)}


def _good(document: str, *, card: bool) -> dict[str, Any]:
    by = _refs(document)
    messages = {ref: "other" for ref in by.values()}
    messages[by["alice"]] = "other"
    messages[by["carol"]] = "other"
    messages[by["erin"]] = "other"
    messages[by["dave"]] = "defect"
    return {
        "pr": "owner/repo#7",
        "messages": messages,
        "defects": [{
            "from": [by["dave"]], "claim": "The handle is leaked.",
            "priority": "P1", "introduced_in": "unknown", "category": "correctness",
            "behavior": "unclear", "why": "Nothing followed."}],
        "head": [
            {"message": by["alice"], "stance": "affirmed",
             "quote": "Looks good to me, merging."},
            {"message": by["dave"], "stance": "objected",
             "quote": "This leaks the handle."},
        ],
        "callbacks": ([{"card": "C001", "verdict": "negative_callback",
                        "quote": "the handle leaks and the daemon dies"}]
                      if card else []),
    }


def _codes(problems: list[dict[str, str]]) -> set[str]:
    return {item["code"] for item in problems}


def test_route_is_read_off_the_header() -> None:
    assert route_of(render(clean_pr(), route="clean")) == "clean"
    assert route_of(render(clean_pr())) == "defect"


def test_a_correct_clean_result_passes_and_projects_every_side() -> None:
    document = render(clean_pr(**{CALLBACKS_FIELD: CALLBACK_CARD}), route="clean")
    result = _good(document, card=True)
    assert check(result, document) == []

    clean = project_clean(result, document)
    assert clean["platform_approvers"] == ["alice", "bob"]
    assert clean["affirmers"] == ["alice"]
    assert clean["certifiers"] == ["alice", "bob"]   # alice counted once
    assert clean["objectors"] == ["dave"]
    assert clean["standing_defects"] == [0]
    assert clean["callback_outcome"] == "explicit_defect"
    # Quorum against opposition is a conflict at either threshold.
    assert clean["thresholds"] == {
        "1": {"status": "clean_unverified", "conflict": True},
        "2": {"status": "clean_unverified", "conflict": True}}
    assert clean["status"] == "clean_unverified"


def test_supported_when_nothing_opposes_and_not_collected_is_kept_apart() -> None:
    document = render(clean_pr(), route="clean")
    by = _refs(document)
    result = _good(document, card=False)
    result["defects"] = []
    result["messages"][by["dave"]] = "other"
    result["head"][1] = {"message": by["dave"], "stance": "neither"}
    assert check(result, document) == []

    clean = project_clean(result, document)
    assert clean["status"] == "clean_supported"
    assert clean["thresholds"]["1"]["status"] == "clean_supported"
    assert clean["callback_outcome"] == "not_collected"


def test_one_certifier_is_enough_only_at_threshold_one() -> None:
    pr = clean_pr()
    pr["reviews"] = [item for item in pr["reviews"] if item["author"] != "bob"]
    document = render(pr, route="clean")
    by = _refs(document)
    result = _good(document, card=False)
    result["defects"] = []
    result["messages"][by["dave"]] = "other"
    result["head"][1] = {"message": by["dave"], "stance": "neither"}
    assert check(result, document) == []

    clean = project_clean(result, document)
    assert clean["certifiers"] == ["alice"]
    assert clean["thresholds"]["1"]["status"] == "clean_supported"
    assert clean["thresholds"]["2"]["status"] == "clean_unverified"
    assert clean["status"] == "clean_unverified"     # the default is two


def test_every_labelled_message_needs_a_stance() -> None:
    document = render(clean_pr(), route="clean")
    result = _good(document, card=False)
    result["head"].pop()   # dave's inline objection left unjudged
    assert "head_not_covered" in _codes(check(result, document))


def test_an_inline_comment_cannot_affirm_the_whole_pull_request() -> None:
    document = render(clean_pr(), route="clean")
    result = _good(document, card=False)
    result["head"][1]["stance"] = "affirmed"
    assert "affirmed_on_local" in _codes(check(result, document))


def test_a_spoken_stance_needs_its_words_and_neither_may_quote_them() -> None:
    document = render(clean_pr(), route="clean")
    result = _good(document, card=False)
    result["head"][0]["quote"] = "Ship it"        # not what alice wrote
    assert "quote_not_in_message" in _codes(check(result, document))
    # `neither` needs no quote, but one it gives is held to the same standard:
    # verbatim passes, a paraphrase is rejected. Seven of the first nineteen
    # real results quoted the message they judged neutral, and were correct.
    result = _good(document, card=False)
    result["head"][1] = {"message": result["head"][1]["message"],
                         "stance": "neither", "quote": "This leaks the handle."}
    assert check(result, document) == []
    result["head"][1]["quote"] = "handle leak, probably"
    assert "quote_not_in_message" in _codes(check(result, document))


def test_a_negative_callback_needs_the_words_that_blame() -> None:
    document = render(clean_pr(**{CALLBACKS_FIELD: CALLBACK_CARD}), route="clean")
    result = _good(document, card=True)
    del result["callbacks"][0]["quote"]
    assert "missing_quote" in _codes(check(result, document))
    result = _good(document, card=True)
    result["callbacks"][0]["quote"] = "caused by something else"
    assert "quote_not_in_card" in _codes(check(result, document))


def test_a_card_left_unjudged_is_reported() -> None:
    document = render(clean_pr(**{CALLBACKS_FIELD: CALLBACK_CARD}), route="clean")
    result = _good(document, card=False)
    assert "card_not_covered" in _codes(check(result, document))


def test_the_defect_route_asks_for_neither_list() -> None:
    document = render(clean_pr())
    result = _good(document, card=False)
    del result["head"]
    del result["callbacks"]
    assert not {"head_missing", "callbacks_missing"} & _codes(check(result, document))


def test_a_merged_revert_opposes_clean_whatever_the_verdicts_say() -> None:
    from pr_fixtures import REVERT_CARDS

    document = render(clean_pr(**{CALLBACKS_FIELD: REVERT_CARDS}), route="clean")
    by = _refs(document)
    result = _good(document, card=False)
    result["defects"] = []
    result["messages"][by["dave"]] = "other"
    result["head"][1] = {"message": by["dave"], "stance": "neither"}
    # Both cards exist on the page and must each get a verdict; a generous
    # classifier calling them neutral does not undo the platform fact.
    result["callbacks"] = [
        {"card": "C001", "verdict": "neutral_or_positive"},
        {"card": "C002", "verdict": "neutral_or_positive"}]
    assert check(result, document) == []
    clean = project_clean(result, document)
    assert clean["merged_reverts"] == 2
    assert clean["callback_outcome"] == "reverted"
    assert clean["status"] == "clean_unverified"   # quorum against opposition
    assert clean["thresholds"]["2"]["conflict"] is True

    # An unmerged revert pull request is only what its verdict says.
    unmerged = {**REVERT_CARDS, "merged_revert_count": 0, "callbacks": [
        {**REVERT_CARDS["callbacks"][0], "revert_merged": False,
         "revert_merged_at": None, "revert_state": "CLOSED"}]}
    document = render(clean_pr(**{CALLBACKS_FIELD: unmerged}), route="clean")
    result["callbacks"] = [{"card": "C001", "verdict": "neutral_or_positive"}]
    assert check(result, document) == []
    clean = project_clean(result, document)
    assert clean["merged_reverts"] == 0
    assert clean["callback_outcome"] == "no_explicit_defect"
    assert clean["status"] == "clean_supported"
    result["callbacks"] = [{"card": "C001", "verdict": "negative_callback",
                            "quote": "Reverts owner/repo#7"}]
    assert check(result, document) == []
    assert project_clean(result, document)["callback_outcome"] == "explicit_defect"




def test_clean_route_remains_visible_after_a_long_contents_list():
    document = render(clean_pr(), route="clean")
    assert route_of("Contents entry\n" * 500 + document) == "clean"


def test_callback_coverage_is_preserved_without_changing_clean_policy():
    from scripts.pipeline.verify_classifier_output import project_clean

    projections = []
    for complete in (True, False):
        callbacks = {**CALLBACK_CARD, "callbacks": [], "timeline_complete": complete}
        document = render(clean_pr(**{CALLBACKS_FIELD: callbacks}), route="clean")
        result = _good(document, card=False)
        result["defects"] = []
        result["messages"][_refs(document)["dave"]] = "other"
        result["head"][1] = {"message": _refs(document)["dave"], "stance": "neither"}
        projection = project_clean(result, document)
        assert projection["callback_collection"]["timeline_complete"] is complete
        assert projection["callback_collection"]["horizon_days"] == 180
        assert projection["status"] == "clean_supported"
        projections.append(projection)
    for projection in projections:
        projection.pop("callback_collection")
    assert projections[0] == projections[1]
    document = render(clean_pr(), route="clean")
    assert project_clean(_good(document, card=False), document)[
        "callback_collection"
    ]["timeline_complete"] is None
