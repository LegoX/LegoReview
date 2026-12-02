"""Keep classifier instructions and accepted contract values consistent."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from lego_review.pr_classifier.contract import (
    CODE_BACKED,
    INTRODUCED_WORDS,
    LABEL_BACKED,
    NEGATIVE,
    POSITIVE,
    SPOKEN,
    Behaviour,
    MessageClass,
    Priority,
    Scope,
    Verdict,
    defect_blocks_clean,
    present_at_first,
    scope_of,
    verdict_for,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INSTRUCTIONS = [PROJECT_ROOT / "instructions/pr_classifier/classify.md",
                PROJECT_ROOT / "instructions/pr_classifier/classify_clean.md"]


def _backticked(text: str) -> set[str]:
    return set(re.findall(r"`([A-Za-z0-9_]+)`", text))


def _section(text: str, name: str) -> str:
    start = text.index(name)
    end = text.find("\n## ", start + 1)
    return text[start:end if end != -1 else len(text)]


def _table_rows(section: str) -> list[str]:
    return re.findall(r"^\| `([a-z_]+)` \|", section, re.M)


def _example(path: Path) -> dict:
    block = re.search(r"```json\n(.*?)\n```", path.read_text(), re.S)
    assert block, f"{path.name} has no example output"
    return json.loads(block.group(1))


@pytest.mark.parametrize("path", INSTRUCTIONS, ids=lambda p: p.name)
def test_every_value_the_code_accepts_is_offered(path: Path) -> None:
    text = path.read_text()
    step1 = _backticked(_section(text, "## Step 1"))
    step2 = _backticked(_section(text, "## Step 2"))
    assert {m.value for m in MessageClass} <= step1
    assert {p.value for p in Priority} <= step1
    assert INTRODUCED_WORDS <= step1
    assert {b.value for b in Behaviour} <= step2
    assert {v.value for v in Verdict} <= _backticked(text) | {
        "supported", "opposed", "uncertain"}


@pytest.mark.parametrize("path", INSTRUCTIONS, ids=lambda p: p.name)
def test_behaviour_table_is_exactly_the_closed_list(path: Path) -> None:
    rows = _table_rows(_section(path.read_text(), "## Step 2"))
    assert set(rows) == {b.value for b in Behaviour}


@pytest.mark.parametrize("path", INSTRUCTIONS, ids=lambda p: p.name)
def test_the_example_output_validates(path: Path) -> None:
    example = _example(path)
    assert set(example) >= {"pr", "messages", "defects"}
    for value in example["messages"].values():
        MessageClass(value)
    for defect in example["defects"]:
        Priority(defect["priority"])
        behaviour = Behaviour(defect["behavior"])
        verdict_for(behaviour)
        assert defect["from"]
        assert (defect["introduced_in"] in INTRODUCED_WORDS
                or re.fullmatch(r"S\d+|E\d{3}", defect["introduced_in"]))
        assert ("path" in defect) == (behaviour in CODE_BACKED)


def test_every_behaviour_has_one_kind_of_evidence() -> None:
    assert POSITIVE.isdisjoint(NEGATIVE)
    assert set(Behaviour) - POSITIVE - NEGATIVE == {Behaviour.UNCLEAR}
    kinds = [SPOKEN, LABEL_BACKED, CODE_BACKED]
    for a in kinds:
        for b in kinds:
            assert a is b or a.isdisjoint(b)
    assert SPOKEN | LABEL_BACKED | CODE_BACKED == set(Behaviour) - {Behaviour.UNCLEAR}


def test_projection_is_a_pure_mapping() -> None:
    assert verdict_for(Behaviour.FIXED) is Verdict.SUPPORTED
    assert verdict_for(Behaviour.DISPUTED) is Verdict.OPPOSED
    assert verdict_for(Behaviour.UNCLEAR) is Verdict.UNCERTAIN
    assert scope_of("pre_existing") is Scope.PRE_EXISTING
    assert scope_of("unknown") is Scope.UNCLEAR
    assert scope_of("S3") is Scope.INTRODUCED
    order = ["S1", "S2", "S3"]
    assert present_at_first("S1", order)
    assert not present_at_first("S2", order)
    assert present_at_first("unknown", order)
    assert present_at_first("pre_existing", order)
    assert present_at_first("E007", order)  # a commit not placed on a snapshot


def test_clean_blocking_needs_code_or_a_closing_word() -> None:
    assert defect_blocks_clean(Priority.P0, Behaviour.UNCLEAR)
    assert defect_blocks_clean(Priority.P1, Behaviour.ACCEPTED)
    assert defect_blocks_clean(Priority.P1, Behaviour.CHANGES_REQUESTED)
    assert not defect_blocks_clean(Priority.P0, Behaviour.FIXED)
    assert not defect_blocks_clean(Priority.P0, Behaviour.DISPUTED)
    assert not defect_blocks_clean(Priority.P0, Behaviour.REVIEWER_CONCEDED)
    # 2026-09-22: a standing P2/P3 blocks too -- nothing may be left open on a
    # clean head; a settled one never does
    assert defect_blocks_clean(Priority.P2, Behaviour.UNCLEAR)
    assert defect_blocks_clean(Priority.P3, Behaviour.ACCEPTED)
    assert not defect_blocks_clean(Priority.P3, Behaviour.FIXED)
