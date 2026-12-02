# ruff: noqa: E501  (the fixture document must keep the renderer's one-line shapes)
"""`check()` / `project()` of the classifier verifier on a synthetic document.

The document is written in the renderer's line shapes (see
`render_pr_conversation.py`): a snapshot table, review lines, `M###`
message blocks with `- At:` anchors and `> ` quotes, commit blocks with chain
positions. Each test changes one thing about the classifier's answer and
asserts the problem code the verifier must (or must not) raise.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pipeline"))

from verify_classifier_output import check, project  # noqa: E402

DOCUMENT = """\
## Contents

- line 10: Snapshots

# acme/widget#7 — fix parse of empty input

PR author: alice · state: merged · 2 reviewed snapshots · 3 commits on the final chain · force-pushed 1 time

## Code

### Snapshots

A snapshot is a version of the pull request that somebody reviewed.

| snapshot | commit | first reviewed | diff |
|---|---|---|---|
| S1 | `aaaaaaaaaaaa` | 2026-01-01T10:00:00Z | `diffs/S1.diff` · 4 changed lines |
| S2 (final head) | `cccccccccccc` | 2026-01-02T10:00:00Z | `diffs/S2.diff` · 6 changed lines |

## Episode

### E001 · pull request opened

- 2026-01-01T09:00:00Z

### E002 · review submitted · CHANGES_REQUESTED by bob · on S1

#### M001 · E002 · 2026-01-01T10:00:00Z · bob

- At: src/parse.py, line 3, snapshot S1
- Labels: `changes_requested`

> Handle empty input before reading item 0.

### E003 · review submitted · COMMENTED by carol · on S1

#### M002 · E003 · 2026-01-01T11:00:00Z · carol

- At: src/util.py, line 1, snapshot S1

> The helper name is confusing.

### E004 · commit `bbbbbbbbbbbb`

- 2026-01-01T12:00:00Z · by alice (+2/-1)
- message: "guard empty input"
- final chain: 2/3
- diff: `diffs/E004.diff` · 2 files · 3 changed lines · src/parse.py, src/other.py

### E005 · commit `cccccccccccc`

- 2026-01-01T13:00:00Z · by alice (+0/-0)
- message: "Merge branch 'main' into fix"
- final chain: 3/3
- merge commit: brings upstream changes into the branch; it has no change of its own to cite — compare the snapshot diffs instead
- this commit is snapshot S2

#### M003 · E006 · 2026-01-02T09:00:00Z · alice (PR author)

> Good point, fixed in the last push.

#### M004 · E007 · 2026-01-02T09:30:00Z · dave

> I don't think that's needed, works fine.

#### M005 · E008 · 2026-01-02T09:40:00Z · carol

> Fair enough, withdrawn.

### E009 · review submitted · APPROVED by bob · on S2

- 2026-01-02T10:00:00Z · no review body was written

### E010 · MergedEvent

- 2026-01-02T11:00:00Z · by erin
"""

# The commit E000 heading form is `### E### · commit `sha``; the first commit
# (on the chain at 1/3) is the snapshot S1 and precedes every review.
DOCUMENT = DOCUMENT.replace(
    "### E001 · pull request opened\n\n- 2026-01-01T09:00:00Z\n",
    "### E001 · commit `aaaaaaaaaaaa`\n\n- 2026-01-01T08:00:00Z · by alice (+4/-0)\n"
    "- message: \"initial\"\n- final chain: 1/3\n"
    "- diff: `diffs/E001.diff` · 1 file · 4 changed lines · src/parse.py\n"
    "- this commit is snapshot S1\n")

DIFFS = {
    "S1.diff": (
        "# S1\n"
        "diff --git a/src/parse.py b/src/parse.py\n--- a/src/parse.py\n+++ b/src/parse.py\n"
        "@@ -1,2 +1,4 @@\n def parse(items):\n+    first = items[0]\n+    return first\n"
        "diff --git a/src/util.py b/src/util.py\n--- a/src/util.py\n+++ b/src/util.py\n"
        "@@ -1 +1,2 @@\n+def helper():\n+    return 1\n"
    ),
    "E001.diff": (
        "# E001\n"
        "diff --git a/src/parse.py b/src/parse.py\n--- a/src/parse.py\n+++ b/src/parse.py\n"
        "@@ -1,2 +1,4 @@\n def parse(items):\n+    first = items[0]\n+    return first\n"
    ),
    "E004.diff": (
        "# E004\n"
        "diff --git a/src/parse.py b/src/parse.py\n--- a/src/parse.py\n+++ b/src/parse.py\n"
        "@@ -1,4 +1,5 @@\n def parse(items):\n+    if not items:\n+        return None\n"
        "     first = items[0]\n"
        "diff --git a/src/other.py b/src/other.py\n--- a/src/other.py\n+++ b/src/other.py\n"
        "@@ -1 +1 @@\n-    -- old comment\n+    -- new comment\n"
    ),
    "S2.diff": (
        "# S2\n"
        "diff --git a/src/parse.py b/src/parse.py\n--- a/src/parse.py\n+++ b/src/parse.py\n"
        "@@ -1,2 +1,5 @@\n def parse(items):\n+    if not items:\n+        return None\n"
        "+    first = items[0]\n+    return first\n"
    ),
}

RESULT = {
    "pr": "acme/widget#7",
    "messages": {"M001": "defect", "M002": "defect", "M003": "other",
                 "M004": "other", "M005": "other"},
    "defects": [
        {"from": ["M001"], "claim": "Handle empty input before reading item 0.",
         "category": "correctness", "priority": "P1", "introduced_in": "S1",
         "behavior": "fixed", "event": "E004", "path": "src/parse.py",
         "quote": "+    if not items:", "why": "E004 adds the guard."},
        {"from": ["M002"], "claim": "The helper name is confusing.",
         "category": "maintainability", "priority": "P3", "introduced_in": "S1",
         "behavior": "reviewer_conceded", "event": "E008",
         "quote": "Fair enough, withdrawn.", "why": "carol withdrew it."},
    ],
}


def codes(result: dict) -> set[str]:
    return {p["code"] for p in check(result, DOCUMENT, DIFFS)}


def variant(**changes: object) -> dict:
    out = copy.deepcopy(RESULT)
    for key, value in changes.items():
        index, field = key.split("__")
        out["defects"][int(index[1:])][field] = value
    return out


def test_the_reference_answer_passes() -> None:
    assert codes(RESULT) == set()


def test_fixed_quote_must_sit_in_the_cited_paths_section() -> None:
    # the line exists in E004.diff, but under src/other.py, not src/parse.py
    assert "quote_not_in_diff" in codes(variant(d0__quote="+    -- new comment"))
    assert "quote_not_in_diff" not in codes(
        variant(d0__path="src/other.py", d0__quote="+    -- new comment"))


def test_a_two_line_quote_is_accepted_when_both_lines_are_changed() -> None:
    assert codes(variant(d0__quote="+    if not items:\n+        return None")) == set()
    # one of the two lines is a context line: still a reject
    assert "quote_not_in_diff" in codes(
        variant(d0__quote="+    if not items:\n     first = items[0]"))


def test_removed_line_starting_with_dashes_is_quotable() -> None:
    # `-    -- old comment` starts with `---` and is content, not a header
    assert codes(variant(d0__path="src/other.py",
                         d0__quote="-    -- old comment")) == set()


def test_fixed_needs_a_commit_after_the_source_snapshot() -> None:
    # E001 is the reviewed snapshot itself (chain 1/3, S1): not a fix
    assert "commit_not_after_source_snapshot" in codes(
        variant(d0__event="E001", d0__quote="+    first = items[0]"))


def test_merge_commit_cannot_be_cited_as_the_fix() -> None:
    assert "fixed_cites_merge_commit" in codes(variant(d0__event="E005"))


def test_disputed_needs_the_author_or_a_maintainer() -> None:
    # dave (M004) is neither the PR author nor someone who reviewed or merged
    assert "disputed_not_by_author_or_maintainer" in codes(
        variant(d0__behavior="disputed", d0__event="E007", d0__path=None,
                d0__quote="I don't think that's needed, works fine."))
    # alice is the PR author: allowed
    assert codes(variant(d0__behavior="disputed", d0__event="E006", d0__path=None,
                         d0__quote="Good point, fixed in the last push.")) == set()


def test_accepted_by_the_author_and_m_refs_map_to_events() -> None:
    accepted = variant(d0__behavior="accepted", d0__event="M003", d0__path=None,
                       d0__quote="Good point, fixed in the last push.")
    assert codes(accepted) == set()


def test_conceded_only_by_the_raiser() -> None:
    assert "conceded_not_by_raiser" in codes(
        variant(d1__event="E006", d1__quote="Good point, fixed in the last push."))


def test_changes_requested_label_must_be_on_the_sources_review() -> None:
    ok = variant(d0__behavior="changes_requested", d0__event="E002",
                 d0__path=None, d0__quote="changes_requested")
    assert codes(ok) == set()
    # M002 was raised in carol's COMMENTED review; bob's label is not its
    assert "label_not_on_source" in codes(
        variant(d1__behavior="changes_requested", d1__event="E002",
                d1__quote="changes_requested"))


def test_step_one_coverage_is_checked() -> None:
    other = copy.deepcopy(RESULT)
    other["messages"]["M001"] = "other"
    assert "no_defect_classified_source" in codes(other)
    # a reply listed next to the raising message is fine
    with_reply = copy.deepcopy(RESULT)
    with_reply["defects"][0]["from"] = ["M001", "M003"]
    assert "no_defect_classified_source" not in codes(with_reply)
    orphan = copy.deepcopy(RESULT)
    orphan["messages"]["M004"] = "defect"
    assert "defect_message_without_defect" in codes(orphan)


def test_bad_vocabulary_is_rejected() -> None:
    assert "bad_priority" in codes(variant(d0__priority="must_fix"))
    assert "bad_introduced_in" in codes(variant(d0__introduced_in="V3"))


@pytest.mark.parametrize("introduced, present", [
    ("S1", True), ("pre_existing", True), ("unknown", True), ("S2", False),
    # a commit is placed by chain position: E001 is S1 itself, E004 is after
    ("E001", True), ("E004", False),
])
def test_present_at_first_places_commits_by_chain_position(
        introduced: str, present: bool) -> None:
    projected = project(variant(d0__introduced_in=introduced), DOCUMENT)
    assert projected[0]["present_at_first"] is present
    assert projected[0]["source_snapshots"] == ["S1"]


def test_projection_carries_verdict_and_scope() -> None:
    projected = project(RESULT, DOCUMENT)
    assert [d["verdict"] for d in projected] == ["supported", "opposed"]
    assert projected[0]["scope"] == "introduced"
    assert project(variant(d0__introduced_in="pre_existing"), DOCUMENT)[0][
        "scope"] == "pre_existing"
    assert projected[0]["raised_by_author"] is False
