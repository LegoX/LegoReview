"""Code-aware classifier vocabularies and deterministic verdict mappings.

Findings use P0--P3 priorities and supported/opposed/uncertain verdicts.
The instruction contract and verifier consume these definitions directly.
Clean-route stance and callback vocabularies are shared with clean_route.
"""

from __future__ import annotations

from enum import Enum

# Clean-route definitions share the classifier contract.
from lego_review.pr_classifier.clean_route import (
    DEFAULT_CERTIFIER_MINIMUM,
    SPOKEN_STANCES,
    CallbackOutcome,
    CallbackVerdict,
    CleanStatus,
    HeadStance,
    Route,
    callback_outcome,
    clean_status,
)


class MessageClass(str, Enum):
    """Whether a message raises a defect."""

    DEFECT = "defect"
    OTHER = "other"


class Priority(str, Enum):
    """How much the problem itself matters. Same words as the ground truth."""

    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


class Behaviour(str, Enum):
    #: the PR author, or a maintainer (someone who reviewed, approved or
    #: merged the pull request), explicitly accepts the defect or states it
    #: has been dealt with, including deferring it to a follow-up (spoken;
    #: never the raiser's own message).
    ACCEPTED = "accepted"
    #: the review carrying the defect requested changes, and this defect is
    #: what it demanded (printed label)
    CHANGES_REQUESTED = "changes_requested"
    #: a later commit or snapshot changes the code so that the defect is
    #: addressed -- an applied `suggestion` block is the plainest case; the
    #: classifier read the diff (code-backed)
    FIXED = "fixed"
    #: whoever raised it explicitly takes it back (spoken, raiser's message)
    REVIEWER_CONCEDED = "reviewer_conceded"
    #: the PR author or a maintainer explicitly rejects the defect or a premise
    #: of it, and the pull request goes on without it (spoken, not the raiser)
    DISPUTED = "disputed"
    #: nothing bears on it, the evidence conflicts, or the code could not be
    #: checked
    UNCLEAR = "unclear"


class Verdict(str, Enum):
    SUPPORTED = "supported"
    OPPOSED = "opposed"
    UNCERTAIN = "uncertain"


#: Where the defective code came from. Besides the two closed words, the
#: value may be a snapshot id (`S1`, `S2`, ...) or a commit event (`E###`)
#: printed in the document: the version of the pull request that introduced
#: it. `S1` -- the first reviewed snapshot -- is the teacher's anchor, so a
#: defect introduced there or earlier in the pull request is present for the
#: teacher; one introduced by a later snapshot is not. `unknown` counts as
#: present when the introduction snapshot cannot be established.
INTRODUCED_PRE_EXISTING = "pre_existing"
INTRODUCED_UNKNOWN = "unknown"
INTRODUCED_WORDS = frozenset({INTRODUCED_PRE_EXISTING, INTRODUCED_UNKNOWN})


class Scope(str, Enum):
    """Derived from `introduced_in`, never asked separately."""

    INTRODUCED = "introduced"
    PRE_EXISTING = "pre_existing"
    UNCLEAR = "unclear"


POSITIVE = frozenset({
    Behaviour.ACCEPTED, Behaviour.CHANGES_REQUESTED, Behaviour.FIXED})
NEGATIVE = frozenset({Behaviour.REVIEWER_CONCEDED, Behaviour.DISPUTED})

#: Read off a printed label; the quote is the label's own name.
LABEL_BACKED = frozenset({Behaviour.CHANGES_REQUESTED})

#: Judged from something a person wrote; may only cite a message, with a
#: verbatim quote.
SPOKEN = frozenset({
    Behaviour.ACCEPTED, Behaviour.REVIEWER_CONCEDED, Behaviour.DISPUTED})

#: Judged from a diff; cites a commit event or a snapshot whose diff file the
#: task provides, plus the path and a verbatim changed line.
CODE_BACKED = frozenset({Behaviour.FIXED})

#: Spoken behaviours whose quote must come from the PR author or a maintainer
#: (a review submitter or the merger, as printed in the document), never from
#: a raiser of the defect.
AUTHOR_SPOKEN = frozenset({Behaviour.ACCEPTED, Behaviour.DISPUTED})
#: Spoken behaviours whose quote must come from someone who raised the defect.
RAISER_SPOKEN = frozenset({Behaviour.REVIEWER_CONCEDED})


def verdict_for(behaviour: Behaviour) -> Verdict:
    """The defect's verdict. A pure mapping -- no weights, no threshold."""

    if behaviour in POSITIVE:
        return Verdict.SUPPORTED
    if behaviour in NEGATIVE:
        return Verdict.OPPOSED
    return Verdict.UNCERTAIN


def scope_of(introduced_in: str) -> Scope:
    if introduced_in == INTRODUCED_PRE_EXISTING:
        return Scope.PRE_EXISTING
    if introduced_in == INTRODUCED_UNKNOWN:
        return Scope.UNCLEAR
    return Scope.INTRODUCED


def present_at_first(introduced_in: str, snapshot_order: list[str]) -> bool:
    """Is the defect present at the first reviewed snapshot (`S1`)?

    `snapshot_order` is the document's snapshot ids in review-time order, and
    a commit event is placed by the snapshot that first contains it before
    this is called. Pre-existing code is present (it was there before the
    pull request), `unknown` is present by decision, `S1` is present, and a
    later snapshot is not.
    """

    if introduced_in in INTRODUCED_WORDS:
        return True
    if introduced_in not in snapshot_order:
        return True
    return snapshot_order.index(introduced_in) == 0


# ---------------------------------------------------------------------------
# The clean route. Same first steps; the head stance and callback vocabularies
# are shared by defect and clean classifier consumers.
# ---------------------------------------------------------------------------



#: Behaviours that leave a binding request standing on the merged code.
STANDING = frozenset({
    Behaviour.UNCLEAR, Behaviour.ACCEPTED, Behaviour.CHANGES_REQUESTED})


#: Priorities that make a defect *major* for the trajectory supervision (a
#: supported P0/P1 the pull request introduced at the reviewed snapshot).
MAJOR_PRIORITIES = frozenset({Priority.P0, Priority.P1})

#: Priorities whose standing defects block the clean label: every one of
#: them. A clean instance is a head with nothing left standing
#: on it; a P2/P3 the reviewers raised and nobody settled is still an open
#: request, and a pull request whose only defects are P2/P3 is `minor`, not
#: clean, on the defect route -- the two routes now draw the same line.
BLOCKING_PRIORITIES = frozenset(Priority)


def defect_blocks_clean(priority: Priority, behaviour: Behaviour) -> bool:
    """Whether a supported request remains unresolved on the final head.

    All priorities can block a clean label. A code fix or an explicit concession
    or dispute settles the request; acceptance alone does not."""

    if priority not in BLOCKING_PRIORITIES:
        return False
    return behaviour in STANDING


__all__ = [
    "AUTHOR_SPOKEN", "CODE_BACKED", "DEFAULT_CERTIFIER_MINIMUM",
    "INTRODUCED_PRE_EXISTING", "INTRODUCED_UNKNOWN", "INTRODUCED_WORDS",
    "LABEL_BACKED", "NEGATIVE", "POSITIVE", "RAISER_SPOKEN", "SPOKEN",
    "SPOKEN_STANCES", "STANDING", "Behaviour", "CallbackOutcome", "CallbackVerdict",
    "CleanStatus", "BLOCKING_PRIORITIES", "HeadStance", "MAJOR_PRIORITIES",
    "MessageClass", "Priority",
    "Route",
    "Scope", "Verdict", "callback_outcome", "clean_status",
    "defect_blocks_clean", "present_at_first", "scope_of", "verdict_for",
]
