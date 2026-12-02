"""Clean-route vocabularies and deterministic verdict projection."""

from __future__ import annotations

from enum import Enum


class Route(str, Enum):
    DEFECT = "defect"
    CLEAN = "clean"


class HeadStance(str, Enum):
    """What an eligible reviewer said about the final head, in one message."""

    AFFIRMED = "affirmed"
    OBJECTED = "objected"
    NEITHER = "neither"


class CallbackVerdict(str, Enum):
    """One Issue that referenced the pull request after it merged."""

    NEGATIVE_CALLBACK = "negative_callback"
    NEUTRAL_OR_POSITIVE = "neutral_or_positive"
    UNCERTAIN = "uncertain"


class CleanStatus(str, Enum):
    SUPPORTED = "clean_supported"
    OPPOSED = "clean_opposed"
    UNVERIFIED = "clean_unverified"


class CallbackOutcome(str, Enum):
    """What the post-merge horizon contributed, kept apart from the verdict.

    `not_collected` and `no_callback` are different facts and stay different:
    the frozen pool carries no callback cards at all, and a corpus built from
    it must say so rather than let "nothing was collected" read as "nothing
    came back".
    """

    NOT_COLLECTED = "not_collected"
    NO_CALLBACK = "no_callback"
    NO_EXPLICIT_DEFECT = "no_explicit_defect"
    INDETERMINATE = "indeterminate"
    EXPLICIT_DEFECT = "explicit_defect"
    #: The change was reverted after merge -- a merged revert pull request or
    #: a revert commit. A platform fact read by the controller, not a verdict
    #: the classifier gives; it outranks every card verdict.
    REVERTED = "reverted"


SPOKEN_STANCES = frozenset({HeadStance.AFFIRMED, HeadStance.OBJECTED})


DEFAULT_CERTIFIER_MINIMUM = 2


def clean_status(certifiers: int, opposition: bool,
                 minimum: int) -> tuple[CleanStatus, bool]:
    """The route's verdict at one certifier threshold, and whether it conflicts.

    Quorum against opposition is a conflict and stays unverified. Opposition
    alone is opposed; quorum alone is supported; neither is unverified.
    """

    quorum = certifiers >= minimum
    if quorum and opposition:
        return CleanStatus.UNVERIFIED, True
    if opposition:
        return CleanStatus.OPPOSED, False
    if quorum:
        return CleanStatus.SUPPORTED, False
    return CleanStatus.UNVERIFIED, False


def callback_outcome(collected: bool,
                     verdicts: "list[CallbackVerdict]",
                     merged_reverts: int = 0) -> CallbackOutcome:
    """Fold the per-card verdicts. A merged revert or a negative one opposes."""

    if not collected:
        return CallbackOutcome.NOT_COLLECTED
    if merged_reverts > 0:
        return CallbackOutcome.REVERTED
    if not verdicts:
        return CallbackOutcome.NO_CALLBACK
    if CallbackVerdict.NEGATIVE_CALLBACK in verdicts:
        return CallbackOutcome.EXPLICIT_DEFECT
    if CallbackVerdict.UNCERTAIN in verdicts:
        return CallbackOutcome.INDETERMINATE
    return CallbackOutcome.NO_EXPLICIT_DEFECT
