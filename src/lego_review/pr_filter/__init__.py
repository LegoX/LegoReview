"""Deterministic, no-LLM PR instance filtering for PR Episode construction."""

from lego_review.pr_filter.gate import (
    COMPLETE_EVIDENCE_FILTER_POLICY,
    FILTER_POLICY_VERSION,
    FilterDecision,
    FilterPolicy,
    evaluate_pr,
)

__all__ = [
    "FILTER_POLICY_VERSION",
    "COMPLETE_EVIDENCE_FILTER_POLICY",
    "FilterDecision",
    "FilterPolicy",
    "evaluate_pr",
]
