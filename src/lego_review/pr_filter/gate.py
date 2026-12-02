"""The deterministic PR Episode quality gate.

This module intentionally uses only structural GitHub evidence.  It does not
call an LLM and does not import the downstream PR Episode implementation.  The
gate has two independent acceptance routes:

* an active defect-discussion route, and
* an exact-final-head clean-review candidate route.

The current policy sends every quality-accepted PR directly to the downstream
PR Episode stage. The complete-evidence policy additionally requires
collection receipts and
source snapshot anchors. The quorum policy requires two clean approvers.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from lego_review.github.client import (
    GITHUB_COLLECTION_RECEIPT_FIELD,
    GITHUB_COLLECTION_RECEIPT_SCHEMA_VERSION,
)

COMPLETE_EVIDENCE_FILTER_POLICY = "pr_episode_instance_filter.complete-evidence-quorum"
QUORUM_FILTER_POLICY = "pr_episode_instance_filter.quorum"
FILTER_POLICY_VERSION = "pr_episode_instance_filter.candidate"
COMPLETE_EVIDENCE_DECISION_SCHEMA = (
    "pr_episode_instance_filter_decision.complete-evidence-quorum"
)
QUORUM_DECISION_SCHEMA = "pr_episode_instance_filter_decision.quorum"
DECISION_SCHEMA_VERSION = "pr_episode_instance_filter_decision.candidate"
SUPPORTED_FILTER_POLICY_VERSIONS = frozenset(
    {
        COMPLETE_EVIDENCE_FILTER_POLICY,
        QUORUM_FILTER_POLICY,
        FILTER_POLICY_VERSION,
    }
)

_COMMENTED_STATES = frozenset({"COMMENTED", "CHANGES_REQUESTED"})
_DECISION_STATES = frozenset({"APPROVED", "CHANGES_REQUESTED"})
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")
_MARKDOWN_DECORATION_RE = re.compile(r"[*_`~]")
_TOKEN_RE = re.compile(
    r"[^\W_]+(?:['\N{RIGHT SINGLE QUOTATION MARK}-][^\W_]+)*", re.UNICODE
)
_SIMPLE_BOILERPLATE_RE = re.compile(
    r"^(?:"
    r"lgtm|sgtm|approved|(?:u?t)?ack(?:\s+[0-9a-f]{7,40})?|"
    r"(?:as\s+far\s+as\s+i\s+can\s+tell[, ]+)?"
    r"(?:(?:this|that|it|these|those|everything|overall)\s+)?"
    r"(?:looks?|seems?|is|are)\s+(?:good|great|fine|nice)(?:\s+to\s+me)?|"
    r"no\s+(?:issues?|problems?|concerns?)(?:\s+(?:were\s+)?found)?"
    r")"
    r"(?:[.!,:;+\-\s]|:\+1:|\N{THUMBS UP SIGN})*$",
    re.IGNORECASE,
)
_POSITIVE_ONLY_RE = re.compile(
    r"^(?:"
    r"no\s+(?:issues?|problems?|concerns?)\s+(?:found|detected)"
    r"(?:\s+across\s+\d+\s+files?)?|"
    r"(?:these|those|the)\s+[a-z0-9 -]+\s+(?:are|look)\s+"
    r"(?:really\s+)?(?:nice|good|great|fine)[.! ]+"
    r"(?:this|that|it|everything)\s+(?:is|looks)\s+"
    r"(?:really\s+)?(?:nice|good|great|fine)"
    r")"
    r"(?:[.!,:;+\-\s]|:\+1:|\N{THUMBS UP SIGN})*$",
    re.IGNORECASE,
)

SourceKind = Literal["review_thread", "orphan_inline", "review_body"]
QualityRoute = Literal[
    "active_defect",
    "clean_candidate",
    "clean_quorum",
    "both",
    "none",
]
QualityStatus = Literal["accepted", "rejected"]
ReadinessStatus = Literal["ready", "refetch_required", "not_applicable"]


class FilterInputError(ValueError):
    """A source row cannot be evaluated safely."""


def canonical_json_bytes(value: Any) -> bytes:
    """Return the canonical UTF-8 representation used by filter receipts."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _nonempty_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _visible_text(value: Any) -> str:
    text = _nonempty_text(value)
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", _HTML_COMMENT_RE.sub(" ", text)).strip()


def _token_count(value: str) -> int:
    return len(_TOKEN_RE.findall(value))


def _is_simple_boilerplate(value: str) -> bool:
    plain = _WHITESPACE_RE.sub(" ", _MARKDOWN_DECORATION_RE.sub("", value)).strip()
    return bool(
        _SIMPLE_BOILERPLATE_RE.fullmatch(plain.casefold())
        or _POSITIVE_ONLY_RE.fullmatch(plain.casefold())
    )


def _parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        result = datetime.fromisoformat(text)
    except ValueError:
        return None
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


def _login(value: Any) -> str:
    return str(value or "").strip()


def _same_actor(left: Any, right: Any) -> bool:
    left_login = _login(left)
    right_login = _login(right)
    return bool(
        left_login and right_login and left_login.casefold() == right_login.casefold()
    )


def _is_bot(login: Any, author_type: Any = None) -> bool:
    name = _login(login).casefold()
    return str(author_type or "").casefold() == "bot" or name.endswith("[bot]")


def _comment_id(value: Mapping[str, Any]) -> str | None:
    raw = value.get("id")
    return None if raw in (None, "") else str(raw)


def _snapshot(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _first_snapshot(*values: Any) -> str | None:
    for value in values:
        snapshot = _snapshot(value)
        if snapshot is not None:
            return snapshot
    return None


@dataclass(frozen=True)
class FilterPolicy:
    """Frozen mechanical thresholds and handoff behavior for one policy.

    Candidate admission requires one approval; downstream certification
    requires two. Complete-evidence and quorum policies require two approvers.
    """

    policy_version: str = FILTER_POLICY_VERSION
    min_source_chars: int = 20
    min_source_tokens: int = 3
    clean_candidate_min_approvers: int = 1
    clean_min_approvers: int = 2

    def __post_init__(self) -> None:
        if self.policy_version not in SUPPORTED_FILTER_POLICY_VERSIONS:
            raise ValueError(f"unsupported filter policy: {self.policy_version}")
        if self.min_source_chars < 1 or self.min_source_tokens < 1:
            raise ValueError("source text thresholds must be positive")
        if (
            self.uses_flexible_clean_admission
            and self.clean_candidate_min_approvers != 1
        ):
            raise ValueError("clean candidate admission must require one approver")
        if self.uses_flexible_clean_admission and self.clean_min_approvers != 2:
            raise ValueError(
                "Candidate default clean certification must require two approvers"
            )
        if not self.uses_flexible_clean_admission and self.clean_min_approvers < 2:
            raise ValueError(
                "default clean certification must require at least two approvers"
            )

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "policy_version": self.policy_version,
            "min_source_chars": self.min_source_chars,
            "min_source_tokens": self.min_source_tokens,
            "clean_min_approvers": self.clean_min_approvers,
            "defect_source_kinds": [
                "review_thread_root",
                "orphan_inline_component_root",
                "commented_or_changes_requested_review_body",
            ],
            "defect_source_actor": "non_author_human_or_bot",
            "excluded_as_defect_source": [
                "approval_review_body",
                "issue_comment",
                "pr_author_message",
                "simple_boilerplate",
            ],
            "activity": {
                "multiple_source_minimum": 2,
                "single_source_followups": [
                    "reply_by_other_actor",
                    "thread_resolved",
                    "source_outdated",
                    "nonfinal_snapshot",
                    "later_independent_review_decision",
                ],
            },
            "clean": {
                "reviewer_kind": "human",
                "snapshot": "exact_final_head",
                "distinct_exact_head_approvals": self.clean_min_approvers,
                "latest_exact_head_objectors_allowed": 0,
            },
            "not_used_as_quality_gates": [
                "language_ratio",
                "pr_duration",
                "commit_count",
                "raw_comment_count",
                "changed_file_count",
            ],
        }
        if self.uses_flexible_clean_admission:
            # Admit a broad candidate once, then record both approver thresholds
            # for downstream clean certification.
            payload.pop("clean_min_approvers")
            payload["clean_candidate_min_approvers"] = (
                self.clean_candidate_min_approvers
            )
            payload["clean_default_certification_min_approvers"] = (
                self.clean_min_approvers
            )
            payload["clean"] = {
                "reviewer_kind": "human",
                "snapshot": "exact_final_head",
                "candidate_admission": {
                    "distinct_exact_head_approvals": (
                        self.clean_candidate_min_approvers
                    ),
                    "latest_exact_head_objectors_allowed": 0,
                },
                "reported_exact_head_approver_thresholds": [1, 2],
                "default_downstream_certification_minimum": (self.clean_min_approvers),
            }
        if not self.requires_collection_evidence:
            not_used = payload["not_used_as_quality_gates"]
            assert isinstance(not_used, list)
            not_used.extend(
                [
                    "collection_receipt_completeness",
                    "source_snapshot_anchor_completeness",
                ]
            )
            payload["handoff"] = {
                "episode_input_selection": "all_quality_accepted_prs",
                "collection_receipt_required": False,
                "source_snapshot_anchor_required": False,
            }
        return payload

    @property
    def requires_collection_evidence(self) -> bool:
        return self.policy_version == COMPLETE_EVIDENCE_FILTER_POLICY

    @property
    def uses_flexible_clean_admission(self) -> bool:
        return self.policy_version == FILTER_POLICY_VERSION

    @property
    def decision_schema_version(self) -> str:
        if self.requires_collection_evidence:
            return COMPLETE_EVIDENCE_DECISION_SCHEMA
        if self.policy_version == QUORUM_FILTER_POLICY:
            return QUORUM_DECISION_SCHEMA
        return DECISION_SCHEMA_VERSION

    @property
    def sha256(self) -> str:
        return canonical_sha256(self.as_dict())


@dataclass(frozen=True)
class SourceUnit:
    unit_ref: str
    kind: SourceKind
    author: str
    author_kind: Literal["human", "bot"]
    occurred_at: datetime | None
    snapshot: str | None
    char_count: int
    token_count: int
    activity_signals: tuple[str, ...]

    @property
    def has_activity(self) -> bool:
        return bool(self.activity_signals)

    @property
    def has_snapshot_anchor(self) -> bool:
        return self.snapshot is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "unit_ref": self.unit_ref,
            "kind": self.kind,
            "author_kind": self.author_kind,
            "source_snapshot_present": self.has_snapshot_anchor,
            "char_count": self.char_count,
            "token_count": self.token_count,
            "activity_signals": list(self.activity_signals),
        }


@dataclass(frozen=True)
class FilterDecision:
    repo: str
    pr_number: int
    source_sha256: str
    quality_status: QualityStatus
    quality_route: QualityRoute
    reason_codes: tuple[str, ...]
    source_units: tuple[SourceUnit, ...]
    defect_activity_satisfied: bool
    clean_candidate_admission_satisfied: bool
    clean_exact_head_eligible_at_1: bool
    clean_exact_head_eligible_at_2: bool
    exact_head_approver_count: int
    latest_exact_head_objector_count: int
    raw_review_unit_count: int
    readiness_status: ReadinessStatus
    readiness_reasons: tuple[str, ...]
    collection_receipt_complete: bool | None
    source_anchor_ready: bool | None
    policy_version: str
    decision_schema_version: str
    policy_sha256: str

    @property
    def accepted(self) -> bool:
        return self.quality_status == "accepted"

    @property
    def episode_ready(self) -> bool:
        return self.accepted and self.readiness_status == "ready"

    @property
    def estimated_agent_requests(self) -> int:
        return self.raw_review_unit_count + 1

    @property
    def clean_quorum_satisfied(self) -> bool:
        """Whether the final head meets the two-approver certification threshold."""

        return self.clean_exact_head_eligible_at_2

    def as_dict(
        self,
        *,
        source_path: str | None = None,
        source_line: int | None = None,
        language: str = "",
    ) -> dict[str, Any]:
        source_kind_counts = Counter(unit.kind for unit in self.source_units)
        response_signal_counts = Counter(
            signal for unit in self.source_units for signal in unit.activity_signals
        )
        payload: dict[str, Any] = {
            "schema_version": self.decision_schema_version,
            "policy_version": self.policy_version,
            "policy_sha256": self.policy_sha256,
            "repo": self.repo,
            "pr_number": self.pr_number,
            "source_sha256": self.source_sha256,
            "quality": {
                "status": self.quality_status,
                "route": self.quality_route,
                "reason_codes": list(self.reason_codes),
                "defect_activity_satisfied": self.defect_activity_satisfied,
                "qualifying_source_unit_count": len(self.source_units),
                "source_kind_counts": dict(sorted(source_kind_counts.items())),
                "response_signal_counts": dict(sorted(response_signal_counts.items())),
                "exact_head_approver_count": self.exact_head_approver_count,
                "latest_exact_head_objector_count": (
                    self.latest_exact_head_objector_count
                ),
                "source_units": [unit.as_dict() for unit in self.source_units],
            },
            "readiness": {
                "status": self.readiness_status,
                "reason_codes": list(self.readiness_reasons),
            },
            "cost": {
                "raw_review_unit_count": self.raw_review_unit_count,
                "estimated_agent_requests": self.estimated_agent_requests,
            },
        }
        if self.policy_version != FILTER_POLICY_VERSION:
            payload["quality"]["clean_quorum_satisfied"] = self.clean_quorum_satisfied
        else:
            payload["quality"].update(
                {
                    "clean_candidate_admission_satisfied": (
                        self.clean_candidate_admission_satisfied
                    ),
                    "clean_exact_head_approver_thresholds": {
                        "eligible_at_1": self.clean_exact_head_eligible_at_1,
                        "eligible_at_2": self.clean_exact_head_eligible_at_2,
                        "default_certification_minimum": 2,
                    },
                }
            )
        if self.policy_version == COMPLETE_EVIDENCE_FILTER_POLICY:
            payload["readiness"].update(
                {
                    "collection_receipt_complete": self.collection_receipt_complete,
                    "source_anchor_ready": self.source_anchor_ready,
                }
            )
        else:
            payload["readiness"].update(
                {
                    "collection_receipt_required": False,
                    "source_snapshot_anchor_required": False,
                }
            )
        if source_path is not None or source_line is not None or language:
            payload["source"] = {
                "path": source_path,
                "line": source_line,
                "language": language,
            }
        return payload


@dataclass(frozen=True)
class _ReviewEvent:
    author: str
    state: str
    occurred_at: datetime | None
    ordinal: int


@dataclass(frozen=True)
class _CommentOccurrence:
    value: Mapping[str, Any]
    review: Mapping[str, Any] | None
    ordinal: int
    synthetic_ref: str

    @property
    def id(self) -> str | None:
        return _comment_id(self.value)

    @property
    def author(self) -> str:
        return _login(self.value.get("author"))

    @property
    def occurred_at(self) -> datetime | None:
        return _parse_datetime(self.value.get("created_at"))

    @property
    def snapshot(self) -> str | None:
        review_commit = self.review.get("commit_id") if self.review else None
        return _first_snapshot(
            self.value.get("original_commit_id"),
            review_commit,
            self.value.get("commit_id"),
        )

    @property
    def author_type(self) -> Any:
        if self.value.get("author_type") is not None:
            return self.value.get("author_type")
        return self.review.get("author_type") if self.review else None


def _require_pr_identity(pr: Mapping[str, Any]) -> tuple[str, int, str]:
    repo = str(pr.get("repo") or "").strip()
    number = pr.get("number")
    author = _login(pr.get("author"))
    if not repo or "/" not in repo:
        raise FilterInputError("repo must be a non-empty owner/name string")
    if type(number) is not int or number <= 0:
        raise FilterInputError("number must be a positive integer")
    if not author:
        raise FilterInputError("author must be non-empty")
    for field in ("reviews", "review_threads", "issue_comments", "commits"):
        value = pr.get(field, [])
        if value is not None and not isinstance(value, list):
            raise FilterInputError(f"{field} must be a list")
        if isinstance(value, list) and any(
            not isinstance(item, Mapping) for item in value
        ):
            raise FilterInputError(f"{field} entries must be objects")
    for field in ("reviews", "review_threads"):
        for item in pr.get(field) or []:
            comments = item.get("comments", [])
            if comments is not None and not isinstance(comments, list):
                raise FilterInputError(f"{field}.comments must be a list")
            if isinstance(comments, list) and any(
                not isinstance(comment, Mapping) for comment in comments
            ):
                raise FilterInputError(f"{field}.comments entries must be objects")
    return repo, number, author


def _qualifying_body(body: Any, policy: FilterPolicy) -> tuple[str, int, int] | None:
    visible = _visible_text(body)
    if not visible or _is_simple_boilerplate(visible):
        return None
    chars = len(visible)
    tokens = _token_count(visible)
    if chars < policy.min_source_chars or tokens < policy.min_source_tokens:
        return None
    return visible, chars, tokens


def _review_events(reviews: Sequence[Any], pr_author: str) -> list[_ReviewEvent]:
    result: list[_ReviewEvent] = []
    for ordinal, raw in enumerate(reviews):
        if not isinstance(raw, Mapping):
            continue
        author = _login(raw.get("author"))
        state = str(raw.get("state") or "").upper()
        if (
            not author
            or _same_actor(author, pr_author)
            or state not in _DECISION_STATES
        ):
            continue
        result.append(
            _ReviewEvent(
                author=author,
                state=state,
                occurred_at=_parse_datetime(raw.get("submitted_at")),
                ordinal=ordinal,
            )
        )
    return result


def _later_independent_decision(
    events: Sequence[_ReviewEvent],
    *,
    source_author: str,
    source_at: datetime | None,
    source_review_ordinal: int | None,
) -> bool:
    for event in events:
        if _same_actor(event.author, source_author):
            continue
        if source_at is not None and event.occurred_at is not None:
            if event.occurred_at > source_at:
                return True
        elif (
            source_review_ordinal is not None and event.ordinal > source_review_ordinal
        ):
            return True
    return False


def _nonfinal_snapshot(snapshot: str | None, head: str | None) -> bool:
    return bool(snapshot and head and snapshot.casefold() != head.casefold())


def _source_signals(
    *,
    source: _CommentOccurrence | None,
    source_author: str,
    source_at: datetime | None,
    source_snapshot: str | None,
    head_snapshot: str | None,
    other_comments: Sequence[_CommentOccurrence] = (),
    thread_resolved: bool = False,
    source_outdated: bool = False,
    review_events: Sequence[_ReviewEvent],
    source_review_ordinal: int | None,
) -> tuple[str, ...]:
    del source  # Kept explicit in the call sites as a reminder of the unit root.
    signals: set[str] = set()
    if any(
        item.author
        and not _same_actor(item.author, source_author)
        and (
            source_at is None
            or item.occurred_at is None
            or item.occurred_at >= source_at
        )
        for item in other_comments
    ):
        signals.add("reply_by_other_actor")
    if thread_resolved:
        signals.add("thread_resolved")
    if source_outdated:
        signals.add("source_outdated")
    if _nonfinal_snapshot(source_snapshot, head_snapshot):
        signals.add("nonfinal_snapshot")
    if _later_independent_decision(
        review_events,
        source_author=source_author,
        source_at=source_at,
        source_review_ordinal=source_review_ordinal,
    ):
        signals.add("later_independent_review_decision")
    return tuple(sorted(signals))


def _make_source_unit(
    *,
    unit_ref: str,
    kind: SourceKind,
    author: str,
    author_type: Any,
    body: Any,
    occurred_at: datetime | None,
    snapshot: str | None,
    activity_signals: tuple[str, ...],
    pr_author: str,
    policy: FilterPolicy,
) -> SourceUnit | None:
    if not author or _same_actor(author, pr_author):
        return None
    qualified = _qualifying_body(body, policy)
    if qualified is None:
        return None
    _visible, chars, tokens = qualified
    return SourceUnit(
        unit_ref=unit_ref,
        kind=kind,
        author=author,
        author_kind="bot" if _is_bot(author, author_type) else "human",
        occurred_at=occurred_at,
        snapshot=snapshot,
        char_count=chars,
        token_count=tokens,
        activity_signals=activity_signals,
    )


def _review_comment_occurrences(
    reviews: Sequence[Any],
) -> tuple[list[_CommentOccurrence], dict[str, _CommentOccurrence]]:
    result: list[_CommentOccurrence] = []
    by_id: dict[str, _CommentOccurrence] = {}
    ordinal = 0
    for review_index, review_raw in enumerate(reviews):
        if not isinstance(review_raw, Mapping):
            continue
        for comment_index, comment_raw in enumerate(review_raw.get("comments") or []):
            if not isinstance(comment_raw, Mapping):
                continue
            occurrence = _CommentOccurrence(
                value=comment_raw,
                review=review_raw,
                ordinal=ordinal,
                synthetic_ref=f"review:{review_index}:comment:{comment_index}",
            )
            ordinal += 1
            result.append(occurrence)
            if occurrence.id is not None:
                by_id[occurrence.id] = occurrence
    return result, by_id


def _merge_thread_occurrence(
    thread_value: Mapping[str, Any],
    review_occurrence: _CommentOccurrence | None,
    *,
    ordinal: int,
    synthetic_ref: str,
) -> _CommentOccurrence:
    merged = dict(thread_value)
    review = review_occurrence.review if review_occurrence else None
    if review_occurrence is not None:
        for key, value in review_occurrence.value.items():
            if value not in (None, ""):
                merged[key] = value
    return _CommentOccurrence(
        value=merged,
        review=review,
        ordinal=ordinal,
        synthetic_ref=synthetic_ref,
    )


def _thread_sources(
    threads: Sequence[Any],
    *,
    review_by_id: Mapping[str, _CommentOccurrence],
    review_events: Sequence[_ReviewEvent],
    pr_author: str,
    head_snapshot: str | None,
    policy: FilterPolicy,
) -> tuple[list[SourceUnit], set[str], int]:
    units: list[SourceUnit] = []
    claimed_ids: set[str] = set()
    nonempty_units = 0
    for thread_index, raw_thread in enumerate(threads):
        if not isinstance(raw_thread, Mapping):
            continue
        comments: list[_CommentOccurrence] = []
        for position, raw_comment in enumerate(raw_thread.get("comments") or []):
            if not isinstance(raw_comment, Mapping):
                continue
            comment_id = _comment_id(raw_comment)
            if comment_id is not None:
                claimed_ids.add(comment_id)
            comments.append(
                _merge_thread_occurrence(
                    raw_comment,
                    review_by_id.get(comment_id) if comment_id is not None else None,
                    ordinal=position,
                    synthetic_ref=f"thread:{thread_index}:comment:{position}",
                )
            )
        visible_comments = [
            item for item in comments if _visible_text(item.value.get("body"))
        ]
        if not visible_comments:
            continue
        nonempty_units += 1
        roots = [
            item
            for item in visible_comments
            if item.value.get("in_reply_to_id") in (None, "")
        ]
        root = roots[0] if roots else visible_comments[0]
        root_position = visible_comments.index(root)
        replies = visible_comments[root_position + 1 :]
        snapshot = root.snapshot
        # ``_CommentOccurrence.ordinal`` is the within-review-comment order, not
        # the review order.  Timestamp ordering is authoritative for inline roots.
        signals = _source_signals(
            source=root,
            source_author=root.author,
            source_at=root.occurred_at,
            source_snapshot=snapshot,
            head_snapshot=head_snapshot,
            other_comments=replies,
            thread_resolved=bool(raw_thread.get("is_resolved")),
            source_outdated=bool(
                raw_thread.get("is_outdated") or root.value.get("is_outdated")
            ),
            review_events=review_events,
            source_review_ordinal=None,
        )
        thread_id = raw_thread.get("id")
        unit = _make_source_unit(
            unit_ref=(
                f"review_thread:{thread_id}"
                if thread_id not in (None, "")
                else f"review_thread:index:{thread_index}"
            ),
            kind="review_thread",
            author=root.author,
            author_type=root.author_type,
            body=root.value.get("body"),
            occurred_at=root.occurred_at,
            snapshot=snapshot,
            activity_signals=signals,
            pr_author=pr_author,
            policy=policy,
        )
        if unit is not None:
            units.append(unit)
    return units, claimed_ids, nonempty_units


def _component_indices(
    occurrences: Sequence[_CommentOccurrence],
) -> list[list[int]]:
    id_to_index = {
        item.id: index for index, item in enumerate(occurrences) if item.id is not None
    }
    adjacency: dict[int, set[int]] = defaultdict(set)
    for index, item in enumerate(occurrences):
        adjacency[index]
        parent = item.value.get("in_reply_to_id")
        parent_index = (
            id_to_index.get(str(parent)) if parent not in (None, "") else None
        )
        if parent_index is not None:
            adjacency[index].add(parent_index)
            adjacency[parent_index].add(index)
    result: list[list[int]] = []
    seen: set[int] = set()
    for index in range(len(occurrences)):
        if index in seen:
            continue
        pending = [index]
        component: list[int] = []
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            component.append(current)
            pending.extend(adjacency[current] - seen)
        result.append(sorted(component, key=lambda item: occurrences[item].ordinal))
    return result


def _orphan_sources(
    review_occurrences: Sequence[_CommentOccurrence],
    *,
    claimed_ids: set[str],
    review_events: Sequence[_ReviewEvent],
    pr_author: str,
    head_snapshot: str | None,
    policy: FilterPolicy,
) -> tuple[list[SourceUnit], int]:
    leftovers = [
        item
        for item in review_occurrences
        if item.id is None or item.id not in claimed_ids
    ]
    units: list[SourceUnit] = []
    nonempty_units = 0
    for component_number, indices in enumerate(_component_indices(leftovers)):
        component = [leftovers[index] for index in indices]
        visible = [item for item in component if _visible_text(item.value.get("body"))]
        if not visible:
            continue
        nonempty_units += 1
        component_ids = {item.id for item in component if item.id is not None}
        roots = [
            item
            for item in visible
            if item.value.get("in_reply_to_id") in (None, "")
            or str(item.value.get("in_reply_to_id")) not in component_ids
        ]
        root = roots[0] if roots else visible[0]
        root_index = visible.index(root)
        replies = visible[root_index + 1 :]
        signals = _source_signals(
            source=root,
            source_author=root.author,
            source_at=root.occurred_at,
            source_snapshot=root.snapshot,
            head_snapshot=head_snapshot,
            other_comments=replies,
            source_outdated=bool(root.value.get("is_outdated")),
            review_events=review_events,
            source_review_ordinal=None,
        )
        root_ref = root.id or root.synthetic_ref
        unit = _make_source_unit(
            unit_ref=f"orphan_inline:{root_ref or component_number}",
            kind="orphan_inline",
            author=root.author,
            author_type=root.author_type,
            body=root.value.get("body"),
            occurred_at=root.occurred_at,
            snapshot=root.snapshot,
            activity_signals=signals,
            pr_author=pr_author,
            policy=policy,
        )
        if unit is not None:
            units.append(unit)
    return units, nonempty_units


def _review_body_sources(
    reviews: Sequence[Any],
    *,
    review_events: Sequence[_ReviewEvent],
    pr_author: str,
    head_snapshot: str | None,
    policy: FilterPolicy,
) -> tuple[list[SourceUnit], int]:
    units: list[SourceUnit] = []
    nonempty_units = 0
    for review_index, raw_review in enumerate(reviews):
        if not isinstance(raw_review, Mapping):
            continue
        body = raw_review.get("body")
        if _visible_text(body):
            nonempty_units += 1
        state = str(raw_review.get("state") or "").upper()
        if state not in _COMMENTED_STATES:
            continue
        author = _login(raw_review.get("author"))
        occurred_at = _parse_datetime(raw_review.get("submitted_at"))
        snapshot = _snapshot(raw_review.get("commit_id"))
        signals = _source_signals(
            source=None,
            source_author=author,
            source_at=occurred_at,
            source_snapshot=snapshot,
            head_snapshot=head_snapshot,
            review_events=review_events,
            source_review_ordinal=review_index,
        )
        review_id = raw_review.get("id")
        unit = _make_source_unit(
            unit_ref=(
                f"review_body:{review_id}"
                if review_id not in (None, "")
                else f"review_body:index:{review_index}"
            ),
            kind="review_body",
            author=author,
            author_type=raw_review.get("author_type"),
            body=body,
            occurred_at=occurred_at,
            snapshot=snapshot,
            activity_signals=signals,
            pr_author=pr_author,
            policy=policy,
        )
        if unit is not None:
            units.append(unit)
    return units, nonempty_units


def _clean_approval_evidence(
    reviews: Sequence[Any],
    *,
    pr_author: str,
    head_snapshot: str | None,
    policy: FilterPolicy,
) -> tuple[bool, bool, bool, int, int]:
    if head_snapshot is None:
        return False, False, False, 0, 0
    latest: dict[str, tuple[tuple[datetime, int], str]] = {}
    approver_logins: set[str] = set()
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    for review_index, raw_review in enumerate(reviews):
        if not isinstance(raw_review, Mapping):
            continue
        author = _login(raw_review.get("author"))
        if (
            not author
            or _same_actor(author, pr_author)
            or _is_bot(author, raw_review.get("author_type"))
            or (_snapshot(raw_review.get("commit_id")) or "").casefold()
            != head_snapshot.casefold()
        ):
            continue
        state = str(raw_review.get("state") or "").upper()
        if policy.uses_flexible_clean_admission and state not in _DECISION_STATES:
            # COMMENTED does not revoke or supersede an exact-head approval or
            # changes-requested decision.
            continue
        key = author.casefold()
        if state == "APPROVED":
            approver_logins.add(key)
        occurred = _parse_datetime(raw_review.get("submitted_at")) or epoch
        ordering = (occurred, review_index)
        previous = latest.get(key)
        if previous is None or ordering > previous[0]:
            latest[key] = (ordering, state)
    approvers = len(approver_logins)
    objectors = sum(
        state == "CHANGES_REQUESTED" for _ordering, state in latest.values()
    )
    eligible_at_1 = approvers >= 1 and objectors == 0
    eligible_at_2 = approvers >= 2 and objectors == 0
    admission_minimum = (
        policy.clean_candidate_min_approvers
        if policy.uses_flexible_clean_admission
        else policy.clean_min_approvers
    )
    admitted = approvers >= admission_minimum and objectors == 0
    return admitted, eligible_at_1, eligible_at_2, approvers, objectors


def _receipt_status(pr: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    raw = pr.get(GITHUB_COLLECTION_RECEIPT_FIELD)
    if raw is None:
        return False, ("collection_receipt_missing",)
    if (
        not isinstance(raw, Mapping)
        or raw.get("schema_version") != GITHUB_COLLECTION_RECEIPT_SCHEMA_VERSION
        or not isinstance(raw.get("collections"), Mapping)
    ):
        return False, ("collection_receipt_invalid",)
    collections = raw["collections"]
    reviews = [item for item in (pr.get("reviews") or []) if isinstance(item, Mapping)]
    threads = [
        item for item in (pr.get("review_threads") or []) if isinstance(item, Mapping)
    ]
    observed = {
        "reviews": len(reviews),
        "review_comments": sum(len(item.get("comments") or []) for item in reviews),
        "reviewThreads": len(threads),
        "review_thread_comments": sum(
            len(item.get("comments") or []) for item in threads
        ),
        "comments": sum(
            isinstance(item, Mapping) for item in (pr.get("issue_comments") or [])
        ),
    }
    incomplete: list[str] = []
    for name, count in observed.items():
        item = collections.get(name)
        if not (
            isinstance(item, Mapping)
            and item.get("hasNextPage") is False
            and type(item.get("fetched")) is int
            and type(item.get("total")) is int
            and item.get("fetched") == item.get("total") == count
        ):
            incomplete.append(f"collection_incomplete:{name}")
    return not incomplete, tuple(incomplete)


def _raw_review_unit_count(
    *,
    native_thread_units: int,
    orphan_units: int,
    review_body_units: int,
    issue_comments: Sequence[Any],
) -> int:
    issue_units = sum(
        isinstance(item, Mapping) and bool(_visible_text(item.get("body")))
        for item in issue_comments
    )
    return native_thread_units + orphan_units + review_body_units + issue_units


def evaluate_pr(
    pr: Mapping[str, Any],
    *,
    policy: FilterPolicy | None = None,
) -> FilterDecision:
    """Evaluate one mined PR and return a deterministic, auditable decision."""

    if not isinstance(pr, Mapping):
        raise FilterInputError("PR row must be a JSON object")
    selected_policy = policy or FilterPolicy()
    repo, number, pr_author = _require_pr_identity(pr)
    reviews = pr.get("reviews") or []
    threads = pr.get("review_threads") or []
    issue_comments = pr.get("issue_comments") or []
    assert isinstance(reviews, list)
    assert isinstance(threads, list)
    assert isinstance(issue_comments, list)
    head = _snapshot(pr.get("head_commit"))

    events = _review_events(reviews, pr_author)
    review_comments, review_by_id = _review_comment_occurrences(reviews)
    thread_units, claimed_ids, native_thread_units = _thread_sources(
        threads,
        review_by_id=review_by_id,
        review_events=events,
        pr_author=pr_author,
        head_snapshot=head,
        policy=selected_policy,
    )
    orphan_units, orphan_raw_units = _orphan_sources(
        review_comments,
        claimed_ids=claimed_ids,
        review_events=events,
        pr_author=pr_author,
        head_snapshot=head,
        policy=selected_policy,
    )
    review_body_units, review_body_raw_units = _review_body_sources(
        reviews,
        review_events=events,
        pr_author=pr_author,
        head_snapshot=head,
        policy=selected_policy,
    )
    source_units = tuple(thread_units + orphan_units + review_body_units)
    defect_active = len(source_units) >= 2 or (
        len(source_units) == 1 and source_units[0].has_activity
    )
    (
        clean_candidate,
        eligible_at_1,
        eligible_at_2,
        approvers,
        objectors,
    ) = _clean_approval_evidence(
        reviews,
        pr_author=pr_author,
        head_snapshot=head,
        policy=selected_policy,
    )
    if defect_active and clean_candidate:
        route: QualityRoute = "both"
    elif defect_active:
        route = "active_defect"
    elif clean_candidate:
        route = (
            "clean_candidate"
            if selected_policy.uses_flexible_clean_admission
            else "clean_quorum"
        )
    else:
        route = "none"
    accepted = route != "none"
    reasons: tuple[str, ...]
    if route == "both":
        clean_reason = (
            "clean_candidate_admission"
            if selected_policy.uses_flexible_clean_admission
            else "clean_exact_head_quorum"
        )
        reasons = ("active_defect_episode", clean_reason)
    elif route == "active_defect":
        reasons = ("active_defect_episode",)
    elif route == "clean_quorum":
        reasons = ("clean_exact_head_quorum",)
    elif route == "clean_candidate":
        reasons = ("clean_candidate_admission",)
    elif len(source_units) == 1:
        reasons = ("inactive_single_source",)
    else:
        reasons = ("no_qualifying_supervision",)

    receipt_complete: bool | None = None
    source_anchor_ready: bool | None = None
    if not accepted:
        readiness_reasons: list[str] = []
        readiness: ReadinessStatus = "not_applicable"
    elif not selected_policy.requires_collection_evidence:
        # Current policies intentionally do not inspect collection receipts or require a
        # snapshot anchor for handoff.  Snapshot metadata may still contribute
        # one of the structural activity signals when it happens to be present.
        readiness_reasons = []
        readiness = "ready"
    else:
        receipt_complete, receipt_reasons = _receipt_status(pr)
        source_anchor_ready = bool(
            (
                not defect_active
                or any(unit.has_snapshot_anchor for unit in source_units)
            )
            and (not clean_candidate or head)
        )
        readiness_reasons = list(receipt_reasons)
        if not source_anchor_ready:
            readiness_reasons.append("source_snapshot_anchor_missing")
        readiness = (
            "ready" if receipt_complete and source_anchor_ready else "refetch_required"
        )
    return FilterDecision(
        repo=repo,
        pr_number=number,
        source_sha256=canonical_sha256(pr),
        quality_status="accepted" if accepted else "rejected",
        quality_route=route,
        reason_codes=reasons,
        source_units=source_units,
        defect_activity_satisfied=defect_active,
        clean_candidate_admission_satisfied=clean_candidate,
        clean_exact_head_eligible_at_1=eligible_at_1,
        clean_exact_head_eligible_at_2=eligible_at_2,
        exact_head_approver_count=approvers,
        latest_exact_head_objector_count=objectors,
        raw_review_unit_count=_raw_review_unit_count(
            native_thread_units=native_thread_units,
            orphan_units=orphan_raw_units,
            review_body_units=review_body_raw_units,
            issue_comments=issue_comments,
        ),
        readiness_status=readiness,
        readiness_reasons=tuple(readiness_reasons),
        collection_receipt_complete=receipt_complete,
        source_anchor_ready=source_anchor_ready,
        policy_version=selected_policy.policy_version,
        decision_schema_version=selected_policy.decision_schema_version,
        policy_sha256=selected_policy.sha256,
    )


__all__ = [
    "DECISION_SCHEMA_VERSION",
    "FILTER_POLICY_VERSION",
    "COMPLETE_EVIDENCE_DECISION_SCHEMA",
    "COMPLETE_EVIDENCE_FILTER_POLICY",
    "QUORUM_DECISION_SCHEMA",
    "QUORUM_FILTER_POLICY",
    "SUPPORTED_FILTER_POLICY_VERSIONS",
    "FilterDecision",
    "FilterInputError",
    "FilterPolicy",
    "SourceUnit",
    "canonical_json_bytes",
    "canonical_sha256",
    "evaluate_pr",
]
