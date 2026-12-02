"""Shared timeline parsing and stable message/event identities."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping


@dataclass
class Message:
    raw_ref: str
    kind: str
    body: str
    occurred_at: str | None
    actor: str
    actor_type: str
    attributes: dict[str, Any]
    target_snapshot_ref: str | None
    review_id: str | None = None
    review_state: str | None = None
    thread_key: str | None = None
    thread_ref: str | None = None
    reply_to_raw_ref: str | None = None
    reply_to_message_ref: str | None = None
    agent_check_required: bool = True
    source_time_exclusion_reason: str | None = None
    message_ref: str = ""
    event_id: str = ""
@dataclass
class TimelineUnit:
    key: str
    kind: str
    occurred_at: str | None
    payload: dict[str, Any]
    event_keys: list[str] = field(default_factory=list)
def _json_dumps(value: Any, *, indent: int | None = 2, sort_keys: bool = True) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=indent,
        sort_keys=sort_keys,
    )
def _time_key(value: str | None) -> tuple[int, str]:
    if not value:
        return (1, "")
    return (0, value)
def _usable_event_time(value: Any) -> str | None:
    """Treat the miner's Unix-epoch sentinel as unknown, while preserving raw data."""

    rendered = str(value or "")
    if not rendered or rendered.startswith("1970-01-01T00:00:00"):
        return None
    return rendered
def _parse_datetime(value: Any) -> datetime | None:
    rendered = str(value or "")
    if not rendered:
        return None
    try:
        parsed = datetime.fromisoformat(rendered.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
def _episode_terminal_time(pr: dict[str, Any]) -> str | None:
    """Return the explicit final merge/close boundary recorded for this PR."""

    if _parse_datetime(pr.get("merged_at")) is not None:
        return str(pr["merged_at"])
    if _parse_datetime(pr.get("closed_at")) is not None:
        return str(pr["closed_at"])
    if not pr.get("merged") and str(pr.get("state") or "").upper() not in {
        "CLOSED",
        "MERGED",
    }:
        return None
    candidates = []
    for event in pr.get("timeline_events") or []:
        if str(event.get("event_type") or "") not in {
            "MergedEvent",
            "ClosedEvent",
        }:
            continue
        value = _usable_event_time(event.get("created_at"))
        if _parse_datetime(value) is not None:
            candidates.append(str(value))
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda value: (
            _parse_datetime(value) or datetime.min.replace(tzinfo=timezone.utc)
        ),
    )
def _occurs_after(value: Any, boundary: Any) -> bool:
    occurred_at = _parse_datetime(value)
    boundary_at = _parse_datetime(boundary)
    return bool(occurred_at and boundary_at and occurred_at > boundary_at)
def _commit_comment_sidecar(pr: dict[str, Any]) -> dict[str, Any] | None:
    sidecar = pr.get("_crv2_commit_comment_threads")
    if sidecar is None:
        return None
    if not isinstance(sidecar, dict):
        raise ValueError("_crv2_commit_comment_threads must be an object")
    schema_version = str(sidecar.get("schema_version") or "")
    if schema_version != "pr_commit_comment_sidecar":
        raise ValueError(
            "unsupported commit-comment sidecar schema: "
            f"{schema_version or '(missing)'}"
        )
    if "threads" not in sidecar or not isinstance(sidecar.get("threads"), list):
        raise ValueError("commit-comment sidecar threads must be a list")
    return sidecar
def _pr_level_comment_snapshot() -> None:
    """Keep a PR-level comment unbound without an explicit head observation.

    A commit's authored/committed timestamp does not establish when that SHA
    became visible in the pull request.  Inferring a head from it would leak an
    unavailable push ordering into source-time judgment.
    """

    return None
def _merge_comment(primary: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    merged = dict(fallback)
    for key, value in primary.items():
        if value not in (None, "", []):
            merged[key] = value
        elif key not in merged:
            merged[key] = value
    return merged
_COMMAND_TOKEN = r"[A-Za-z0-9_.:+/-]+"
_COMMANDS_WITHOUT_ARGUMENTS = {
    "approve",
    "backport",
    "build",
    "clang-format-run",
    "claude",
    "close",
    "format",
    "hold",
    "lgtm",
    "merge",
    "ok-to-test",
    "rebase",
    "rebase-and-merge",
    "reopen",
    "rerun-all",
    "retest",
    "test",
    "unhold",
}
_COMMANDS_WITH_SIMPLE_ARGUMENTS = {
    "area",
    "azp",
    "backport",
    "bot",
    "cherry-pick",
    "gemini",
    "kind",
    "label",
    "lifecycle",
    "milestone",
    "morph",
    "override",
    "packit",
    "priority",
    "recheck",
    "remove-kind",
    "remove-label",
    "remove-lifecycle",
    "run",
    "sig",
    "test",
    "wg",
}
def _is_administrative_command_line(line: str) -> bool:
    """Recognize a command-only line without swallowing slash-led prose/paths."""

    stripped = line.strip()
    if re.fullmatch(
        r"@(?:codex|claude|gemini)(?:\[bot\])?\s+(?:review|rerun)",
        stripped,
        flags=re.IGNORECASE,
    ):
        return True
    bot_command_match = re.fullmatch(
        r"@(mergifyio|dependabot(?:\[bot\])?)\s+([A-Za-z0-9_-]+)(?:\s+(.+))?",
        stripped,
        flags=re.IGNORECASE,
    )
    if bot_command_match is not None:
        bot, command, arguments = bot_command_match.groups()
        allowed = (
            {"backport", "queue", "refresh", "requeue"}
            if bot.casefold() == "mergifyio"
            else {"merge", "rebase", "recreate"}
        )
        return command.casefold() in allowed and (
            not arguments
            or all(re.fullmatch(_COMMAND_TOKEN, token) for token in arguments.split())
        )
    if re.fullmatch(
        r"(?:bors|homu)\s+(?:r\+|r-|try|merge)",
        stripped,
        flags=re.IGNORECASE,
    ):
        return True
    no_argument_match = re.fullmatch(r"/([A-Za-z0-9][A-Za-z0-9_-]*)", stripped)
    if no_argument_match is not None:
        command = no_argument_match.group(1).casefold()
        return command in (
            _COMMANDS_WITHOUT_ARGUMENTS | _COMMANDS_WITH_SIMPLE_ARGUMENTS
        )

    match = re.fullmatch(r"/([A-Za-z0-9][A-Za-z0-9_-]*)\s+(.+)", stripped)
    if match is None:
        return False
    command, arguments = match.groups()
    command = command.casefold()

    if command in {"assign", "cc", "unassign", "uncc"}:
        return all(
            re.fullmatch(r"@[A-Za-z0-9][A-Za-z0-9_-]*", token)
            for token in arguments.split()
        )
    if command in {"approve", "lgtm"}:
        return arguments.casefold() == "cancel"
    if command not in _COMMANDS_WITH_SIMPLE_ARGUMENTS:
        return False
    return all(re.fullmatch(_COMMAND_TOKEN, token) for token in arguments.split())
def _is_administrative_issue_command(body: str) -> bool:
    """Return true only when the entire comment is administrative commands."""

    lines = [line.strip() for line in body.strip().splitlines() if line.strip()]
    if not lines:
        return False
    return all(_is_administrative_command_line(line) for line in lines)
def _same_instant(left: Any, right: Any, *, tolerance_seconds: int = 0) -> bool:
    if not left or not right:
        return False
    if str(left) == str(right):
        return True
    if tolerance_seconds <= 0:
        return False
    try:
        left_dt = datetime.fromisoformat(str(left).replace("Z", "+00:00"))
        right_dt = datetime.fromisoformat(str(right).replace("Z", "+00:00"))
    except ValueError:
        return False
    return abs((left_dt - right_dt).total_seconds()) <= tolerance_seconds
def _timeline_review_is_mirrored(
    event: dict[str, Any], reviews: Iterable[dict[str, Any]]
) -> bool:
    """Join the lossy timeline review projection to one detailed review."""

    event_actor = str(event.get("actor") or "").casefold()
    event_state = str((event.get("details") or {}).get("state") or "").upper()
    matches = []
    for review in reviews:
        if not _same_instant(event.get("created_at"), review.get("submitted_at")):
            continue
        if event_actor != str(review.get("author") or "").casefold():
            continue
        review_state = str(review.get("state") or "").upper()
        if event_state and review_state and event_state != review_state:
            continue
        matches.append(review)
    return len(matches) == 1
def _canonical_timeline_events(
    pr: dict[str, Any],
) -> list[tuple[int, dict[str, Any]]]:
    """Drop exact duplicates and platform mirrors, retaining unique actions."""

    source_events = list(enumerate(pr.get("timeline_events") or [], start=1))
    has_merge_event = any(
        str(event.get("event_type") or "") == "MergedEvent"
        for _index, event in source_events
    )
    seen: set[str] = set()
    retained: list[tuple[int, dict[str, Any]]] = []
    for index, event in source_events:
        signature = _json_dumps(event, indent=None)
        if signature in seen:
            continue
        seen.add(signature)

        event_type = str(event.get("event_type") or "")
        if event_type == "PullRequestReview" and _timeline_review_is_mirrored(
            event, pr.get("reviews") or []
        ):
            continue
        if event_type == "ClosedEvent" and pr.get("merged") and has_merge_event:
            # A merged PR is closed by the merge transition; keep one action node.
            continue
        retained.append((index, event))
    return retained
def _commit_comment_actor(comment: dict[str, Any]) -> tuple[str, str]:
    author = comment.get("author")
    if isinstance(author, dict):
        login = str(author.get("login") or "")
        actor_type = str(
            comment.get("author_type")
            or author.get("type")
            or author.get("__typename")
            or "unknown"
        )
        return login, actor_type
    return str(author or ""), str(comment.get("author_type") or "unknown")
def _commit_comment_source_time_exclusion(
    comment: dict[str, Any], terminal_time: str | None
) -> str | None:
    if terminal_time is None:
        return None
    created_at = comment.get("created_at") or comment.get("published_at")
    if _occurs_after(created_at, terminal_time):
        return (
            f"created after the PR terminal boundary ({terminal_time}); retained as "
            "an action but excluded from source-time judgment"
        )
    edit_times = [
        (label, comment.get(field))
        for label, field in (
            ("updated", "updated_at"),
            ("last edited", "last_edited_at"),
        )
        if comment.get(field)
    ]
    post_terminal_edits = [
        (label, value)
        for label, value in edit_times
        if _occurs_after(value, terminal_time)
    ]
    if post_terminal_edits:
        label, value = max(
            post_terminal_edits,
            key=lambda item: (
                _parse_datetime(item[1]) or datetime.min.replace(tzinfo=timezone.utc)
            ),
        )
        return (
            f"current body was {label} after the PR terminal boundary "
            f"({value} > {terminal_time}); retained as an action but excluded "
            "from source-time judgment"
        )
    return None
def _build_messages_and_threads(
    pr: dict[str, Any],
) -> tuple[list[Message], list[dict[str, Any]], dict[str, list[str]]]:
    review_comment_catalog: dict[str, dict[str, Any]] = {}
    review_context: dict[str, dict[str, Any]] = {}
    seen_review_ids: set[str] = set()
    for review in pr.get("reviews") or []:
        review_id = str(review.get("id"))
        if review_id in {"", "0", "None"}:
            raise ValueError("review without a stable ID")
        if review_id in seen_review_ids:
            raise ValueError(f"duplicate review ID {review_id}")
        seen_review_ids.add(review_id)
        for comment in review.get("comments") or []:
            comment_id = str(comment.get("id"))
            if comment_id in {"", "0", "None"}:
                raise ValueError(
                    f"review {review_id} contains a comment without a stable ID"
                )
            previous = review_comment_catalog.get(comment_id)
            if previous is not None and previous != comment:
                raise ValueError(
                    f"conflicting review-comment payloads for ID {comment_id}"
                )
            review_comment_catalog[comment_id] = dict(comment)
            review_context[comment_id] = {
                "review_id": review_id,
                "review_state": review.get("state"),
                "review_commit_id": review.get("commit_id"),
                "reviewer": review.get("author"),
                "reviewer_type": review.get("author_type"),
            }

    messages: list[Message] = []
    seen_issue_comment_ids: set[str] = set()
    for issue_comment in pr.get("issue_comments") or []:
        raw_id = str(issue_comment.get("id"))
        if raw_id in {"", "0", "None"}:
            raise ValueError("PR conversation comment without a stable ID")
        if raw_id in seen_issue_comment_ids:
            raise ValueError(f"duplicate PR conversation comment ID {raw_id}")
        seen_issue_comment_ids.add(raw_id)
        occurred_at = issue_comment.get("created_at")
        body = str(issue_comment.get("body") or "")
        is_command = _is_administrative_issue_command(body)
        has_body = bool(body.strip())
        messages.append(
            Message(
                raw_ref=f"issue_comment:{raw_id}",
                kind=(
                    "pr_command"
                    if is_command
                    else "issue_comment"
                    if has_body
                    else "issue_comment_without_body"
                ),
                body=body,
                occurred_at=occurred_at,
                actor=str(issue_comment.get("author") or ""),
                actor_type=str(issue_comment.get("author_type") or "unknown"),
                attributes={
                    key: value for key, value in issue_comment.items() if key != "body"
                },
                target_snapshot_ref=_pr_level_comment_snapshot(),
                agent_check_required=has_body and not is_command,
            )
        )

    for review in pr.get("reviews") or []:
        body = str(review.get("body") or "")
        if not body.strip():
            continue
        is_command = _is_administrative_issue_command(body)
        review_id = str(review.get("id"))
        snapshot = str(review.get("commit_id") or "")
        messages.append(
            Message(
                raw_ref=f"review_body:{review_id}",
                kind="review_body",
                body=body,
                occurred_at=review.get("submitted_at"),
                actor=str(review.get("author") or ""),
                actor_type=str(review.get("author_type") or "unknown"),
                attributes={
                    key: value
                    for key, value in review.items()
                    if key not in {"body", "comments"}
                },
                target_snapshot_ref=f"snapshot:{snapshot}" if snapshot else None,
                review_id=review_id,
                review_state=str(review.get("state") or ""),
                agent_check_required=not is_command,
            )
        )

    threads: list[dict[str, Any]] = []
    threaded_comment_ids: set[str] = set()
    thread_owner_by_comment_id: dict[str, str] = {}
    seen_thread_keys: set[str] = set()
    for thread_index, thread in enumerate(pr.get("review_threads") or [], start=1):
        thread_key = str(thread.get("id") or f"synthetic-source-thread-{thread_index}")
        if thread_key in seen_thread_keys:
            raise ValueError(f"duplicate review thread ID {thread_key}")
        seen_thread_keys.add(thread_key)
        enriched_comments: list[dict[str, Any]] = []
        for comment in thread.get("comments") or []:
            comment_id = str(comment.get("id"))
            if comment_id in {"", "0", "None"}:
                raise ValueError(
                    f"review thread {thread_key} contains a comment without a stable ID"
                )
            prior_owner = thread_owner_by_comment_id.get(comment_id)
            if prior_owner is not None and prior_owner != thread_key:
                raise ValueError(
                    f"review comment {comment_id} appears in multiple threads: "
                    f"{prior_owner} and {thread_key}"
                )
            thread_owner_by_comment_id[comment_id] = thread_key
            if comment_id in threaded_comment_ids:
                continue
            threaded_comment_ids.add(comment_id)
            enriched = _merge_comment(
                comment, review_comment_catalog.get(comment_id, {})
            )
            enriched["_review_context"] = review_context.get(comment_id, {})
            enriched_comments.append(enriched)
        if enriched_comments:
            threads.append(
                {
                    "thread_key": thread_key,
                    "thread_kind": "review",
                    "source_attributes": {
                        key: value for key, value in thread.items() if key != "comments"
                    },
                    "comments": enriched_comments,
                    "synthetic": False,
                }
            )

    for comment_id, comment in review_comment_catalog.items():
        if comment_id in threaded_comment_ids:
            continue
        orphan = dict(comment)
        orphan["_review_context"] = review_context.get(comment_id, {})
        threads.append(
            {
                "thread_key": f"orphan-review-comment:{comment_id}",
                "thread_kind": "review",
                "source_attributes": {
                    "id": None,
                    "is_outdated": comment.get("is_outdated"),
                    "is_resolved": None,
                    "source_note": ("Review comment was not present in "
                                    "review_threads; rendered as a "
                                    "synthetic thread."),
                },
                "comments": [orphan],
                "synthetic": True,
            }
        )

    thread_comment_raw_refs: dict[str, list[str]] = {}
    for thread in threads:
        raw_refs: list[str] = []
        for comment in thread["comments"]:
            comment_id = str(comment.get("id"))
            context = comment.get("_review_context") or {}
            raw_ref = f"review_comment:{comment_id}"
            raw_refs.append(raw_ref)
            original_oid = str(comment.get("original_commit_id") or "")
            current_oid = str(comment.get("commit_id") or "")
            review_oid = str(context.get("review_commit_id") or "")
            target_oid = original_oid or current_oid or review_oid
            attributes = {
                key: value
                for key, value in comment.items()
                if key not in {"body", "_review_context"}
            }
            attributes["review_context"] = context
            body = str(comment.get("body") or "")
            messages.append(
                Message(
                    raw_ref=raw_ref,
                    kind=(
                        "review_thread_reply"
                        if comment.get("in_reply_to_id") is not None
                        else "review_thread_root"
                    ),
                    body=body,
                    occurred_at=comment.get("created_at"),
                    actor=str(comment.get("author") or ""),
                    actor_type=str(
                        comment.get("author_type")
                        or (
                            context.get("reviewer_type")
                            if str(context.get("reviewer") or "").casefold()
                            == str(comment.get("author") or "").casefold()
                            else None
                        )
                        or "unknown"
                    ),
                    attributes=attributes,
                    target_snapshot_ref=f"snapshot:{target_oid}"
                    if target_oid
                    else None,
                    review_id=str(context.get("review_id") or "") or None,
                    review_state=str(context.get("review_state") or "") or None,
                    thread_key=thread["thread_key"],
                    reply_to_raw_ref=(
                        f"review_comment:{comment.get('in_reply_to_id')}"
                        if comment.get("in_reply_to_id") is not None
                        else None
                    ),
                    agent_check_required=bool(body.strip()),
                )
            )
        thread_comment_raw_refs[thread["thread_key"]] = raw_refs

    sidecar = _commit_comment_sidecar(pr)
    terminal_time = _episode_terminal_time(pr)
    seen_commit_thread_ids: set[str] = set()
    commit_comment_owner: dict[str, str] = {}
    for thread in (sidecar or {}).get("threads") or []:
        if not isinstance(thread, dict):
            raise ValueError("commit-comment thread must be an object")
        thread_id = str(thread.get("thread_id") or "")
        if not thread_id:
            raise ValueError("commit-comment thread without a stable thread_id")
        if thread_id in seen_commit_thread_ids:
            raise ValueError(f"duplicate commit-comment thread ID {thread_id}")
        seen_commit_thread_ids.add(thread_id)
        thread_key = f"commit-comment-thread:{thread_id}"
        commit_id = str(thread.get("commit_id") or "")
        comments = thread.get("comments") or []
        if not isinstance(comments, list):
            raise ValueError(
                f"commit-comment thread {thread_id} comments must be a list"
            )
        if not comments:
            # The connection object is structural rather than an action when it
            # contains no recorded comment. Coverage still comes from its receipt.
            continue
        normalized_comments: list[dict[str, Any]] = []
        raw_refs = []
        for comment in comments:
            if not isinstance(comment, dict):
                raise ValueError(
                    f"commit-comment thread {thread_id} contains a non-object comment"
                )
            node_id = str(comment.get("node_id") or "")
            if not node_id:
                raise ValueError(
                    f"commit-comment thread {thread_id} contains a comment "
                    "without node_id"
                )
            prior_owner = commit_comment_owner.get(node_id)
            if prior_owner is not None:
                raise ValueError(
                    f"commit comment {node_id} appears in multiple/duplicate threads: "
                    f"{prior_owner} and {thread_id}"
                )
            commit_comment_owner[node_id] = thread_id
            comment_commit_id = str(comment.get("commit_id") or "")
            if comment_commit_id and commit_id and comment_commit_id != commit_id:
                raise ValueError(
                    f"commit comment {node_id} targets {comment_commit_id}, not its "
                    f"thread commit {commit_id}"
                )
            normalized = dict(comment)
            if not normalized.get("commit_id") and commit_id:
                normalized["commit_id"] = commit_id
            if normalized.get("path") is None:
                normalized["path"] = thread.get("path")
            if normalized.get("position") is None:
                normalized["position"] = thread.get("position")
            normalized_comments.append(normalized)

            raw_ref = f"commit_comment:{node_id}"
            raw_refs.append(raw_ref)
            actor, actor_type = _commit_comment_actor(normalized)
            body = str(normalized.get("body") or "")
            exclusion_reason = _commit_comment_source_time_exclusion(
                normalized, terminal_time
            )
            messages.append(
                Message(
                    raw_ref=raw_ref,
                    kind="commit_comment",
                    body=body,
                    occurred_at=normalized.get("created_at")
                    or normalized.get("published_at"),
                    actor=actor,
                    actor_type=actor_type,
                    attributes={
                        key: value
                        for key, value in normalized.items()
                        if key not in {"body", "author"}
                    },
                    target_snapshot_ref=(
                        f"snapshot:{commit_id}" if commit_id else None
                    ),
                    thread_key=thread_key,
                    agent_check_required=bool(body.strip())
                    and exclusion_reason is None,
                    source_time_exclusion_reason=exclusion_reason,
                )
            )
        threads.append(
            {
                "thread_key": thread_key,
                "thread_kind": "commit_comment",
                "source_attributes": {
                    key: value for key, value in thread.items() if key != "comments"
                },
                "comments": normalized_comments,
                "synthetic": False,
            }
        )
        thread_comment_raw_refs[thread_key] = raw_refs

    messages.sort(key=lambda item: (_time_key(item.occurred_at), item.raw_ref))
    return messages, threads, thread_comment_raw_refs
def _assign_message_refs(messages: list[Message]) -> None:
    """Number messages in their already-assigned global event order."""

    ordered = sorted(
        (message for message in messages if message.agent_check_required),
        key=lambda item: (int(item.event_id.removeprefix("E")), item.raw_ref),
    )
    for index, message in enumerate(ordered, start=1):
        message.message_ref = f"M{index:03d}"
    message_by_raw = {message.raw_ref: message for message in messages}
    for message in messages:
        if message.reply_to_raw_ref is None:
            continue
        parent = message_by_raw.get(message.reply_to_raw_ref)
        message.reply_to_message_ref = (
            (parent.message_ref or parent.event_id)
            if parent is not None
            else message.reply_to_raw_ref
        )
def _event_catalog(
    pr: dict[str, Any],
    messages: list[Message],
    callbacks: list[dict[str, Any]],
) -> tuple[dict[str, str], list[TimelineUnit], dict[str, str | None]]:
    units: list[TimelineUnit] = []
    event_times: dict[str, str | None] = {}

    def add_unit(unit: TimelineUnit) -> None:
        units.append(unit)
        for event_key in unit.event_keys:
            # Thread containers use their earliest member only for top-level
            # placement. Preserve each message's own timestamp for global E IDs.
            event_times.setdefault(event_key, unit.occurred_at)

    add_unit(
        TimelineUnit(
            key="pr:opened",
            kind="pr_opened",
            occurred_at=pr.get("created_at"),
            payload=pr,
            event_keys=["pr:opened"],
        )
    )
    for index, commit in enumerate(pr.get("commits") or [], start=1):
        oid = str(commit.get("oid") or f"unknown-{index}")
        key = f"commit:{oid}"
        payload = dict(commit)
        enrichment = pr.get("_crv2_github_enrichment")
        enriched_commits = (
            enrichment.get("commits") if isinstance(enrichment, Mapping) else None
        )
        enriched = (
            enriched_commits.get(oid) if isinstance(enriched_commits, Mapping) else None
        )
        if isinstance(enriched, Mapping):
            enriched_files = enriched.get("files")
            if isinstance(enriched_files, list) and not payload.get("files"):
                payload["files"] = enriched_files
            completeness = enriched.get("completeness")
            if isinstance(completeness, Mapping):
                payload["change_detail_completeness"] = completeness
            stats = enriched.get("stats")
            if isinstance(stats, Mapping):
                for field in ("additions", "deletions"):
                    if payload.get(field) is None and stats.get(field) is not None:
                        payload[field] = stats[field]
        add_unit(
            TimelineUnit(
                key=key,
                kind="commit",
                occurred_at=commit.get("committed_date"),
                payload=payload,
                event_keys=[key],
            )
        )

    message_by_raw = {message.raw_ref: message for message in messages}
    for message in messages:
        if message.kind != "review_body":
            key = f"message:{message.raw_ref}"
            event_times[key] = message.occurred_at

    for issue_comment in pr.get("issue_comments") or []:
        raw_ref = f"issue_comment:{issue_comment.get('id')}"
        message = message_by_raw.get(raw_ref)
        if message is not None:
            add_unit(
                TimelineUnit(
                    key=f"message:{raw_ref}",
                    kind=message.kind,
                    occurred_at=message.occurred_at,
                    payload={"message_raw_ref": raw_ref},
                    event_keys=[f"message:{raw_ref}"],
                )
            )

    for review in pr.get("reviews") or []:
        review_id = str(review.get("id"))
        key = f"review:{review_id}"
        add_unit(
            TimelineUnit(
                key=key,
                kind="review",
                occurred_at=review.get("submitted_at"),
                payload=review,
                event_keys=[key],
            )
        )

    for index, event in _canonical_timeline_events(pr):
        key = f"timeline:{index}:{event.get('event_type') or 'unknown'}"
        add_unit(
            TimelineUnit(
                key=key,
                kind="timeline_event",
                occurred_at=_usable_event_time(event.get("created_at")),
                payload=event,
                event_keys=[key],
            )
        )

    thread_messages: dict[str, list[Message]] = {}
    for message in messages:
        if message.thread_key:
            thread_messages.setdefault(message.thread_key, []).append(message)
    review_thread_index = 0
    commit_comment_thread_index = 0
    for thread_key, members in sorted(
        thread_messages.items(),
        key=lambda item: (_time_key(item[1][0].occurred_at), item[0]),
    ):
        members.sort(key=lambda item: (_time_key(item.occurred_at), item.raw_ref))
        is_commit_comment_thread = all(
            member.kind == "commit_comment" for member in members
        )
        if is_commit_comment_thread:
            commit_comment_thread_index += 1
            thread_ref = f"K{commit_comment_thread_index:03d}"
            unit_kind = "commit_comment_thread"
        else:
            review_thread_index += 1
            thread_ref = f"T{review_thread_index:03d}"
            unit_kind = "review_thread"
        for message in members:
            message.thread_ref = thread_ref
        add_unit(
            TimelineUnit(
                key=f"thread:{thread_key}",
                kind=unit_kind,
                occurred_at=members[0].occurred_at,
                payload={
                    "thread_key": thread_key,
                    "thread_ref": thread_ref,
                },
                event_keys=[f"message:{message.raw_ref}" for message in members],
            )
        )

    for callback_index, callback in enumerate(callbacks, start=1):
        key = f"callback:{callback_index}"
        add_unit(
            TimelineUnit(
                key=key,
                kind="post_merge_issue_callback",
                occurred_at=callback.get("occurred_at"),
                payload={"callback_ref": f"C{callback_index:03d}", **callback},
                event_keys=[key],
            )
        )

    ordered_event_keys = sorted(
        event_times, key=lambda key: (_time_key(event_times[key]), key)
    )
    event_ids = {
        key: f"E{index:03d}" for index, key in enumerate(ordered_event_keys, start=1)
    }
    for message in messages:
        if message.kind == "review_body" and message.review_id is not None:
            message.event_id = event_ids[f"review:{message.review_id}"]
        else:
            message.event_id = event_ids[f"message:{message.raw_ref}"]
    units.sort(key=lambda item: min(int(event_ids[key][1:]) for key in item.event_keys))
    event_times_by_id = {
        event_ids[key]: event_times[key] for key in ordered_event_keys
    }
    return event_ids, units, event_times_by_id
def _controller_outdated(message: Message) -> str:
    if message.kind not in {"review_thread_root", "review_thread_reply"}:
        return "not_applicable"
    flag = message.attributes.get("is_outdated")
    if flag is True:
        return "present"
    if flag is False:
        return "absent"
    return "indeterminate"
def _controller_changes_requested(message: Message) -> str:
    state = str(message.review_state or "").upper()
    if state == "CHANGES_REQUESTED":
        return "present"
    if state in {"COMMENTED", "APPROVED", "DISMISSED", "PENDING"}:
        return "absent"
    return "indeterminate"
