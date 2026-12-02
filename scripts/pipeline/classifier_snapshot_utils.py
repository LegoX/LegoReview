"""Recover snapshot and actor facts using the shared timeline message IDs."""

from __future__ import annotations

from typing import Any

from lego_review.pr_episode.timeline import (
    _assign_message_refs,
    _build_messages_and_threads,
    _event_catalog,
)
from scripts.pipeline.extract_bot_conclusions import is_bot


def _oid(ref: str | None) -> str | None:
    text = str(ref or "").removeprefix("snapshot:").strip().casefold()
    return text or None


def message_index(pr: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """`M###` -> facts about the message, numbered exactly as the renderer."""

    messages, _threads, _refs = _build_messages_and_threads(pr)
    _event_catalog(pr, messages, [])
    _assign_message_refs(messages)
    pr_author = str(pr.get("author") or "")
    out: dict[str, dict[str, Any]] = {}
    for m in messages:
        if not m.message_ref:
            continue
        actor = str(m.actor or "")
        out[m.message_ref] = {
            "event": m.event_id,
            "kind": m.kind,
            "snapshot": _oid(m.target_snapshot_ref),
            "occurred_at": m.occurred_at,
            "actor": actor,
            "bot": is_bot(actor, str(m.actor_type or "")),
            "pr_author": actor.casefold() == pr_author.casefold(),
        }
    return out


def _slug(pr_ref: str) -> str:
    repo, number = pr_ref.rsplit("#", 1)
    return f"{repo.replace('/', '__')}__{number}"
