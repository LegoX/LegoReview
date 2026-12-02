#!/usr/bin/env python3
"""Render classifier input from a PR conversation and code snapshots."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lego_review.pr_episode.timeline import (  # noqa: E402
    _assign_message_refs,
    _build_messages_and_threads,
    _controller_changes_requested,
    _controller_outdated,
    _event_catalog,
)
from scripts.pipeline.classifier_documents import (  # noqa: E402
    ROUTES,
    _callbacks_section,
    _eligible,
    _head_label,
    _later_action,
    _quote,
    _snapshot_oid,
    _who,
    _with_contents,
)

SCHEMA_VERSION = "pr_conversation_classifier_input"

#: How much of a reviewer's hunk to print under the comment. GitHub's
#: `diff_hunk` runs from the hunk header to the commented line, so the last
#: line is the one the comment is on; a long hunk is cut from the top.
HUNK_TAIL_LINES = 24
#: Caps on the diff files. A file beyond the cap keeps its header and loses
#: its patch, so the reader still sees what was touched.
MAX_DIFF_FILE_BYTES = 400_000
MAX_PATCH_BYTES = 120_000

#: Fields the review-context crawl supplies per comment and the pool lacks.
COMMENT_CONTEXT_FIELDS = (
    "diff_hunk", "original_commit_id", "commit_id", "position",
    "original_position", "side", "subject_type",
)


@dataclass
class Context:
    """What the two sidecars hold for one pull request."""

    #: review-comment id -> crawled fields (`enrich_pr_review_context.py`)
    comments: dict[int, dict[str, Any]] = field(default_factory=dict)
    #: snapshot sha -> compare payload (same crawl)
    snapshots: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: commit sha -> commit-detail payload (`enrich_pr_commit_patches.py`)
    commits: dict[str, dict[str, Any]] = field(default_factory=dict)
    comments_collected: bool = False


@dataclass(frozen=True)
class Snapshot:
    sid: str
    sha: str
    first_reviewed: str | None
    is_head: bool


def inject_comment_context(pr: dict[str, Any], ctx: Context) -> int:
    """Copy the crawled anchor fields onto the pool's comment dicts, in place.

    The timeline reads `original_commit_id` first when it decides which
    snapshot a comment targets, so after this the guess-from-parent-review
    fallback is only used for comments the crawl did not return.
    """

    hit = 0
    holders = [th.get("comments") or [] for th in pr.get("review_threads") or []]
    holders += [rv.get("comments") or [] for rv in pr.get("reviews") or []]
    for comments in holders:
        for comment in comments:
            try:
                crawled = ctx.comments.get(int(comment.get("id")))
            except (TypeError, ValueError):
                crawled = None
            if not crawled:
                continue
            for name in COMMENT_CONTEXT_FIELDS:
                if crawled.get(name) is not None:
                    comment[name] = crawled[name]
            hit += 1
    return hit


def order_snapshots(pr: dict[str, Any], ctx: Context) -> list[Snapshot]:
    """Order the snapshots targeted by reviews and comments.

    Author and bot comments participate. The final head is included and placed last,
    unless it is the first reviewed snapshot."""

    first: dict[str, str | None] = {}

    def see(sha: Any, when: Any) -> None:
        if not isinstance(sha, str) or len(sha) != 40:
            return
        sha = sha.lower()
        stamp = str(when) if when else None
        prior = first.get(sha)
        if sha not in first or (stamp and (prior is None or stamp < prior)):
            first[sha] = stamp

    for review in pr.get("reviews") or []:
        see(review.get("commit_id"), review.get("submitted_at"))
        for comment in review.get("comments") or []:
            see(comment.get("original_commit_id"), comment.get("created_at"))
    for thread in pr.get("review_threads") or []:
        for comment in thread.get("comments") or []:
            see(comment.get("original_commit_id"), comment.get("created_at"))
    head = str(pr.get("head_commit") or "").lower()
    ordered = sorted(first.items(), key=lambda kv: (kv[1] is None, kv[1] or "",
                                                     kv[0]))
    shas = [sha for sha, _ in ordered if sha != head]
    if head and len(head) == 40:
        shas.append(head)
    return [Snapshot(sid=f"S{i}", sha=sha, first_reviewed=first.get(sha),
                     is_head=(sha == head))
            for i, sha in enumerate(shas, start=1)]


# ---------------------------------------------------------------------------
# Diff files
# ---------------------------------------------------------------------------


def _unified(files: list[dict[str, Any]], budget: int) -> tuple[str, int, bool]:
    """Files as one unified diff, within a byte budget. Returns text, the
    number of files whose patch was written, and whether anything was cut."""

    out: list[str] = []
    used = 0
    written = 0
    cut = False
    for f in files:
        path = str(f.get("path") or "")
        prev = f.get("previous_path")
        header = [f"diff --git a/{prev or path} b/{path}"]
        status = str(f.get("status") or "")
        if status == "renamed" and prev:
            header.append(f"rename from {prev}")
            header.append(f"rename to {path}")
        if status == "added":
            header.append("new file")
        if status == "removed":
            header.append("deleted file")
        old = "/dev/null" if status == "added" else f"a/{prev or path}"
        new = "/dev/null" if status == "removed" else f"b/{path}"
        header.append(f"--- {old}")
        header.append(f"+++ {new}")
        patch = f.get("patch")
        stat = f"+{f.get('additions')}/-{f.get('deletions')}"
        if not isinstance(patch, str) or not patch:
            body = f"# patch not available from GitHub (binary or too large) · {stat}"
        elif len(patch) > MAX_PATCH_BYTES:
            body = (patch[:MAX_PATCH_BYTES].rsplit("\n", 1)[0]
                    + f"\n# patch cut here: {len(patch)} bytes in full · {stat}")
            cut = True
        else:
            body = patch
        block = "\n".join(header + [body]) + "\n"
        if used + len(block) > budget:
            block = "\n".join(header + [
                f"# patch omitted: diff file over {budget} bytes · {stat}"]) + "\n"
            cut = True
        else:
            written += 1
        out.append(block)
        used += len(block)
    return "".join(out), written, cut


def snapshot_diff(snap: Snapshot, payload: Mapping[str, Any] | None) -> str | None:
    if not payload or payload.get("status") in (None, "unavailable"):
        return None
    files = [f for f in payload.get("files") or [] if isinstance(f, Mapping)]
    text, written, cut = _unified(list(files), MAX_DIFF_FILE_BYTES)
    head = (f"# {snap.sid} · {snap.sha} · the pull request's change at this "
            f"snapshot, against merge base {payload.get('merge_base_sha') or '?'}"
            f" · {len(files)} file{'s' if len(files) != 1 else ''}"
            + (f", {written} with patch" if written != len(files) else "")
            + (" · truncated" if cut or payload.get("files_truncated") else "")
            + "\n")
    return head + text


def is_merge_commit(record: Mapping[str, Any] | None) -> bool:
    """Identify merge commits, whose first-parent diff includes upstream changes.

    Snapshot diffs carry the PR change; merge commits receive no separate diff."""

    return len(record.get("parents") or []) > 1 if record else False


def commit_diff(event: str, sha: str, record: Mapping[str, Any] | None) -> str | None:
    if not record or record.get("status") == "unavailable":
        return None
    if is_merge_commit(record):
        return None
    files = [f for f in record.get("files") or [] if isinstance(f, Mapping)]
    text, written, cut = _unified(list(files), MAX_DIFF_FILE_BYTES)
    head = (f"# {event} · commit {sha} · this commit's own change"
            f" · {len(files)} file{'s' if len(files) != 1 else ''}"
            + (f", {written} with patch" if written != len(files) else "")
            + (" · truncated" if cut or record.get("status") == "partial" else "")
            + "\n")
    return head + text


def _diff_stats(text: str | None) -> str:
    if text is None:
        return "not collected"
    n = sum(1 for line in text.splitlines()
            if line[:1] in "+-" and not line.startswith(("+++", "---")))
    return f"{n} changed line{'s' if n != 1 else ''}"


# ---------------------------------------------------------------------------
# Message blocks
# ---------------------------------------------------------------------------


def _hunk_side(hunk: str) -> str | None:
    """What kind of line the comment sits on, read off the hunk's last line."""

    lines = [ln for ln in hunk.splitlines() if ln and not ln.startswith("@@")]
    if not lines:
        return None
    mark = lines[-1][:1]
    if mark == "+":
        return "a line this pull request added"
    if mark == "-":
        return "a line this pull request removed"
    return "an unchanged line (context)"


def _message_block(message: Any, pr_author: str, sid_of: Mapping[str, str],
                   head_label: str | None = None,
                   timelines: Mapping[str, str] | None = None) -> list[str]:
    lines = [f"#### {message.message_ref} · {message.event_id} · "
             f"{message.occurred_at or 'time not collected'} · "
             f"{_who(message, pr_author)}"]
    attrs = message.attributes
    anchor: list[str] = []
    path = attrs.get("path")
    if path:
        anchor.append(str(path))
        if attrs.get("subject_type") == "file":
            anchor.append("whole file")
        else:
            line = attrs.get("original_line") or attrs.get("line")
            if line:
                anchor.append(f"line {line}")
    sid = sid_of.get(_snapshot_oid(message.target_snapshot_ref))
    if sid and message.kind != "issue_comment":
        anchor.append(f"snapshot {sid}")
    if message.reply_to_message_ref:
        anchor.append(f"reply to {message.reply_to_message_ref}")
    if anchor:
        lines.extend(["", "- At: " + ", ".join(anchor)])
        if timelines and path and str(path) in timelines \
                and not message.reply_to_message_ref:
            lines.append(f"- Timeline: `{timelines[str(path)]}` — this file "
                         "across the reviewed versions and the commits that "
                         "touched it")
    hunk = attrs.get("diff_hunk") if isinstance(attrs.get("diff_hunk"), str) else ""
    if message.agent_check_required:
        fired = [f"`{name}`" for name, value in (
            ("outdated", _controller_outdated(message)),
            ("changes_requested", _controller_changes_requested(message)),
        ) if value == "present"]
        if head_label:
            fired.append(f"`{head_label}`")
        if fired:
            if anchor:
                lines.append("- Labels: " + ", ".join(fired))
            else:
                lines.extend(["", "- Labels: " + ", ".join(fired)])
    # The reviewer's own view: the hunk up to the commented line, and whether
    # that line is the pull request's or the repository's.
    if hunk and not message.reply_to_message_ref:
        side = _hunk_side(hunk)
        tail = hunk.splitlines()
        cut = len(tail) > HUNK_TAIL_LINES
        tail = tail[-HUNK_TAIL_LINES:]
        lines.append("- Code: the comment is on " + (side or "this hunk")
                     + (f"; last {HUNK_TAIL_LINES} lines of the hunk shown"
                        if cut else ""))
        lines.extend(["", "```diff"] + tail + ["```"])
    lines.append("")
    lines.append(_quote(message.body, str(message.actor or "")))
    lines.append("")
    return lines


def _commit_action(unit: Any, event: str, record: Mapping[str, Any] | None,
                   chain_pos: str = "", diff_text: str | None = None) -> str:
    base = _later_action(unit, event) or f"### {event} · commit"
    if chain_pos:
        base += f"\n- final chain: {chain_pos}"
    if is_merge_commit(record):
        return base + ("\n- merge commit: brings upstream changes into the "
                       "branch; it has no change of its own to cite — compare "
                       "the snapshot diffs instead")
    if diff_text is None:
        return base + "\n- diff: not collected"
    files = [str(f.get("path") or "") for f in (record or {}).get("files") or []
             if isinstance(f, Mapping)]
    shown = ", ".join(files[:8]) + (" …" if len(files) > 8 else "")
    return base + (f"\n- diff: `diffs/{event}.diff` · {len(files)} file"
                   f"{'s' if len(files) != 1 else ''} · {_diff_stats(diff_text)}"
                   + (f" · {shown}" if files else ""))

def render(pr: dict[str, Any], ctx: Context,
           route: str = "defect") -> tuple[str, dict[str, str], dict[str, Any]]:
    """The document, the diff files by name, and facts for the corpus index."""

    if route not in ROUTES:
        raise ValueError(f"route must be one of {ROUTES}, not {route!r}")
    clean = route == "clean"

    injected = inject_comment_context(pr, ctx)
    snapshots = order_snapshots(pr, ctx)
    sid_of = {s.sha: s.sid for s in snapshots}

    messages, _threads, _refs = _build_messages_and_threads(pr)
    event_ids, units, _times = _event_catalog(pr, messages, [])
    _assign_message_refs(messages)
    pr_author = str(pr.get("author") or "")
    by_raw = {m.raw_ref: m for m in messages}
    thread_members: dict[str, list[Any]] = {}
    for message in messages:
        if message.thread_key:
            thread_members.setdefault(message.thread_key, []).append(message)
    for members in thread_members.values():
        members.sort(key=lambda m: (m.occurred_at or "", m.raw_ref))

    head_sha = str(pr.get("head_commit") or "")
    head = head_sha.casefold() if clean else ""

    # Files an inline comment anchors to, and on which snapshot. These get a
    # per-file timeline; the block under each root comment points at it.
    def block(message: Any) -> list[str]:
        return _message_block(
            message, pr_author, sid_of,
            _head_label(message, head, pr_author) if clean else None)

    # -- diff files: the pull request's whole change at every reviewed
    # snapshot (S#.diff, from the compare crawl) and every final-chain
    # commit's own change (E###.diff, from the commit-patch sidecar).
    diffs: dict[str, str] = {}
    snapshot_rows: list[str] = []
    for snap in snapshots:
        text = snapshot_diff(snap, ctx.snapshots.get(snap.sha))
        name = f"{snap.sid}.diff"
        if text is not None:
            diffs[name] = text
        label = f"{snap.sid} (final head)" if snap.is_head else snap.sid
        fallback = "merged" if snap.is_head and pr.get("merged") else "—"
        where = f"`diffs/{name}` · {_diff_stats(text)}" if text is not None \
            else "not collected"
        snapshot_rows.append(
            f"| {label} | `{snap.sha[:12]}` | {snap.first_reviewed or fallback}"
            f" | {where} |")
    n_commits = len(pr.get("commits") or [])
    chain_index = {str(c.get("oid") or "").lower(): i
                   for i, c in enumerate(pr.get("commits") or [], start=1)}
    commits_with_diff = 0
    for commit in pr.get("commits") or []:
        sha = str(commit.get("oid") or "").lower()
        event = event_ids.get(f"commit:{sha}")
        text = commit_diff(event or sha[:12], sha, ctx.commits.get(sha))
        if event and text is not None:
            diffs[f"{event}.diff"] = text
            commits_with_diff += 1

    force_pushes = sum(
        1 for e in pr.get("timeline_events") or []
        if str(e.get("event_type") or "") == "HeadRefForcePushedEvent")

    state = "merged" if pr.get("merged") else str(pr.get("state") or "unknown").lower()
    header = (f"PR author: {pr_author or 'unknown'} · state: {state}"
              f" · {len(snapshots)} reviewed snapshot"
              f"{'s' if len(snapshots) != 1 else ''}"
              f" · {n_commits} commit{'s' if n_commits != 1 else ''} on the final chain"
              + (f" · force-pushed {force_pushes} time"
                 f"{'s' if force_pushes != 1 else ''}" if force_pushes else ""))
    if clean:
        header += f" · route: clean · final head: {head_sha[:12] or 'not recorded'}"

    lines = [
        f"# {pr.get('repo')}#{pr.get('number')} — {pr.get('title') or 'untitled'}",
        "",
        header,
        "",
        "## Code",
        "",
        "### Snapshots",
        "",
        "A snapshot is a version of the pull request that somebody reviewed. "
        "`diffs/S#.diff` is the pull request's whole change at that version, "
        "against the merge base, so two snapshots can be compared file by file "
        "regardless of rebases. The commits in the episode below are the final "
        "chain only"
        + ("; commits from before a force-push are not listed, so a change "
           "between two snapshots may not be attributable to one commit"
           if force_pushes else "")
        + ". `diffs/E###.diff` is one commit's own change. A diff marked "
        "*not collected* could not be fetched; that says nothing about what "
        "it contained.",
        "",
        "| snapshot | commit | first reviewed | diff |",
        "|---|---|---|---|",
        *snapshot_rows,
        "",
        "## Episode",
        "",
    ]

    merge_commits = 0
    for unit in units:
        payload = unit.payload if isinstance(unit.payload, dict) else {}
        when = unit.occurred_at or "time not collected"
        event = event_ids.get(unit.key, "")

        if unit.kind == "review_thread":
            key = str(payload.get("thread_key") or "")
            members = thread_members.get(key) or []
            if not members:
                continue
            root = members[0]
            where = root.attributes.get("path")
            lines.append(f"### {root.thread_ref or 'thread'} · review thread"
                         + (f" on {where}" if where else ""))
            lines.append("")
            for member in members:
                lines.extend(block(member))
            continue

        if unit.kind in {"issue_comment", "pr_command",
                         "issue_comment_without_body"}:
            message = by_raw.get(str(payload.get("message_raw_ref") or ""))
            if message is None:
                continue
            lines.append("### Pull request comment")
            lines.append("")
            lines.extend(block(message))
            continue

        if unit.kind == "review":
            actor = payload.get("author") or payload.get("actor")
            review_state = str(payload.get("state") or "").upper()
            message = by_raw.get(f"review_body:{payload.get('id')}")
            at_head = (clean and head
                       and _snapshot_oid(payload.get("commit_id")) == head
                       and _eligible(str(actor or ""),
                                     str(payload.get("author_type") or ""),
                                     pr_author))
            sid = sid_of.get(_snapshot_oid(payload.get("commit_id")))
            lines.append(f"### {event} · review submitted"
                         + (f" · {review_state}" if review_state else "")
                         + (f" by {actor}" if actor else "")
                         + (f" · on {sid}" if sid else "")
                         + (" · exact_head" if at_head else ""))
            lines.append("")
            if message is not None:
                lines.extend(block(message))
            else:
                lines.append(f"- {when} · no review body was written")
                lines.append("")
            continue

        if unit.kind == "commit_comment_thread":
            key = str(payload.get("thread_key") or "")
            members = thread_members.get(key) or []
            if not members:
                continue
            lines.append(f"### commit-comment thread on "
                         f"{members[0].attributes.get('path') or 'a commit'}")
            lines.append("")
            for member in members:
                lines.extend(block(member))
            continue

        if unit.kind == "commit":
            sha = str(payload.get("oid") or "").lower()
            record = ctx.commits.get(sha)
            if is_merge_commit(record):
                merge_commits += 1
            chain_pos = (f"{chain_index[sha]}/{n_commits}" if sha in chain_index
                         else "")
            action = _commit_action(unit, event, record, chain_pos,
                                    diffs.get(f"{event}.diff"))
            if sha in sid_of:
                action += f"\n- this commit is snapshot {sid_of[sha]}"
            lines.extend([action, ""])
            continue

        action = _later_action(unit, event)
        if action:
            lines.extend([action, ""])

    if clean:
        lines.extend(_callbacks_section(pr))

    facts = {
        "snapshots": [{"sid": s.sid, "sha": s.sha, "is_head": s.is_head,
                       "first_reviewed": s.first_reviewed,
                       "diff": f"{s.sid}.diff" in diffs} for s in snapshots],
        "snapshots_with_diff": sum(1 for s in snapshots if f"{s.sid}.diff" in diffs),
        "commits_on_final_chain": n_commits,
        "commits_with_diff": commits_with_diff,
        "merge_commits": merge_commits,
        "comments_with_context": injected,
        "comments_collected": ctx.comments_collected,
        "force_pushes": force_pushes,
    }
    return _with_contents("\n".join(lines) + "\n"), diffs, facts
