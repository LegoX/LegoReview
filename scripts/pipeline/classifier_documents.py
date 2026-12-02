"""Conversation formatting and callback cards used by the code-aware renderer."""

from __future__ import annotations

import ast
import re
from typing import Any

from scripts.pipeline.extract_bot_conclusions import extract as extract_bot_conclusion
from scripts.pipeline.extract_bot_conclusions import is_bot

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)


_MERMAID = re.compile(r"```mermaid\b.*?```", re.S)


_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\b[^>]*>", re.I)


_BLANKS = re.compile(r"\n{3,}")


def _visible(text: str) -> str:
    """What a person actually sees on the pull request page.

    Only mechanically identifiable non-content is removed, and nothing is
    truncated: an HTML comment is invisible on GitHub (5.1% of this corpus, most
    of it bot template markers), a mermaid diagram states no defect, an image
    cannot be read here anyway. Bot summaries themselves stay -- deciding that a
    message raises no defect is half of what this task is, and stripping them
    would delete the negative class.
    """

    body = _IMAGE.sub("[image]", _MERMAID.sub(
        "[mermaid diagram omitted]", _HTML_COMMENT.sub("", text or "")))
    return _BLANKS.sub("\n\n", body).strip()


def _quote(text: str, author: str = "") -> str:
    # Bot extraction runs on the *raw* body and before `_visible()`, because
    # Cursor states its severity inside `<!-- **High Severity** -->` and its
    # file anchors inside `<!-- LOCATIONS ... -->`: on this corpus 43 of its 47
    # messages carry one or both, so stripping comments first deleted exactly
    # the part a classifier needs.
    if author and is_bot(author):
        text = extract_bot_conclusion(author, text or "")
    body = _visible(text)
    if not body:
        return "> _(empty)_"
    return "\n".join(f"> {line}" if line else ">" for line in body.splitlines())


def _who(message: Any, pr_author: str) -> str:
    """Who is speaking, in the three terms that change a judgement.

    Whether someone is the PR author decides `accepted` and `author_disputed`;
    whether they are a bot changes nothing about grade but is worth knowing.
    Anything finer was noise: every non-author human read as "other
    participant", which is nine words of nothing on every message.

    Bot-ness comes from `is_bot`, not from `actor_type`: ten of Cursor's
    messages in this corpus arrive with actor_type `unknown` and no `[bot]`
    suffix, and reading those as a person speaking left tens of kilobytes of
    signed fix-buttons in the document.
    """

    actor = str(message.actor or "unknown")
    if is_bot(actor, str(message.actor_type or "")):
        return f"{actor} (bot)"
    if pr_author and actor.casefold() == pr_author.casefold():
        return f"{actor} (PR author)"
    return actor


def _eligible(actor: str, actor_type: str, pr_author: str) -> bool:
    """Whether this person's word can certify or oppose the final head.

    The gate's rule, kept exactly: not the author, not a bot, and known. An
    unknown identity is not a reviewer, whatever it said.
    """

    if not actor or actor == "unknown":
        return False
    if is_bot(actor, actor_type):
        return False
    return not (pr_author and actor.casefold() == pr_author.casefold())


def _snapshot_oid(ref: str | None) -> str:
    return str(ref or "").removeprefix("snapshot:").casefold()


def _head_label(message: Any, head: str, pr_author: str) -> str | None:
    """The one label the clean route adds: this message is about the final head.

    A review body speaks about the whole pull request; an inline or commit
    comment speaks about one place, and is marked `(local)` so that the
    instruction can allow it to object but not to affirm. A PR-level comment
    carries no snapshot at all -- the recorder cannot say which head its author
    was looking at -- so it is never labelled, and can do neither.
    """

    if not head or _snapshot_oid(message.target_snapshot_ref) != head:
        return None
    if not _eligible(str(message.actor or ""), str(message.actor_type or ""),
                     pr_author):
        return None
    return "exact_head" if message.kind == "review_body" else "exact_head (local)"


def _later_action(unit: Any, event: str = "") -> str | None:
    """One line per non-message action. Identity and intent, never content."""

    payload = unit.payload if isinstance(unit.payload, dict) else {}
    when = unit.occurred_at or "time not collected"
    tag = f"### {event} · " if event else "### "
    if unit.kind == "commit":
        sha = str(payload.get("oid") or "")[:12]
        subject = str(payload.get("message") or "").strip().splitlines()
        subject = subject[0][:160] if subject else "(no message)"
        counts = (f" (+{payload.get('additions')}/-{payload.get('deletions')})"
                  if payload.get("additions") is not None else "")
        touched = payload.get("changed_files") or []
        if isinstance(touched, int):
            # The GraphQL shape is a count, not a list; the frozen pool carries
            # a list (empty on every row sampled), so this branch is defensive.
            paths = f" · touched {touched} file{'s' if touched != 1 else ''}"
        else:
            paths = (" · touched " + ", ".join(str(p) for p in touched[:6])
                     + (" …" if len(touched) > 6 else "")) if touched else ""
        return (f"{tag}commit `{sha}`\n\n- {when} · by "
                f"{payload.get('author') or 'unknown'}{counts}\n"
                f"- message: \"{subject}\"" + (f"\n- {paths.lstrip(' ·')}"
                                               if paths else ""))
    if unit.kind == "pr_opened":
        return f"{tag}pull request opened\n\n- {when}"
    if unit.kind == "timeline_event":
        # The fields are `event_type`/`actor`/`details`; reading `__typename`
        # rendered every one of them as a bare "event", which was eleven of the
        # eighteen action lines on the first sample -- pure noise where a review
        # state is exactly the kind of behaviour label this task runs on.
        name = str(payload.get("event_type") or "").strip()
        if not name:
            return None
        details = payload.get("details")
        if isinstance(details, str):
            try:
                details = ast.literal_eval(details)
            except (ValueError, SyntaxError):
                details = {}
        state = (details or {}).get("state") if isinstance(details, dict) else None
        who = payload.get("actor")
        return (f"{tag}{name}" + (f" · {state}" if state else "")
                + f"\n\n- {when}" + (f" · by {who}" if who else ""))
    return None


CALLBACKS_FIELD = "_crv2_post_merge_issue_callbacks"


ROUTES = ("defect", "clean")


def _card_heading(index: int, card: dict[str, Any]) -> str:
    """One heading per card kind; the verifier reads the kind back off it."""

    when = card.get("occurred_at") or "time not collected"
    kind = card.get("kind") or "issue"
    if kind == "revert_pull_request":
        return (f"### C{index:03d} · revert pull request {card.get('pull_repo')}"
                f"#{card.get('pull_number')} · {when}")
    if kind == "revert_commit":
        return (f"### C{index:03d} · revert commit "
                f"{str(card.get('commit_oid') or '')[:12]} · {when}")
    return (f"### C{index:03d} · issue {card.get('issue_repo')}"
            f"#{card.get('issue_number')} · {when}")


def _callbacks_section(pr: dict[str, Any]) -> list[str]:
    """What came back to the pull request after it merged.

    Three kinds of card: an Issue that names the pull request, a pull request
    that reverts it (with whether that revert merged, a platform fact), and a
    commit that reverts it. Everything else the collector could have fetched
    is excluded upstream.

    Three states, and they are kept apart on the page: not collected, collected
    and empty, collected with cards. The first two read alike to a hurried
    reader and mean opposite things -- the frozen pool has no horizon at all,
    so every document built from it says "not collected", and nothing about
    that may be taken as "nothing came back".

    A card is the Issue's own title and body as recorded, plus the lines in it
    that name this pull request. No comments, no closing pull request, no
    labels: the check is whether the *original* text blames this pull request
    for something concrete, and everything else the collector could have
    fetched is either later opinion or inference.
    """

    wrapper = pr.get(CALLBACKS_FIELD)
    lines = ["## Post-merge callbacks", ""]
    if not isinstance(wrapper, dict):
        lines += ["Not collected: no post-merge horizon was run for this pull "
                  "request. Nothing here says whether an Issue came back to it; "
                  "absence is not evidence.", ""]
        return lines
    cards = [c for c in (wrapper.get("callbacks") or []) if isinstance(c, dict)]
    days = wrapper.get("horizon_days")
    complete = wrapper.get("timeline_complete") is True
    omitted = int(wrapper.get("omitted_callback_count") or 0)
    if not cards:
        lines += [(f"Collection complete: no Issue, revert pull request or revert "
                   f"commit referenced this pull request within {days} days of "
                   "merging." if complete else
                   f"Collection incomplete: nothing was recorded within {days} "
                   "days, but the timeline was not fully read, so absence is "
                   "not evidence."), ""]
        return lines
    lines += [f"Callbacks that referenced this pull request after it merged, "
              f"within {days} days"
              + ("" if complete else " (timeline not fully read)")
              + (f"; {omitted} more omitted" if omitted else "")
              + ": Issues, and pull requests or commits that revert it. Each "
              "card is the source's own title and body, or commit message, as "
              "recorded; judge only what it says about this pull request.", ""]
    ordered = sorted(cards, key=lambda c: (str(c.get("occurred_at") or ""),
                                           str(c.get("callback_id") or "")))
    for index, card in enumerate(ordered, start=1):
        lines.append(_card_heading(index, card))
        lines.append("")
        lines.append(f"- title: {card.get('title_verbatim') or '(no title)'}")
        kind = card.get("kind") or "issue"
        if kind == "revert_pull_request":
            merged_at = card.get("revert_merged_at") or "time not recorded"
            state = card.get("revert_state") or "unknown"
            lines.append("- merged: " + (f"yes · {merged_at}"
                                         if card.get("revert_merged")
                                         else f"no · state {state}"))
        elif kind == "revert_commit":
            committed = card.get("committed_at") or "time not recorded"
            lines.append(f"- committed: {committed}")
        lines.append("- same repository: "
                     + ("yes" if card.get("same_repository") else "no")
                     + (" · body truncated" if card.get("body_truncated") else ""))
        lines.append("")
        lines.append(_quote(str(card.get("body_verbatim") or "")))
        naming = [str(t) for t in (card.get("reference_texts_verbatim") or [])
                  if str(t).strip()]
        if naming:
            lines += ["", "- lines naming this pull request:", ""]
            for text in naming:
                lines += [_quote(text), ""]
        lines.append("")
    return lines


def _with_contents(document: str) -> str:
    """Prepend a table of contents carrying real line numbers.

    A file-editing agent reads with a viewer that silently truncates a large
    file: measured here, a 17.7 KB document came back with `<response clipped>`
    while a 14.7 KB one did not, and twelve of the hundred documents are over
    that. Everything past the cut is invisible — and invisible in the worst way,
    because coverage checks catch a *missing* message but not a defect the
    classifier never saw.

    So every document says where its parts are, and the instruction tells the
    reader to fetch them by range. Offsets are computed against the finished
    file, index included, so a line number here is the line number the viewer
    will report.
    """

    body = document.splitlines()
    entries = [(index, line[4:].strip())
               for index, line in enumerate(body) if line.startswith("### ")]
    if not entries:
        return document
    # The index is three lines of heading, one per entry, and one blank; the
    # body then starts after it, so every recorded offset shifts by that much.
    shift = 3 + len(entries) + 1
    head = ["## Contents", "",
            f"{len(entries)} sections. Read long documents by range rather than "
            "whole; a viewer truncates a large file without saying which part "
            "it kept."]
    head += [f"- line {index + shift + 1}: {title}" for index, title in entries]
    head.append("")
    return "\n".join(head + body) + "\n"
