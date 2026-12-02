#!/usr/bin/env python3
"""Validate classifier labels against the rendered evidence and project verdicts."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lego_review.pr_classifier.contract import (  # noqa: E402
    AUTHOR_SPOKEN,
    CODE_BACKED,
    DEFAULT_CERTIFIER_MINIMUM,
    INTRODUCED_WORDS,
    LABEL_BACKED,
    RAISER_SPOKEN,
    Behaviour,
    CallbackOutcome,
    CallbackVerdict,
    HeadStance,
    MessageClass,
    Priority,
    callback_outcome,
    clean_status,
    defect_blocks_clean,
    present_at_first,
    scope_of,
    verdict_for,
)
from scripts.pipeline.classifier_verifier_utils import (  # noqa: E402
    _CALLBACKS_HEADING,
    _CARD,
    _HEAD_LABEL,
    _actor,
    _document_facts_with_labels,
    _merged_reverts,
    _norm,
    route_of,
)

# Each review line carries the snapshot it was submitted on before the
# exact-head mark: `### E003 · review submitted · APPROVED by x · on S2 · exact_head`.
_REVIEW_LINE = re.compile(
    r"^### (E\d{3}) · review submitted(?: · ([A-Z_]+))?(?: by ([^\n·]+?))?"
    r"(?: · on S\d+)?( · exact_head)?$")
_MESSAGE_BYLINE = re.compile(r"^#### (M\d{3}) · (E\d{3}) · [^\n]*? · ([^\n]+)$")

_MESSAGE_HEAD = re.compile(
    r"^#### (M\d{3}) · (E\d{3}) · ([^\n·]*?) · ([^\n]+)$", re.M)
#: Reviewed snapshots with their timestamps and diff references.
_SNAPSHOT_ROW = re.compile(
    r"^\| (S\d+)(?: \(final head\))? \| `[0-9a-f]+` \| ([^|]*?) \| ([^|]*?) \|"
    r"$", re.M)
_COMMIT_HEAD = re.compile(r"^### (E\d{3}) · commit `", re.M)
#: Who counts as a maintainer for `accepted`/`disputed`: anyone the page shows
#: submitting a review, or merging. Both lines are printed by the renderer.
_REVIEW_BY = re.compile(
    r"^### E\d{3} · review submitted(?: · [A-Z_]+)? by ([^\n·]+)", re.M)
_MERGED_BY = re.compile(r"^### E\d{3} · MergedEvent\n\n- [^\n]*? · by ([^\n]+)$", re.M)
_PR_AUTHOR = re.compile(r"^PR author: ([^\n·]+)", re.M)
_COMMIT_ID = re.compile(r"E\d{3}")
#: A merge commit is rendered without a diff and says so under its heading.
_MERGE_COMMIT = re.compile(
    r"^### (E\d{3}) · commit `[0-9a-f]+`\n\n(?:- [^\n]*\n)*?- merge commit:", re.M)
_AT_SNAPSHOT = re.compile(r"^- At: .*?\bsnapshot (S\d+)", re.M)
_DIFF_PATH = re.compile(r"^\+\+\+ b/(.+)$|^--- a/(.+)$", re.M)


def _facts(document: str) -> dict[str, Any]:
    """Everything the checks read off the page, parsed once."""

    messages, texts, labels = _document_facts_with_labels(document)
    bylines: dict[str, tuple[str, bool]] = {}
    times: dict[str, str] = {}
    for ref, _event, when, byline in _MESSAGE_HEAD.findall(document):
        bylines[ref] = (_actor(byline), "(PR author)" in byline)
        times[ref] = when.strip()
    snapshots: list[str] = []
    first_reviewed: dict[str, str | None] = {}
    for sid, when, _diff in _SNAPSHOT_ROW.findall(document):
        snapshots.append(sid)
        when = when.strip()
        first_reviewed[sid] = when if when and when not in ("—", "merged") else None
    first_reviewed_version = snapshots[0] if snapshots else None
    commits = set(_COMMIT_HEAD.findall(document))
    merge_commits = set(_MERGE_COMMIT.findall(document))
    # Position of each commit on the final chain, and of each snapshot that
    # is a final-chain commit. The chain order is the order the commits were
    # applied; a rebased commit's timestamp does not give that.
    chain_pos: dict[str, int] = {}
    snapshot_pos: dict[str, int] = {}
    for m in re.finditer(
            r"^### (E\d{3}) · commit `[0-9a-f]+`\n(?:.*\n)*?- final chain: (\d+)/\d+"
            r"(?:\n(?:- [^\n]*\n)*?- this commit is snapshot (S\d+))?", document, re.M):
        chain_pos[m.group(1)] = int(m.group(2))
        if m.group(3):
            snapshot_pos[m.group(3)] = int(m.group(2))
    # the snapshot each message was written against, from its own `- At:` line
    source_snapshot: dict[str, str] = {}
    for ref, event in messages.items():
        block = texts.get(event, "")
        hit = _AT_SNAPSHOT.search(block)
        if hit:
            source_snapshot[ref] = hit.group(1)
    maintainers = {_actor(m).strip() for m in _REVIEW_BY.findall(document)}
    maintainers |= {_actor(m).strip() for m in _MERGED_BY.findall(document)}
    author = _PR_AUTHOR.search(document)
    return {
        "messages": messages, "texts": texts, "labels": labels,
        "bylines": bylines, "times": times, "snapshots": snapshots,
        "first_reviewed": first_reviewed, "commits": commits,
        "merge_commits": merge_commits,
        "source_snapshot": source_snapshot,
        "message_events": set(messages.values()),
        "maintainers": maintainers,
        "pr_author": author.group(1).strip().casefold() if author else "",
        "chain_pos": chain_pos, "snapshot_pos": snapshot_pos,
        "first_reviewed_version": first_reviewed_version,
    }


def _quoted_body(block: str) -> str:
    """Only what the person wrote: the `> ` lines, not the anchor or hunk."""

    return _norm("\n".join(line for line in block.splitlines()
                           if line.startswith(">")))


def _content(line: str) -> str:
    """A changed line's content with its marker and whitespace runs removed.

    The model copies diff lines with tabs collapsed to spaces about half the
    time, and occasionally with the wrong `+`/`-` marker; neither changes
    which line it means. What is still required: the content is a changed
    line of the cited diff, not a context line and not another file's.
    """

    return " ".join(line[1:].split()) if line[:1] in "+-~" else " ".join(line.split())


_DIFF_HEADER = ("+++ b/", "+++ /dev/null", "--- a/", "--- /dev/null")


def _diff_lines(text: str) -> set[str]:
    # only the file headers are excluded: a removed line whose content starts
    # with `--` (an SQL or Lua comment) is a `---…` line and still quotable
    return {_content(line) for line in text.splitlines()
            if line[:1] in "+-~" and not line.startswith(_DIFF_HEADER)}


_FILE_LINE = re.compile(r"^(\+\+\+ b/|--- a/|\+\+\+ /dev/null|--- /dev/null|"
                        r"rename (from|to) |new file mode|deleted file mode)")


def _file_lines(section: str) -> set[str]:
    """The lines that state what happened to the file itself: its headers and
    rename / new / deleted markers.  A defect about a file being added,
    removed or moved has no changed content line to quote; these are what
    the model quotes then (63 of 219 quote rejects in the retry run)."""

    return {" ".join(line.split()) for line in section.splitlines()
            if _FILE_LINE.match(line)}


def _quotes_diff(quote: str, section: str) -> bool:
    """Does `quote` copy changed lines of this diff section?

    A quote is usually one line, but a model that wants to show a two-line
    change writes both, joined by a newline (9 of 23 quote rejects in the
    first 570 results of the full run). Every non-empty line must be a
    changed line of the section -- or one of the section's own file lines
    (header, rename, new/deleted marker) -- which is at least as strong as
    one line.
    """

    lines = [line for line in quote.splitlines() if line.strip()]
    if not lines:
        return False
    changed = _diff_lines(section)
    files = _file_lines(section)
    return all(_content(line) in changed or " ".join(line.split()) in files
               for line in lines)


def _diff_paths(text: str) -> set[str]:
    return {a or b for a, b in _DIFF_PATH.findall(text)}


def _diff_section(text: str, path: str) -> str | None:
    """The part of a diff file that changes `path` (old or new name), or None."""

    out = []
    for section in re.split(r"(?m)^(?=diff --git )", text):
        if section.startswith("diff --git ") and path in _diff_paths(section):
            out.append(section)
    return "\n".join(out) if out else None




def check(result: Any, document: str,
          diffs: dict[str, str]) -> list[dict[str, str]]:
    problems: list[dict[str, str]] = []

    def bad(code: str, detail: str) -> None:
        problems.append({"code": code, "detail": detail[:200]})

    if not isinstance(result, dict):
        return [{"code": "not_an_object", "detail": type(result).__name__}]
    f = _facts(document)
    messages = f["messages"]

    said = result.get("messages")
    if not isinstance(said, dict):
        bad("messages_missing", "`messages` must be an object of ref -> class")
        said = {}
    for ref in sorted(set(messages) - set(said)):
        bad("message_not_classified", ref)
    for ref in sorted(set(said) - set(messages)):
        bad("unknown_message_ref", ref)
    for ref, value in said.items():
        if value not in {item.value for item in MessageClass}:
            bad("bad_class", f"{ref}={value!r}")

    defects = result.get("defects")
    if not isinstance(defects, list):
        bad("defects_missing", "`defects` must be a list")
        return problems
    # Every defect message raises a listed defect, and every listed defect
    # cites a defect message. Discussion replies may be cited alongside it.
    referenced = {r for d in defects if isinstance(d, dict)
                  for r in (d.get("from") or []) if isinstance(r, str)}
    for ref in sorted(set(said) - referenced):
        if said[ref] == MessageClass.DEFECT.value:
            bad("defect_message_without_defect", ref)

    valid_introduced = INTRODUCED_WORDS | set(f["snapshots"]) | f["commits"]
    # Identify corpora with separate cumulative and incremental diff files.
    versioned = any(name.endswith(".incremental.diff") for name in diffs)
    for index, defect in enumerate(defects):
        where = f"defects[{index}]"
        if not isinstance(defect, dict):
            bad("defect_not_an_object", where)
            continue
        if not str(defect.get("claim") or "").strip():
            bad("empty_claim", where)
        if not str(defect.get("category") or "").strip():
            bad("empty_category", where)
        if str(defect.get("priority") or "") not in {p.value for p in Priority}:
            bad("bad_priority", f"{where} priority={defect.get('priority')!r}")
        introduced = str(defect.get("introduced_in") or "")
        if introduced not in valid_introduced:
            bad("bad_introduced_in", f"{where} introduced_in={introduced!r}")

        refs = defect.get("from")
        if not isinstance(refs, list) or not refs:
            bad("empty_from", where)
            refs = []
        for ref in refs:
            if ref not in messages:
                bad("unknown_from_ref", f"{where} {ref!r}")
        refs = [r for r in refs if r in messages]
        if refs and not any(said.get(r) == MessageClass.DEFECT.value for r in refs):
            bad("no_defect_classified_source",
                f"{where} none of {refs} is classified defect")
        # `from` is the whole thread the defect was aggregated from; who
        # raised it is the author of its earliest message.  A reply the model
        # folded into `from` (the author's "good point", say) is discussion,
        # not a second raising -- treating it as one rejected 29 of the retry
        # run's 173 accepted_by_raiser results, and put the accepting message
        # on both sides of the chronology check.
        root = min(refs, key=lambda r: messages[r]) if refs else None
        raisers = {f["bylines"][root][0]} if root in f["bylines"] else set()
        # anyone who spoke in the thread may retract it (`reviewer_conceded`)
        participants = {f["bylines"][r][0] for r in refs if r in f["bylines"]}
        all_by_author = bool(root) and f["bylines"].get(root, ("", False))[1]

        raw = str(defect.get("behavior") or "")
        if raw not in {b.value for b in Behaviour}:
            bad("bad_behavior", f"{where} behavior={raw!r}")
            continue
        behaviour = Behaviour(raw)
        event, quote, path = (defect.get("event"), defect.get("quote"),
                              defect.get("path"))
        if path and behaviour not in CODE_BACKED:
            bad("path_without_fixed", where)
        if behaviour is Behaviour.UNCLEAR:
            if event or quote:
                bad("unclear_with_citation", where)
            continue
        if not event:
            bad("missing_event", where)
            continue
        event = str(event)
        # A message cited by its `M###` is the same citation as its `E###`:
        # the heading prints both and they are one-to-one. GLM writes the M
        # form for a fifth of spoken behaviours; the check is unchanged.
        if event in messages:
            event = messages[event]
        source_events = [messages[r] for r in refs]
        latest_event = max(source_events, default=None)
        latest_time = max((f["times"].get(r, "") for r in refs), default="")
        # spoken evidence is a reply in that thread: it need only follow the
        # message that raised the defect
        root_event = messages[root] if root else None

        if behaviour in CODE_BACKED:
            src_snaps = [f["source_snapshot"][r] for r in refs
                         if r in f["source_snapshot"]]
            if versioned:
                # `fixed` cites the version whose incremental shows the change
                if event not in f["snapshots"]:
                    bad("fixed_must_cite_a_version", f"{where} {event!r}")
                    continue
                name = f"{event}.incremental.diff"
                if name not in diffs:
                    name = f"{event}.cumulative.diff"
                order = f["snapshots"]
                if src_snaps:
                    if order.index(event) <= max(order.index(s) for s in src_snaps
                                                 if s in order):
                        bad("version_not_after_source",
                            f"{where} {event} is not after the version the "
                            f"defect was raised on ({max(src_snaps)})")
                else:
                    when = f["first_reviewed"].get(event)
                    if when and latest_time and when <= latest_time:
                        bad("evidence_not_after_source",
                            f"{where} cites {event} first reviewed {when}, "
                            f"latest source at {latest_time}")
            elif event in f["commits"]:
                name = f"{event}.diff"
                src_pos = [f["snapshot_pos"][s] for s in src_snaps
                           if s in f["snapshot_pos"]]
                if event in f["chain_pos"] and src_pos:
                    if f["chain_pos"][event] <= max(src_pos):
                        bad("commit_not_after_source_snapshot",
                            f"{where} {event} is at chain position "
                            f"{f['chain_pos'][event]}, source snapshot at "
                            f"{max(src_pos)}")
                elif latest_event is not None and event <= latest_event:
                    # positions cannot be compared (source snapshot rewritten
                    # away, or the commit off the chain): fall back to event
                    # order, which is chronological for messages
                    bad("evidence_not_after_source",
                        f"{where} cites {event}, latest source at "
                        f"{latest_event}")
            elif event in f["snapshots"]:
                name = f"{event}.diff"
                when = f["first_reviewed"].get(event)
                if when and latest_time and when <= latest_time:
                    bad("evidence_not_after_source",
                        f"{where} cites {event} first reviewed {when}, "
                        f"latest source at {latest_time}")
            else:
                bad("fixed_cites_neither_commit_nor_snapshot", f"{where} {event!r}")
                continue
            text = diffs.get(name)
            if text is None:
                if event in f["merge_commits"]:
                    bad("fixed_cites_merge_commit", f"{where} {event}")
                else:
                    bad("fixed_cites_uncollected_diff", f"{where} {name}")
                continue
            section = None
            if not str(path or "").strip():
                bad("missing_path", where)
            elif (section := _diff_section(text, str(path))) is None:
                bad("path_not_in_diff", f"{where} {path!r} not in {name}")
            if not str(quote or "").strip():
                bad("missing_quote", where)
            elif section is not None and not _quotes_diff(str(quote), section):
                # the line must come from that file's part of the diff
                bad("quote_not_in_diff",
                    f"{where} {str(quote)[:80]!r} not in {path}'s section of {name}")
            continue

        if event not in f["texts"]:
            bad("unknown_event_ref", f"{where} {event!r}")
            continue
        if behaviour in LABEL_BACKED:
            # the label is the state of the review that carried a source
            # message; a label on some other review is not this defect's
            if not any(behaviour.value in f["labels"].get(messages[r], set())
                       for r in refs):
                bad("label_not_on_source",
                    f"{where} {behaviour.value}: no source message's review "
                    f"carries that label")
            continue

        # spoken: a message, a verbatim quote, the right speaker, and later
        if event not in f["message_events"]:
            bad("spoken_behaviour_cites_non_message",
                f"{where} {behaviour.value} cites {event}, not a message")
            continue
        speaker_ref = next(r for r, e in messages.items() if e == event)
        speaker, is_author = f["bylines"].get(speaker_ref, ("", False))
        if not str(quote or "").strip():
            bad("missing_quote", where)
        elif _norm(str(quote)) not in _quoted_body(f["texts"][event]):
            bad("quote_not_in_event", f"{where} {str(quote)[:80]!r}")
        if behaviour in AUTHOR_SPOKEN:
            # `accepted` and `disputed`: the author, or a maintainer the page
            # shows reviewing or merging; never a raiser, and `accepted` never
            # the author on their own defect
            word = behaviour.value
            if not is_author and speaker not in f["maintainers"]:
                bad(f"{word}_not_by_author_or_maintainer",
                    f"{where} {event} by {speaker}")
            if speaker in raisers:
                bad(f"{word}_by_raiser", f"{where} {event} by {speaker}")
            if behaviour is Behaviour.ACCEPTED and all_by_author and is_author:
                bad("accepted_on_author_raised_defect", where)
        elif behaviour in RAISER_SPOKEN and speaker not in participants:
            bad("conceded_not_by_raiser", f"{where} {event} by {speaker}")
        if root_event is not None and event <= root_event:
            bad("evidence_not_after_source",
                f"{where} cites {event}, defect raised at {root_event}")
    if route_of(document) == "clean":
        check_clean(result, document, f["texts"], messages, bad)
    return problems


def _head_facts(document: str) -> tuple[
        dict[str, tuple[str, str]], list[tuple[str, str, str]],
        dict[str, str], bool]:
    """What the clean route printed, read back off the page (rendered line shapes).

    Returns the labelled messages (`M###` -> (`plain`|`local`, actor)), the
    exact-head review lines in document order as (`E###`, state, actor), the
    text of every callback card by `C###`, and whether a horizon was
    collected at all.
    """

    labelled: dict[str, tuple[str, str]] = {}
    reviews: list[tuple[str, str, str]] = []
    cards: dict[str, str] = {}
    message: str | None = None
    actor = ""
    card: str | None = None
    buffer: list[str] = []
    for line in document.splitlines():
        found = _MESSAGE_BYLINE.match(line)
        if found:
            message, actor = found.group(1), _actor(found.group(3))
        elif line.startswith("### ") or line.startswith("## "):
            message = None
        if message and line.startswith("- Labels:"):
            label = _HEAD_LABEL.search(line)
            if label:
                labelled[message] = ("local" if label.group(1) else "plain", actor)
        review = _REVIEW_LINE.match(line)
        if review and review.group(4):
            reviews.append((review.group(1), review.group(2) or "",
                            _actor(review.group(3) or "")))
        opened = _CARD.match(line)
        if opened:
            if card:
                cards[card] = "\n".join(buffer)
            card, buffer = opened.group(1), [line]
            continue
        if card:
            if line.startswith("## ") or line.startswith("### "):
                cards[card] = "\n".join(buffer)
                card = None
            else:
                buffer.append(line)
    if card:
        cards[card] = "\n".join(buffer)
    tail = document.split(_CALLBACKS_HEADING, 1)
    collected = len(tail) == 2 and not tail[1].lstrip().startswith("Not collected")
    return labelled, reviews, cards, collected


def check_clean(result: dict[str, Any], document: str,
                texts: dict[str, str], messages: dict[str, str],
                bad: Any) -> None:
    """The clean route's two extra lists, checked like `messages`: every
    labelled message gets one stance, every card one verdict."""

    labelled, _reviews, cards, _collected = _head_facts(document)
    head = result.get("head")
    if not isinstance(head, list):
        bad("head_missing", "`head` must be a list")
        head = []
    seen: set[str] = set()
    for index, item in enumerate(head):
        where = f"head[{index}]"
        if not isinstance(item, dict):
            bad("head_item_not_an_object", where)
            continue
        ref = item.get("message")
        if ref not in labelled:
            bad("head_ref_not_labelled", f"{where} {ref!r}")
            continue
        if ref in seen:
            bad("head_ref_repeated", ref)
            continue
        seen.add(ref)
        raw = str(item.get("stance") or "")
        if raw not in {s.value for s in HeadStance}:
            bad("bad_stance", f"{where} stance={raw!r}")
            continue
        stance = HeadStance(raw)
        quote = item.get("quote")
        body = _quoted_body(texts.get(messages.get(ref, ""), ""))
        if stance is HeadStance.NEITHER:
            if quote and _norm(str(quote)) not in body:
                bad("quote_not_in_message", f"{where} {str(quote)[:80]!r}")
            continue
        if stance is HeadStance.AFFIRMED and labelled[ref][0] == "local":
            bad("affirmed_on_local", f"{where} {ref}")
        if not str(quote or "").strip():
            bad("missing_quote", where)
        elif _norm(str(quote)) not in body:
            bad("quote_not_in_message", f"{where} {str(quote)[:80]!r}")
    for ref in sorted(set(labelled) - seen):
        bad("head_not_covered", ref)

    callbacks = result.get("callbacks", [])
    if not isinstance(callbacks, list):
        bad("callbacks_missing", "`callbacks` must be a list")
        callbacks = []
    seen_cards: set[str] = set()
    for index, item in enumerate(callbacks):
        where = f"callbacks[{index}]"
        if not isinstance(item, dict):
            bad("callback_not_an_object", where)
            continue
        card = item.get("card")
        if card not in cards:
            bad("unknown_card_ref", f"{where} {card!r}")
            continue
        if card in seen_cards:
            bad("card_repeated", card)
            continue
        seen_cards.add(card)
        raw = str(item.get("verdict") or "")
        if raw not in {v.value for v in CallbackVerdict}:
            bad("bad_verdict", f"{where} verdict={raw!r}")
            continue
        quote = item.get("quote")
        if CallbackVerdict(raw) is CallbackVerdict.NEGATIVE_CALLBACK:
            if not str(quote or "").strip():
                bad("missing_quote", where)
            elif _norm(str(quote)) not in _norm(cards[card]):
                bad("quote_not_in_card", f"{where} {str(quote)[:80]!r}")
        elif quote and _norm(str(quote)) not in _norm(cards[card]):
            bad("quote_not_in_card", f"{where} {str(quote)[:80]!r}")
    for card in sorted(set(cards) - seen_cards):
        bad("card_not_covered", card)


def callback_collection(document: str) -> dict[str, Any]:
    """Keep collection coverage separate from observed callback verdicts."""
    section = document.split(_CALLBACKS_HEADING, 1)
    header = section[1].lstrip().splitlines()[0] if len(section) == 2 else ""
    collected = bool(header) and not header.startswith("Not collected")
    complete = None
    if collected:
        if (header.startswith("Collection incomplete")
                or "timeline not fully read" in header):
            complete = False
        elif header.startswith(("Collection complete", "Callbacks that referenced")):
            complete = True
    days = re.search(r"within (\d+) days", header)
    omitted = re.search(r"; (\d+) more omitted", header)
    return {
        "collected": collected, "timeline_complete": complete,
        "horizon_days": int(days.group(1)) if days else None,
        "omitted_callback_count": int(omitted.group(1)) if omitted else 0,
    }


def project_clean(result: dict[str, Any], document: str) -> dict[str, Any]:
    """Project the clean verdict at both certifier thresholds.

    Combine final-head approvals and affirmations with objections, standing
    findings and post-merge callbacks. Every priority can block clean status;
    fixed, conceded and disputed findings are settled.
    """

    labelled, reviews, cards, collected = _head_facts(document)
    approvers: set[str] = set()
    latest: dict[str, str] = {}
    for _event, state, actor in reviews:
        if not actor:
            continue
        if state == "APPROVED":
            approvers.add(actor)
        latest[actor] = state
    platform_objectors = {a for a, s in latest.items() if s == "CHANGES_REQUESTED"}
    affirmers: set[str] = set()
    objectors: set[str] = set()
    for item in result.get("head") or []:
        actor = labelled[str(item["message"])][1]
        stance = HeadStance(str(item["stance"]))
        if stance is HeadStance.AFFIRMED:
            affirmers.add(actor)
        elif stance is HeadStance.OBJECTED:
            objectors.add(actor)
    standing = [i for i, d in enumerate(result.get("defects") or [])
                if defect_blocks_clean(Priority(str(d["priority"])),
                                       Behaviour(str(d["behavior"])))]
    verdicts = [CallbackVerdict(str(item["verdict"]))
                for item in result.get("callbacks") or []]
    merged_reverts = _merged_reverts(cards)
    outcome = callback_outcome(collected, verdicts, merged_reverts)
    certifiers = approvers | affirmers
    opposition = bool(platform_objectors or objectors or standing) \
        or outcome in (CallbackOutcome.EXPLICIT_DEFECT, CallbackOutcome.REVERTED)
    thresholds = {}
    for minimum in (1, 2):
        status, conflict = clean_status(len(certifiers), opposition, minimum)
        thresholds[str(minimum)] = {"status": status.value, "conflict": conflict}
    default = thresholds[str(DEFAULT_CERTIFIER_MINIMUM)]
    return {
        "status": default["status"], "conflict": default["conflict"],
        "certifier_minimum": DEFAULT_CERTIFIER_MINIMUM, "thresholds": thresholds,
        "certifiers": sorted(certifiers), "platform_approvers": sorted(approvers),
        "affirmers": sorted(affirmers),
        "platform_objectors": sorted(platform_objectors),
        "objectors": sorted(objectors), "standing_defects": standing,
        "callback_outcome": outcome.value, "merged_reverts": merged_reverts,
        "callback_collection": callback_collection(document),
    }


def project(result: dict[str, Any], document: str) -> list[dict[str, Any]]:
    """Verdict, scope and presence per defect. A pure mapping."""

    f = _facts(document)
    order = f["snapshots"]
    first = f.get("first_reviewed_version") or (order[0] if order else None)
    # `present_at_first` in the contract takes the order with the anchor at
    # index 0; with every commit a version, the anchor is the first reviewed
    # one, so the order is cut there.
    anchored = order[order.index(first):] if first in order else order
    out = []
    for index, defect in enumerate(result.get("defects") or []):
        behaviour = Behaviour(str(defect["behavior"]))
        introduced = str(defect.get("introduced_in") or "unknown")
        placed = introduced
        if _COMMIT_ID.fullmatch(introduced):
            # a commit is placed by the first snapshot that contains it, by
            # chain position; when either position is unknown (the anchor
            # snapshot was force-pushed away) the placement is unknown and the
            # contract's default -- present -- stands
            pos = f["chain_pos"].get(introduced)
            anchor_pos = f["snapshot_pos"].get(first) if first else None
            if pos is not None and anchor_pos is not None:
                placed = first if pos <= anchor_pos else next(
                    (s for s in anchored[1:]
                     if f["snapshot_pos"].get(s, -1) >= pos), "unknown_later")
        refs = [r for r in defect.get("from") or [] if r in f["messages"]]
        sources = sorted({f["source_snapshot"][r] for r in refs
                          if r in f["source_snapshot"]},
                         key=lambda s: order.index(s) if s in order else 99)
        out.append({
            **defect, "index": index,
            "verdict": verdict_for(behaviour).value,
            "scope": scope_of(introduced).value,
            "present_at_first": (False if placed == "unknown_later"
                                 else present_at_first(placed, anchored)),
            "source_snapshots": sources,
            "raised_by_author": bool(refs) and all(
                f["bylines"].get(r, ("", False))[1] for r in refs),
        })
    return out


def _pairs_from_job(jobs: Path | list[Path],
                    corpus: Path) -> list[tuple[str, Path, Path]]:
    shard_of: dict[str, str] = {}
    with (corpus / "documents.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if "shard" in row:
                    shard_of[row["slug"]] = row["shard"]
    # one trial per slug: when the job dirs hold several (a retried task, a
    # doubly launched job, or a resumed run in its own dir), keep the one that
    # produced a result, preferring a verified one; otherwise the first
    chosen: dict[str, Path] = {}

    def rank(trial: Path) -> tuple[int, int, str]:
        return (0 if (trial / "verifier" / "reward.txt").exists() else 1,
                0 if (trial / "artifacts" / "result.json").exists() else 1,
                trial.name)

    for trial in sorted(t for job in ([jobs] if isinstance(jobs, Path) else jobs)
                        for t in job.iterdir()):
        if not trial.is_dir() or "__" not in trial.name:
            continue
        slug = trial.name.rsplit("__", 1)[0]
        if slug not in shard_of:
            continue
        if slug not in chosen or rank(trial) < rank(chosen[slug]):
            chosen[slug] = trial
    return [(slug, trial / "artifacts" / "result.json",
             corpus / "documents" / shard_of[slug] / slug)
            for slug, trial in sorted(chosen.items())]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--job", type=Path, required=True, nargs="+",
                        help="one or more job dirs for the same corpus; a slug "
                             "present in several keeps one trial")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="write results.jsonl here")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    counts: Counter = Counter()
    codes: Counter = Counter()
    clean_counts: Counter = Counter()
    dist: dict[str, Counter] = {k: Counter() for k in (
        "behavior", "verdict", "priority", "introduced_in", "scope")}
    for slug, path, doc_dir in _pairs_from_job(args.job, args.corpus):
        if not path.exists():
            counts["no_result"] += 1
            rows.append({"slug": slug, "status": "no_result", "problems": []})
            continue
        try:
            # `strict=False`: a `fixed` quote copies a diff line verbatim, and
            # diff lines carry raw tabs; the model writes them unescaped. The
            # quote is still checked byte-for-byte against the diff file.
            result = json.loads(path.read_text(), strict=False)
        except json.JSONDecodeError as error:
            counts["unparsable"] += 1
            rows.append({"slug": slug, "status": "unparsable",
                         "problems": [{"code": "bad_json",
                                       "detail": str(error)[:200]}]})
            continue
        document = (doc_dir / "pr.md").read_text()
        diffs = {p.name: p.read_text(errors="replace")
                 for p in sorted((doc_dir / "diffs").glob("*.diff"))}
        problems = check(result, document, diffs)
        codes.update(p["code"] for p in problems)
        counts["passed" if not problems else "failed"] += 1
        projected = None
        route = route_of(document)
        if not problems:
            projected = {**result, "route": route,
                         "defects": project(result, document)}
            if route == "clean":
                projected["clean"] = project_clean(result, document)
                clean_counts[projected["clean"]["status"]] += 1
            for d in projected["defects"]:
                for key in dist:
                    dist[key][str(d.get(key))] += 1
        rows.append({"slug": slug, "status": "passed" if not problems else "failed",
                     "messages": len(result.get("messages") or {}),
                     "defects": len(result.get("defects") or []),
                     "problems": problems, "result": projected})

    if args.output:
        with args.output.open("w", encoding="utf-8") as handle:
            for row in rows:
                if row["status"] == "passed":
                    handle.write(json.dumps({"slug": row["slug"], **row["result"]},
                                            ensure_ascii=False) + "\n")
    summary = {
        "results": len(rows), "status_counts": dict(counts),
        "problem_counts": dict(codes.most_common()),
        "defects": sum(r.get("defects", 0) or 0 for r in rows),
        "distributions": {k: dict(v.most_common()) for k, v in dist.items()},
    }
    if clean_counts:
        summary["clean_status_counts"] = dict(sorted(clean_counts.items()))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
