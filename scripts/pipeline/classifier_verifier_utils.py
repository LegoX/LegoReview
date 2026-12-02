"""Parse rendered evidence for the code-aware classifier verifier."""

from __future__ import annotations

import re

_MESSAGE = re.compile(r"^#### (M\d{3}) · (E\d{3}) ", re.M)


_ROUTE = re.compile(r"^PR author: [^\n]* · route: clean\b", re.M)


_CARD = re.compile(r"^### (C\d{3}) · (issue|revert pull request|revert commit) ")


_CARD_MERGED = re.compile(r"^- merged: yes\b", re.M)


_HEAD_LABEL = re.compile(r"`exact_head( \(local\))?`")


_CALLBACKS_HEADING = "## Post-merge callbacks"


def route_of(document: str) -> str:
    """Read the classifier route from the rendered PR header."""

    return "clean" if _ROUTE.search(document) else "defect"


_LABEL_NAMES = re.compile(r"`(outdated|changes_requested)`")


def _document_facts_with_labels(document: str) -> tuple[
        dict[str, str], dict[str, str], dict[str, set[str]]]:
    """As `_document_facts`, plus the printed labels each event carries.

    The three label-backed behaviours are read off the page, so their citation
    is checkable against the page: `outdated` and `changes_requested` are
    printed on a `- Labels:` line under the message, `changes_requested` is
    also the state on a `review submitted` line, and `self_review` is the
    `(PR author)` tag in the byline (the renderer deliberately does not print
    it as a label).
    """

    messages = {ref: event for ref, event in _MESSAGE.findall(document)}
    texts: dict[str, str] = {}
    labels: dict[str, set[str]] = {}
    current: str | None = None
    buffer: list[str] = []
    for line in document.splitlines():
        found = re.match(r"^#{3,4} .*?\b(E\d{3})\b", line)
        if found:
            if current:
                texts[current] = "\n".join(buffer)
            current, buffer = found.group(1), [line]
            carried = labels.setdefault(current, set())
            if "(PR author)" in line:
                carried.add("self_review")
            if "review submitted" in line and "CHANGES_REQUESTED" in line:
                carried.add("changes_requested")
            continue
        if current:
            buffer.append(line)
            if line.startswith("- Labels:"):
                labels[current].update(_LABEL_NAMES.findall(line))
    if current:
        texts[current] = "\n".join(buffer)
    return messages, texts, labels


def _actor(byline: str) -> str:
    """The login in a byline, without the `(PR author)` or `(bot)` tag."""

    return re.sub(r" \((?:PR author|bot)\)$", "", byline.strip()).casefold()


_QUOTE_MARK = re.compile(r"(?m)^\s*> ?")


def _norm(text: str) -> str:
    """Normalize quote markers and whitespace for verbatim matching."""

    return " ".join(_QUOTE_MARK.sub("", text or "").split())


def _merged_reverts(cards: dict[str, str]) -> int:
    """Cards that revert the change and landed: revert commits, and revert
    pull requests whose card says `merged: yes`. Read off the page the
    renderer printed, never off the classifier's answer."""

    count = 0
    for text in cards.values():
        heading = text.split("\n", 1)[0]
        if "· revert commit " in heading:
            count += 1
        elif "· revert pull request " in heading and _CARD_MERGED.search(text):
            count += 1
    return count
