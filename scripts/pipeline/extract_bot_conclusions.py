#!/usr/bin/env python3
"""Reduce a bot's pull-request comment to what the bot concluded.

The code-aware renderer uses this module to format bot messages.
Repeated boilerplate includes: an inventory of the
files the bot looked at, a restatement of the finding addressed at some *other*
AI, a fix-it button rendered as three hundred characters of signed URL, and a
table of coverage line numbers whose verdict was already stated in its first
line.

The rule this module is built around is that a finding is never removed. A
review bot's sentences are the thing the classifier is being asked to grade, so
the cost of dropping one is a wrong label, while the cost of keeping noise is
some tokens. Every rule here is therefore a *named* rule for a format that was
read first; a login with no rule gets `_generic_clean` and keeps its text.

Three consequences of that rule are worth stating, because they run against the
obvious approach:

- Collapsing every `<details>` is not safe. CodeRabbit posts its findings
  inside them ("Nitpick comments", "Additional comments not posted"), and in
  its older layout those live *nested inside* the chrome block "Review
  details". So `_prune_details` drops a chrome block only when no descendant
  block is a findings block, and otherwise recurses into it.
- Stripping HTML comments before this runs destroys evidence. Cursor puts the
  severity inside `<!-- **High Severity** -->` and the file/line anchors
  inside `<!-- LOCATIONS START ... -->`.
  `extract` therefore takes the *raw* body and promotes those to visible text.
- An image is not always decoration. Gemini's priority, Codex's P1/P2 badge and
  Greptile's P-badge are `alt` attributes, and SonarQube's verdict is the alt
  of a quality-gate badge. Images become their alt text here rather than the
  `[image]` placeholder the renderer would otherwise leave.

`lego_review.github.bot_registry.identify_bot` is used to decide *whether* a login is
a bot, but it cannot route these rules: it answers with a `BotSource` enum that
maps Codex, CodeScene and Korbit all onto `OTHER`, and it knows no status/CI
bot at all (codecov, sonarqubecloud, jit-ci, bors, packit, github-actions).
Format routing needs the login, so `_EXTRACTORS` is keyed on the login.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lego_review.github.bot_registry import identify_bot  # noqa: E402

# A markdown link target longer than this is machine chrome -- a signed JWT, a
# utm_-stuffed dashboard link, a permalink with a 40-character SHA in it. The
# link *text* is what states the conclusion ("0 Bugs", "Quality Gate failed",
# a file name), so the text is kept and only the target is dropped. Short
# targets are left alone: a bare CI-run URL is cheap and may be read as
# evidence.
_LONG_URL = 120

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")
_BLANKS = re.compile(r"\n{3,}")
# Unwrapping the markup inside a quoted block leaves runs of lines that are
# nothing but the quote marker; CodeRabbit posts findings six levels deep in
# <blockquote> inside a "> [!CAUTION]" callout.
_BLANK_QUOTE = re.compile(r"(?:^[ \t]*>[ \t>]*$\n){2,}", re.M)
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.M)

_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s]*)>?(?:\s+[\"'][^\"']*[\"'])?\s*\)")
_HTML_IMAGE = re.compile(r"<img\b[^>]*>", re.I)
_HTML_ATTR = re.compile(r"([a-zA-Z-]+)\s*=\s*\"([^\"]*)\"|([a-zA-Z-]+)\s*=\s*'([^']*)'")
_MD_LINK = re.compile(
    r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*<?([^)\s]*)>?(?:\s+[\"'][^\"']*[\"'])?\s*\)"
)
_HTML_ANCHOR_OPEN = re.compile(r"<a\b[^>]*>", re.I)
_HTML_ANCHOR_CLOSE = re.compile(r"</a\s*>", re.I)
_DATA_URI_DEF = re.compile(r"^\s*\[[^\]]+\]:\s*data:[^\s]+\s*$", re.M)
_DATA_URI = re.compile(r"data:[a-z0-9.+/-]+;base64,[A-Za-z0-9+/=]{40,}", re.I)
_SHIELDS_BADGE = re.compile(
    r"^https?://img\.shields\.io/badge/(?P<slug>[^?#/]+)", re.I
)

_DETAILS_TAG = re.compile(r"<details\b[^>]*>|</details\s*>", re.I)
_SUMMARY = re.compile(r"<summary\b[^>]*>(.*?)</summary\s*>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")
_FILE_SUMMARY = re.compile(r"^[\w./\\+-]+\.[A-Za-z0-9_+-]+( \(\d+\))?$")


# --------------------------------------------------------------------------
# small text utilities
# --------------------------------------------------------------------------


def _strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub(" ", text)).strip()


def _norm_summary(text: str) -> str:
    """A summary reduced to the words a rule can match on.

    Bot summaries carry a leading emoji that changes between releases
    ("Review details" became "📜 Review details" became "ℹ️ Review info") and a
    trailing count that changes per PR. Both are removed so a rule written once
    keeps matching.
    """

    plain = _strip_tags(text)
    plain = re.sub(r"\(\s*\d+[^)]*\)\s*$", "", plain)
    plain = re.sub(r"[^0-9A-Za-z\s./\\|_-]+", " ", plain)
    return re.sub(r"\s+", " ", plain).strip().casefold()


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _drop_lines(text: str, needles: tuple[str, ...]) -> str:
    """Remove whole lines containing any needle, outside code blocks.

    Bot footers are single lines ("Powered by Codecov...", "Comment
    `augment review` to trigger...") and matching them by substring is stable
    across the wording changes that a regex on the whole line is not.
    """

    lowered = tuple(n.casefold() for n in needles)

    def prune(chunk: str) -> str:
        return "\n".join(
            line
            for line in chunk.split("\n")
            if not any(n in line.casefold() for n in lowered)
        )

    return _outside_code(text, prune)


_FENCE_LINE = re.compile(r"^[ \t]*(`{3,}|~{3,})")


def _split_code(text: str) -> list[tuple[str, bool]]:
    """Split into (chunk, is_code) so markup rules never touch a code block.

    Without this, unwrapping `<div>` deleted a line from the middle of a
    Copilot code sample -- markup rules are for the prose around a finding,
    and a fenced block is the finding's evidence. An unterminated fence makes
    the tail a code chunk, which errs toward leaving text alone.
    """

    segments: list[tuple[str, bool]] = []
    buffer: list[str] = []
    fence = ""
    for line in text.splitlines(keepends=True):
        match = _FENCE_LINE.match(line)
        if not fence:
            if match:
                segments.append(("".join(buffer), False))
                buffer, fence = [line], match.group(1)
            else:
                buffer.append(line)
            continue
        buffer.append(line)
        closes = (
            match is not None
            and line.strip() == match.group(1)
            and match.group(1)[0] == fence[0]
            and len(match.group(1)) >= len(fence)
        )
        if closes:
            segments.append(("".join(buffer), True))
            buffer, fence = [], ""
    segments.append(("".join(buffer), bool(fence)))
    return segments


def _outside_code(text: str, transform: Callable[[str], str]) -> str:
    return "".join(
        chunk if is_code else transform(chunk) for chunk, is_code in _split_code(text)
    )


# --------------------------------------------------------------------------
# <details> tree
# --------------------------------------------------------------------------


def _top_level_details(text: str) -> list[tuple[int, int, int, int]]:
    """Spans of the outermost `<details>` blocks: (open, body, body_end, end).

    Stray `</details>` really occur -- Greptile emits one whose opener was
    inside an HTML comment -- so an unmatched close tag is ignored rather than
    treated as the end of something, and an unclosed `<details>` yields no span
    at all, which leaves its content untouched.
    """

    spans: list[tuple[int, int, int, int]] = []
    depth = 0
    start = body = 0
    for match in _DETAILS_TAG.finditer(text):
        if match.group(0).lower().startswith("</"):
            if depth == 0:
                continue
            depth -= 1
            if depth == 0:
                spans.append((start, body, match.start(), match.end()))
        else:
            if depth == 0:
                start, body = match.start(), match.end()
            depth += 1
    return spans


def _summary_of(block: str) -> str:
    match = _SUMMARY.search(block)
    return _norm_summary(match.group(1)) if match else ""


def _has_keep(inner: str, keep: Callable[[str], bool]) -> bool:
    return any(keep(_norm_summary(s)) for s in _SUMMARY.findall(inner))


def _prune_details(
    text: str,
    drop: Callable[[str], bool],
    keep: Callable[[str], bool],
) -> str:
    """Drop chrome `<details>` blocks, but never one that wraps a finding.

    `keep` exists because of CodeRabbit's older layout, where the findings
    block "Additional comments not posted" sits inside the chrome block "Review
    details". Dropping on the outer summary alone deleted eight findings from a
    single message; instead such a block is kept and pruned from the inside.
    """

    out: list[str] = []
    position = 0
    for open_at, body, body_end, end in _top_level_details(text):
        out.append(text[position:open_at])
        inner = text[body:body_end]
        summary = _summary_of(text[open_at:body_end])
        if not (drop(summary) and not _has_keep(inner, keep)):
            out.append(text[open_at:body])
            out.append(_prune_details(inner, drop, keep))
            out.append(text[body_end:end])
        position = end
    out.append(text[position:])
    return "".join(out)


def _prune_by_summary(
    text: str,
    drop_prefixes: tuple[str, ...],
    keep_prefixes: tuple[str, ...] = (),
) -> str:
    def drop(summary: str) -> bool:
        return bool(summary) and summary.startswith(drop_prefixes)

    def keep(summary: str) -> bool:
        return summary.startswith(keep_prefixes) or bool(
            _FILE_SUMMARY.match(summary)
        )

    return _prune_details(text, drop, keep)


# --------------------------------------------------------------------------
# generic cleaning, applied to every bot
# --------------------------------------------------------------------------


def _badge_text(alt: str, src: str) -> str:
    """What an image says, if anything.

    shields.io encodes `label-message-colour` in the path, which is the only
    place Jit's finding counts exist -- the alt is just "CRITICAL" while the
    number lives in the URL. Everything else falls back to the alt, and an
    image with no alt is decoration (SonarQube's row bullets) and disappears.
    """

    badge = _SHIELDS_BADGE.match(src or "")
    if badge:
        parts = [p for p in badge.group("slug").split("-") if p]
        if len(parts) >= 3:
            label = "-".join(parts[:-2]).replace("_", " ")
            return f"{label}: {parts[-2]}".strip()
    return (alt or "").strip()


def _images_to_alt(text: str) -> str:
    def markdown(match: re.Match[str]) -> str:
        return _badge_text(match.group(1), match.group(2))

    def html(match: re.Match[str]) -> str:
        attrs = {
            (pair[0] or pair[2]).lower(): (pair[1] or pair[3])
            for pair in _HTML_ATTR.findall(match.group(0))
        }
        return _badge_text(attrs.get("alt", ""), attrs.get("src", ""))

    return _HTML_IMAGE.sub(html, _MD_IMAGE.sub(markdown, text))


def _strip_link_targets(text: str) -> str:
    def link(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if len(target) > _LONG_URL and label.strip():
            return label
        return match.group(0)

    return _MD_LINK.sub(link, text)


def _generic_clean(text: str) -> str:
    """The only thing an unrecognised bot gets. Nothing is truncated here.

    Every step is reversible in meaning: an `<a>` keeps its text and loses only
    an attribute, an image becomes what it said, a base64 blob was never
    readable, an HTML comment was never visible on the page. `<details>` and
    `<summary>` are unwrapped rather than removed, because a summary line is
    frequently the verdict ("Pre-merge checks | 2 passed | 1 failed").
    """

    return _outside_code(text, _clean_markup).strip()


def _clean_markup(text: str) -> str:
    text = _images_to_alt(text)
    text = _HTML_ANCHOR_CLOSE.sub("", _HTML_ANCHOR_OPEN.sub("", text))
    text = re.sub(r"</?(?:picture|source)\b[^>]*>", "", text, flags=re.I)
    text = _DATA_URI_DEF.sub("", text)
    text = _DATA_URI.sub("[data omitted]", text)
    text = _HTML_COMMENT.sub("", text)
    text = _strip_link_targets(text)
    text = _SUMMARY.sub(lambda m: "\n" + _strip_tags(m.group(1)) + "\n", text)
    text = re.sub(r"</?details\b[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"</?(?:div|p|blockquote)\b[^>]*>", "\n", text, flags=re.I)
    # A space, not a newline: `<br>` is how CodeRabbit, Sourcery and Augment
    # separate items *inside* a markdown table cell, and a newline there
    # breaks the row in half.
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = _ZERO_WIDTH.sub("", text.replace("&nbsp;", " "))
    text = _TRAILING_SPACE.sub("", text)
    text = _BLANK_QUOTE.sub(">\n", text)
    return _BLANKS.sub("\n\n", text)


# --------------------------------------------------------------------------
# per-bot rules
# --------------------------------------------------------------------------

# Chrome: an inventory of what was looked at, the run's configuration, a
# prompt addressed at another AI, or an advertisement for the product.
_CODERABBIT_DROP = (
    "review details",
    "review info",
    "recent review info",
    "run configuration",
    "commits",
    "files selected for processing",
    "files skipped from review",
    "files with no reviewable changes",
    "files ignored due to path filters",
    "prompt for ai agents",
    "prompt for all review comments with ai agents",
    "fix all issues with ai agents",
    "finishing touches",
    "generate unit tests",
    "generate docstrings",
    "tips",
    "share",
    "remote mcp",
    "context from checks skipped due to timeout",
)

# Findings. A chrome block containing one of these is kept and pruned inside.
_CODERABBIT_KEEP = (
    "actionable comments",
    "additional comments",
    "outside diff range",
    "nitpick comments",
    "potential issue",
    "duplicate comments",
    "refactor suggestion",
    "comments failed to post",
    "passed checks",
    "failed checks",
    "warning",
    "additional context used",
    "tools",
)


def _coderabbit(text: str) -> str:
    """Keep every findings block; drop the inventory, the config and the ads.

    The "Prompt for AI Agents" block is dropped outright rather than deduped:
    it exists to be pasted into a coding agent, it restates the finding printed
    immediately above it in the same message, and it opens with an instruction
    ("Verify each finding against the current code and only fix it if needed")
    that the classifier has no business reading as content.
    """

    text = _prune_by_summary(text, _CODERABBIT_DROP, _CODERABBIT_KEEP)
    text = _drop_lines(
        text,
        (
            "@coderabbitai help",
            "you can configure your own custom pre-merge checks",
        ),
    )
    return _generic_clean(text)


_CURSOR_SEVERITY = re.compile(
    r"<!--\s*(\*\*(?:Critical|High|Medium|Low)\s+Severity\*\*)\s*-->", re.I
)
_CURSOR_LOCATIONS = re.compile(
    r"<!--\s*LOCATIONS START\s*(.*?)\s*LOCATIONS END\s*-->", re.S | re.I
)
_CURSOR_BUTTON = re.compile(
    r"<a\b[^>]*href=\"https://cursor\.com/[^\"]*\"[^>]*>.*?</a\s*>", re.S | re.I
)


def _cursor(text: str) -> str:
    """Promote the severity and the file/line anchors out of HTML comments.

    Bugbot hides both in comments that the renderer's `_visible()` deletes, so
    the document the classifier reads today states a bug with no severity and
    no location. They are promoted here, before any comment stripping, and the
    signed "Fix in Cursor"/"Fix in Web" buttons -- a kilobyte of JWT each --
    are dropped.
    """

    text = _CURSOR_SEVERITY.sub(lambda m: m.group(1), text)
    text = _CURSOR_LOCATIONS.sub(
        lambda m: "Locations:\n"
        + "\n".join(
            f"- {line.strip()}" for line in m.group(1).splitlines() if line.strip()
        ),
        text,
    )
    text = _CURSOR_BUTTON.sub("", text)
    text = _drop_lines(
        text,
        (
            "Bugbot Autofix is OFF",
            "Written by [Cursor Bugbot]",
            "This will update automatically on new commits",
        ),
    )
    return _generic_clean(text)


_GREPTILE_PROMPT = re.compile(
    r"<details\b[^>]*>\s*<summary>\s*Prompt To Fix[^<]*</summary\s*>(.*?)</details\s*>",
    re.S | re.I,
)
_GREPTILE_COMMENT = re.compile(
    r"\nComment:\n(.*?)(?=\n\s*How can I resolve this\?|\Z)", re.S
)


def _greptile(text: str) -> str:
    """Drop the AI prompt, but only after checking it restates something.

    Greptile's "Prompt To Fix All With AI" is a verbatim copy of its review
    comments wrapped in an instruction aimed at a model. Usually every one of
    those comments is already printed above it -- but not always, so each
    restated comment whose opening line is absent from the retained text is put
    back as plain text instead of being lost with the wrapper.
    """

    blocks = _GREPTILE_PROMPT.findall(text)
    retained = _GREPTILE_PROMPT.sub("", text)
    residue: list[str] = []
    for block in blocks:
        for comment in _GREPTILE_COMMENT.findall(block):
            head = next(
                (ln for ln in comment.strip().splitlines() if ln.strip()), ""
            )
            head = _norm_ws(head.strip("* "))
            if head and head not in _norm_ws(retained):
                residue.append(comment.strip())
    text = retained
    if residue:
        text += "\n\n" + "\n\n".join(residue)
    text = _drop_lines(text, ("Last reviewed commit:",))
    return _generic_clean(text)


def _sourcery(text: str) -> str:
    """Drop the rule encyclopaedia and the share links; keep the scorecard.

    "Explanation" is the static documentation of the named lint rule, identical
    across every message that cites the same rule (fourteen messages in this
    corpus are byte-identical), and the rule name and its link survive in the
    one-line finding above it. "Here's what I looked at" is kept: it is a
    per-category pass/fail verdict, which is exactly a conclusion.
    """

    text = _prune_by_summary(
        text,
        ("explanation", "tips and commands", "sourcery is free for open source"),
    )
    text = _drop_lines(text, ("Help me be more useful!",))
    return _generic_clean(text)


_CODECOV_DIFF = re.compile(
    r"```diff\n@@[^\n]*Coverage Diff[^\n]*\n.*?\n```", re.S
)


def _codecov(text: str) -> str:
    """Keep the verdict lines, the coverage delta and the failed tests.

    What goes is the per-flag, per-component and per-file tables, which are
    hundreds of rows of tracking URLs. The `@@ Coverage Diff @@` block is only
    a dozen lines and is the one part of that section that states a change
    rather than an enumeration, so it is lifted out before the block around it
    is dropped -- the header alone gives the new percentage but not the delta.
    """

    delta = _CODECOV_DIFF.search(text)
    text = _prune_by_summary(
        text,
        ("additional details and impacted files", "new features to boost your"),
        ("failed test", "stack traces"),
    )
    if delta and delta.group(0) not in text:
        text += "\n\n" + delta.group(0)
    text = _drop_lines(
        text,
        (
            "Powered by [Codecov]",
            "Continue to review full report",
            "Click here to learn more",
            "Read the [comment docs]",
            "= absolute <relative> (impact)",
            "Thoughts on this report?",
            "Take this short survey",
            "To view more test analytics",
            "Flags with carried forward coverage",
        ),
    )
    return _generic_clean(text)


def _github_actions(text: str) -> str:
    """`github-actions` is any workflow, so only Barecheck is recognised.

    Its whole conclusion is the first two lines -- a total and a diff -- and
    the rest is one `<details>` table of per-file uncovered line numbers, 58 KB
    of it in the worst message here. Anything else posted under this login
    falls through to the generic path with its text intact.
    """

    if "Barecheck - Code coverage report" in text:
        text = _prune_by_summary(text, ("uncovered files and lines",))
    return _generic_clean(text)


def _copilot(text: str) -> str:
    """Drop the per-file table; keep the suppressed comments, which are findings."""

    text = _prune_by_summary(
        text,
        ("show a summary per file",),
        ("comments suppressed",),
    )
    text = _drop_lines(text, ("Add Copilot custom instructions",))
    return _generic_clean(text)


_GEMINI_PRIORITY = re.compile(
    r"!\[(high|medium|low)\]\(https://www\.gstatic\.com/codereviewagent/[^)]*\)",
    re.I,
)


def _gemini(text: str) -> str:
    """The severity is an image; make it a word before anything eats images."""

    text = _GEMINI_PRIORITY.sub(lambda m: f"**{m.group(1).lower()} priority**", text)
    text = _prune_by_summary(text, ("using gemini code assist",))
    text = re.sub(r"^\[\^\d+\]:.*$", "", text, flags=re.M)
    return _generic_clean(text)


def _codex(text: str) -> str:
    """Drop the "About Codex in GitHub" boilerplate and the reaction prompt."""

    text = _prune_by_summary(text, ("about codex in github",))
    text = _drop_lines(text, ("Useful? React with",))
    return _generic_clean(text)


def _sonarqube(text: str) -> str:
    """Keep the quality gate and every count; drop the IDE advertisement."""

    text = _drop_lines(
        text,
        ("Catch issues before they fail your Quality Gate",),
    )
    return _generic_clean(text)


# Keyed on the login because `BotSource` cannot tell these formats apart: it
# has one value for Codex, CodeScene and Korbit, and no value at all for the
# status bots.
_EXTRACTORS: dict[str, Callable[[str], str]] = {
    "coderabbitai": _coderabbit,
    "cursor": _cursor,
    "cursor-bot": _cursor,
    "greptile-apps": _greptile,
    "sourcery-ai": _sourcery,
    "codecov": _codecov,
    "codecov-commenter": _codecov,
    "github-actions": _github_actions,
    "copilot-pull-request-reviewer": _copilot,
    "copilot": _copilot,
    "gemini-code-assist": _gemini,
    "chatgpt-codex-connector": _codex,
    "sonarqubecloud": _sonarqube,
    "sonarcloud": _sonarqube,
}


def normalize_login(login: str) -> str:
    """`coderabbitai[bot]` and `coderabbitai` are the same author."""

    return re.sub(r"\[bot\]$", "", str(login or "").strip()).casefold()


def is_bot(login: str, actor_type: str = "") -> bool:
    """Whether this author's messages should go through `extract`.

    Known bot logins also qualify when `actor_type` is unknown and the login
    has no `[bot]` suffix.
    """

    name = normalize_login(login)
    if not name:
        return False
    if name in _EXTRACTORS or identify_bot(login) is not None:
        return True
    if actor_type.casefold() in {"bot", "app"}:
        return True
    return name.endswith(("-bot", "_bot", "[bot]"))


def extract(login: str, body: str) -> str:
    """Reduce one bot message to its conclusions. Pure function of its inputs.

    Call this on the *raw* body, before any HTML-comment stripping: Cursor's
    severity and locations only exist inside comments and are promoted here.
    The result is safe to pass through the renderer's `_visible()` afterwards.
    """

    text = body or ""
    if not text.strip():
        return ""
    return _EXTRACTORS.get(normalize_login(login), _generic_clean)(text)
