"""Tolerant parser and canonical schema for model-written ``review.json``.

Normalization changes representation only.  Original non-canonical values are
kept under ``_raw_*`` fields so collection never invents a severity, verdict,
or location that the model did not provide.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, MutableMapping

VALID_CORRECTNESS = {"patch is correct", "patch is incorrect"}
VALID_CLASSIFICATIONS = {"must_fix", "nice_to_fix"}
# review (review-json) findings carry `priority` instead of `classification`.
# Both are kept on the normalized finding; `classification` is derived from
# `priority` so the shared candidate schema and score readers keep
# working, and `priority` is what a review consumer should read.
VALID_PRIORITIES = {"P0", "P1", "P2", "P3"}
PRIORITY_TO_CLASSIFICATION = {
    "P0": "must_fix",
    "P1": "must_fix",
    "P2": "nice_to_fix",
    "P3": "nice_to_fix",
}
_TITLE_PRIORITY = re.compile(r"^\s*\[(P[0-3])\]", re.I)
_VALID_ESCAPES = set('"\\/bfnrtu')
_CONTROL_ESCAPE = {"\n": "\\n", "\t": "\\t", "\r": "\\r"}
_LOCATION_TEXT = re.compile(
    r"^\s*(?P<path>[^\s:()]+\.[A-Za-z0-9_+]+)"
    r"(?::(?P<start>\d+)(?:\s*[-–~]\s*(?P<end>\d+))?)?"
)


def review_schema_errors(review: Any) -> list[str]:
    """Return strict canonical-contract violations for one normalized review."""

    errors: list[str] = []
    if not isinstance(review, dict):
        return ["review must be an object"]
    findings = review.get("findings")
    if not isinstance(findings, list):
        errors.append("findings must be an array")
        findings = []
    for index, finding in enumerate(findings):
        prefix = f"findings[{index}]"
        if not isinstance(finding, dict):
            errors.append(f"{prefix} must be an object")
            continue
        title = finding.get("title")
        if not isinstance(title, str) or not title.strip():
            errors.append(f"{prefix}.title must be a non-empty string")
        body = finding.get("body")
        if not isinstance(body, str) or not body.strip():
            errors.append(f"{prefix}.body must be a non-empty string")
        if (
            finding.get("classification") not in VALID_CLASSIFICATIONS
            and finding.get("priority") not in VALID_PRIORITIES
        ):
            errors.append(f"{prefix}.classification/priority is invalid")
        confidence = finding.get("confidence_score")
        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            errors.append(f"{prefix}.confidence_score must be between 0 and 1")
        location = finding.get("code_location")
        if not isinstance(location, dict):
            errors.append(f"{prefix}.code_location must be an object")
            continue
        path = location.get("absolute_file_path")
        if not isinstance(path, str) or not path.strip():
            errors.append(f"{prefix}.code_location.absolute_file_path is required")
        line_range = location.get("line_range")
        if not isinstance(line_range, dict):
            errors.append(f"{prefix}.code_location.line_range must be an object")
            continue
        start, end = line_range.get("start"), line_range.get("end")
        valid_start = (
            isinstance(start, int) and not isinstance(start, bool) and start > 0
        )
        valid_end = isinstance(end, int) and not isinstance(end, bool) and end > 0
        reversed_range = valid_start and valid_end and end < start
        if not valid_start or not valid_end or reversed_range:
            errors.append(f"{prefix}.code_location.line_range is invalid")
    if review.get("overall_correctness") not in VALID_CORRECTNESS:
        errors.append("overall_correctness is invalid")
    explanation = review.get("overall_explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        errors.append("overall_explanation must be a non-empty string")
    confidence = review.get("overall_confidence_score")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= confidence <= 1
    ):
        errors.append("overall_confidence_score must be between 0 and 1")
    return errors


def repair_json_text(text: str) -> tuple[str, Counter[str]]:
    """Repair common string-escaping mistakes in model-written JSON."""

    output: list[str] = []
    fixes: Counter[str] = Counter()
    stack: list[str] = []
    in_string = False
    key_position = False
    last_significant = ""
    index = 0
    while index < len(text):
        char = text[index]
        if not in_string:
            if char == '"':
                in_string = True
                key_position = (
                    bool(stack) and stack[-1] == "{" and last_significant in "{,"
                )
            elif char in "{[":
                stack.append(char)
            elif char in "}]" and stack:
                stack.pop()
            if not char.isspace():
                last_significant = char
            output.append(char)
            index += 1
            continue

        if char == "\\":
            following = text[index + 1] if index + 1 < len(text) else ""
            valid = following in _VALID_ESCAPES and (
                following != "u"
                or bool(re.match(r"[0-9a-fA-F]{4}", text[index + 2 : index + 6]))
            )
            if valid:
                output.extend((char, following))
                index += 2
            else:
                output.append("\\\\")
                fixes["bad_escape"] += 1
                index += 1
            continue

        if char == '"':
            lookahead = index + 1
            while lookahead < len(text) and text[lookahead].isspace():
                lookahead += 1
            following = text[lookahead] if lookahead < len(text) else ""
            closing = (
                following == ":"
                if key_position
                else lookahead >= len(text) or following in ",}]"
            )
            if closing:
                in_string = False
                output.append(char)
                last_significant = char
            elif (
                not key_position
                and following == '"'
                and "\n" in text[index + 1 : lookahead]
            ):
                in_string = False
                output.append('",')
                last_significant = ","
                fixes["missing_comma"] += 1
            else:
                output.append('\\"')
                fixes["unescaped_quote"] += 1
            index += 1
            continue

        if ord(char) < 0x20:
            output.append(_CONTROL_ESCAPE.get(char, f"\\u{ord(char):04x}"))
            fixes["control_char"] += 1
            index += 1
            continue

        output.append(char)
        index += 1
    return "".join(output), fixes


def loads_tolerant(text: str) -> tuple[Any | None, Counter[str]]:
    try:
        return json.loads(text), Counter()
    except json.JSONDecodeError:
        repaired, fixes = repair_json_text(text)
        try:
            return json.loads(repaired), fixes
        except json.JSONDecodeError:
            return None, fixes


def _normalize_location(
    location: Any, stats: MutableMapping[str, int]
) -> dict[str, Any] | None:
    if isinstance(location, str):
        match = _LOCATION_TEXT.match(location)
        if not match:
            stats["location_string_unparsed"] += 1
            return None
        normalized: dict[str, Any] = {
            "absolute_file_path": match.group("path"),
            "_raw_location": location[:300],
        }
        if match.group("start"):
            start = int(match.group("start"))
            normalized["line_range"] = {
                "start": start,
                "end": int(match.group("end")) if match.group("end") else start,
            }
        stats["location_string_parsed"] += 1
        return normalized
    if not isinstance(location, dict):
        stats["location_missing"] += 1
        return None

    path: str | None = None
    for key in ("absolute_file_path", "file", "file_path", "path", "filename"):
        value = location.get(key)
        if isinstance(value, str) and value.strip():
            path = value.strip()
            if key != "absolute_file_path":
                stats[f"path_alias:{key}"] += 1
            break
    if path is None:
        stats["location_path_missing"] += 1
        return None
    normalized = {"absolute_file_path": path}

    start: Any = None
    end: Any = None
    line_range = location.get("line_range")
    if isinstance(line_range, dict) and line_range.get("start") is not None:
        start, end = line_range.get("start"), line_range.get("end")
    elif isinstance(line_range, (list, tuple)) and line_range:
        start, end = line_range[0], line_range[-1]
        stats["line_alias:line_range_list"] += 1
    else:
        for key in ("lines", "line", "line_numbers"):
            value = location.get(key)
            if isinstance(value, (list, tuple)):
                numbers = [item for item in value if isinstance(item, int)]
                if numbers:
                    start, end = min(numbers), max(numbers)
                    normalized["_raw_lines"] = numbers
                    stats[f"line_alias:{key}_list"] += 1
                    break
            elif isinstance(value, int) and not isinstance(value, bool):
                start = end = value
                stats[f"line_alias:{key}_int"] += 1
                break
    if start is None:
        stats["location_line_missing"] += 1
        return normalized
    normalized["line_range"] = {
        "start": start,
        "end": end if end is not None else start,
    }
    return normalized


def _normalize_finding(
    finding: Any, stats: MutableMapping[str, int]
) -> Any:
    if not isinstance(finding, dict):
        stats["finding_not_object"] += 1
        return finding
    normalized = dict(finding)

    priority = normalized.get("priority")
    if isinstance(priority, str) and priority.strip().upper() in VALID_PRIORITIES:
        if priority != priority.strip().upper():
            normalized["_raw_priority"] = priority
            stats["priority_normalized_case"] += 1
        normalized["priority"] = priority.strip().upper()
    else:
        match = _TITLE_PRIORITY.match(str(normalized.get("title") or ""))
        if match:
            if priority is not None:
                normalized["_raw_priority"] = priority
            normalized["priority"] = match.group(1).upper()
            stats["priority_from_title"] += 1
        elif priority is not None:
            normalized["_raw_priority"] = priority
            normalized["priority"] = None
            stats["priority_invalid"] += 1

    classification = normalized.get("classification")
    if classification not in VALID_CLASSIFICATIONS:
        severity = normalized.get("severity")
        title = str(normalized.get("title") or "").lower()
        if severity in VALID_CLASSIFICATIONS:
            normalized["classification"] = severity
            stats["classification_from_severity"] += 1
        elif "[must_fix]" in title:
            normalized["classification"] = "must_fix"
            stats["classification_from_title"] += 1
        elif "[nice_to_fix]" in title:
            normalized["classification"] = "nice_to_fix"
            stats["classification_from_title"] += 1
        elif normalized.get("priority") in VALID_PRIORITIES:
            if classification is not None:
                normalized["_raw_classification"] = classification
            normalized["classification"] = PRIORITY_TO_CLASSIFICATION[
                normalized["priority"]
            ]
            stats["classification_from_priority"] += 1
        else:
            normalized["_raw_classification"] = classification
            normalized["classification"] = None
            stats["classification_invalid"] += 1

    if not isinstance(normalized.get("body"), str) or not normalized["body"].strip():
        for key in (
            "description",
            "explanation",
            "details",
            "rationale",
            "message",
            "impact",
        ):
            value = normalized.get(key)
            if isinstance(value, str) and value.strip():
                normalized["body"] = value
                normalized["_body_from"] = key
                stats[f"body_alias:{key}"] += 1
                break

    location: Any = normalized.get("code_location")
    if location is None:
        for key in ("location", "file", "file_path", "path", "filename"):
            value = normalized.get(key)
            if isinstance(value, (str, dict)) and value:
                location = value
                stats[f"location_alias:{key}"] += 1
                break
        if isinstance(location, str) and isinstance(normalized.get("line"), int):
            if ":" not in location:
                location = f"{location}:{normalized['line']}"
    canonical_location = _normalize_location(location, stats)
    if canonical_location is not None:
        normalized["code_location"] = canonical_location
    return normalized


def normalize_review(review: Any, stats: MutableMapping[str, int] | None = None) -> Any:
    """Normalize one review while preserving non-canonical source fields."""

    stat: MutableMapping[str, int] = stats if stats is not None else Counter()
    if not isinstance(review, dict):
        stat["review_not_object"] += 1
        return review
    normalized = dict(review)
    findings = normalized.get("findings")
    if isinstance(findings, list):
        normalized["findings"] = [
            _normalize_finding(finding, stat) for finding in findings
        ]
    else:
        # Preserve malformed or missing findings for schema validation. Turning
        # them into [] would fabricate a valid clean review from invalid output.
        stat["findings_missing"] += 1

    correctness: Any = normalized.get("overall_correctness")
    if isinstance(correctness, dict):
        nested = correctness.get("verdict") or correctness.get("overall_correctness")
        if nested in VALID_CORRECTNESS:
            normalized["overall_correctness_raw"] = correctness
            normalized["overall_correctness"] = nested
            stat["correctness_from_object"] += 1
            return normalized
    if correctness not in VALID_CORRECTNESS:
        normalized["overall_correctness_raw"] = correctness
        normalized["overall_correctness"] = None
        stat["correctness_invalid"] += 1
    return normalized


def load_review(path: Path) -> tuple[Any | None, dict[str, Any]]:
    """Load, repair, and normalize a review with audit diagnostics."""

    diagnostics: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "repaired": False,
        "repair_fixes": {},
        "normalization": {},
        "schema_errors": [],
    }
    if not path.is_file():
        return None, diagnostics
    try:
        text = path.read_text(errors="replace")
    except OSError as exc:
        diagnostics["error"] = str(exc)
        return None, diagnostics
    parsed, fixes = loads_tolerant(text)
    diagnostics["repaired"] = bool(fixes and parsed is not None)
    diagnostics["repair_fixes"] = dict(fixes)
    if parsed is None:
        diagnostics["error"] = "unparseable_json"
        return None, diagnostics
    diagnostics["empty_object"] = isinstance(parsed, dict) and not parsed
    stats: Counter[str] = Counter()
    normalized = normalize_review(parsed, stats)
    diagnostics["normalization"] = dict(stats)
    diagnostics["schema_errors"] = review_schema_errors(normalized)
    diagnostics["valid_schema"] = not diagnostics["schema_errors"]
    return normalized, diagnostics


def review_to_candidates(review: Any) -> list[dict[str, Any]]:
    """Convert canonical findings to Martian's one-issue-per-candidate schema."""

    if not isinstance(review, dict):
        return []
    findings = review.get("findings")
    if not isinstance(findings, list):
        return []
    candidates: list[dict[str, Any]] = []
    for finding in findings:
        if not isinstance(finding, dict):
            continue
        title = finding.get("title") if isinstance(finding.get("title"), str) else ""
        body = finding.get("body") if isinstance(finding.get("body"), str) else ""
        text = f"{title}\n{body}" if title and body else title or body
        if not text.strip():
            continue
        location = finding.get("code_location")
        path = line = None
        if isinstance(location, dict):
            path = location.get("absolute_file_path")
            line_range = location.get("line_range")
            if isinstance(line_range, dict):
                line = line_range.get("start")
        candidates.append(
            {
                "text": text,
                "path": path,
                "line": line,
                "source": "agent",
                "classification": finding.get("classification"),
                "priority": finding.get("priority"),
                "confidence": finding.get("confidence_score"),
            }
        )
    return candidates


__all__ = [
    "PRIORITY_TO_CLASSIFICATION",
    "VALID_CLASSIFICATIONS",
    "VALID_CORRECTNESS",
    "VALID_PRIORITIES",
    "load_review",
    "loads_tolerant",
    "normalize_review",
    "repair_json_text",
    "review_schema_errors",
    "review_to_candidates",
]
