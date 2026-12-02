#!/usr/bin/env python3
"""Convert LegoReview-Bench findings into the shared scoring format.

Each task row supplies its PR identity and reference findings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

# Martian's severity vocabulary, which the report tables group on. benchmark100
# uses P0-P3. The mapping is one-to-one
# and reversible; the raw priority is also kept, on the entry rather than inside
# golden_comments, so nothing about a defect is lost by passing through here.
PRIORITY_TO_SEVERITY = {
    "P0": "Critical",
    "P1": "High",
    "P2": "Medium",
    "P3": "Low",
}


def _text(value: Any) -> str:
    return ("" if value is None else str(value)).strip()


def _render_claim(defect: Mapping[str, Any]) -> str:
    """The headline alone: what Martian's `comment` field is closest to in kind."""
    return _text(defect.get("claim"))


def _render_claim_category(defect: Mapping[str, Any]) -> str:
    """Headline plus the one-sentence mechanism. Closest in LENGTH to Martian."""
    claim = _text(defect.get("claim"))
    category = _text(defect.get("category"))
    return f"{claim}\n\n{category}".strip() if category else claim


def _render_full(defect: Mapping[str, Any]) -> str:
    """Headline plus the behavioural triple, with each part labelled.

    `causal_reasoning` is deliberately left out even here. It argues from the
    baseline about why the change introduces the defect, which is annotation
    provenance rather than a description of the defect, and including it pushes
    the median to 772 characters -- four times Martian's.
    """
    parts = [_text(defect.get("claim"))]
    for label, field in (
        ("Trigger", "trigger"),
        ("Expected", "expected_behavior"),
        ("Consequence", "consequence"),
    ):
        value = _text(defect.get(field))
        if value:
            parts.append(f"{label}: {value}")
    return "\n\n".join(p for p in parts if p)


RENDERINGS: dict[str, Callable[[Mapping[str, Any]], str]] = {
    "claim": _render_claim,
    "claim_category": _render_claim_category,
    "full": _render_full,
}

SELECTIONS: dict[str, Callable[[Mapping[str, Any]], bool]] = {
    "all": lambda defect: True,
    "substantive": lambda defect: bool(defect.get("substantive")),
}


def build(
    dataset: Path,
    rendering: str,
    selection: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (golden file contents, summary) for one rendering/selection pair."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    with pq.ParquetFile(dataset / "data/test.parquet") as split:
        rows = split.read(columns=[
            "instance_id", "pr_url", "repo", "defects", "review_language",
            "exhaustive_defect_recall_claimed",
        ]).to_pylist()
    render = RENDERINGS[rendering]
    keep = SELECTIONS[selection]

    benchmark: dict[str, Any] = {}
    lengths: list[int] = []
    dropped_empty = 0
    for row in rows:
        instance_id = row["instance_id"]
        comments = []
        defects = []
        for defect in row["defects"]:
            if not keep(defect):
                continue
            text = render(defect)
            if not text:
                # A rendering that produces nothing would be judged as an empty
                # golden and match everything. Never emit one; count it instead.
                dropped_empty += 1
                continue
            lengths.append(len(text))
            comments.append(
                {
                    "comment": text,
                    "severity": PRIORITY_TO_SEVERITY.get(
                        _text(defect.get("priority")), "Medium"
                    ),
                }
            )
            # Parallel to golden_comments by index, kept OUTSIDE it so the
            # golden_comments shape stays byte-identical to Martian's -- the
            # scorer fingerprints those dicts and an extra key would make every
            # resume look like a changed input.
            defect_metadata = {
                "id": defect.get("id"),
                "priority": _text(defect.get("priority")),
                "substantive": bool(defect.get("substantive")),
            }
            for key in ("scope", "difficulty"):
                if key in defect:
                    defect_metadata[key] = _text(defect.get(key))
            defects.append(defect_metadata)
        benchmark[str(row["pr_url"])] = {
            "pr_title": None,  # The scorer matches findings, not PR titles.
            "original_url": str(row["pr_url"]),
            "source_repo": str(row["repo"]),
            "golden_comments": comments,
            "golden_source_file": None,
            "az_comment": None,
            "reviews": [],
            # benchmark100-specific provenance. Martian entries do not have
            # these keys and the scorer ignores unknown ones.
            "instance_id": instance_id,
            "benchmark": "LegoReview-Bench",
            "rendering": rendering,
            "selection": selection,
            "golden_defects": defects,
            "review_language": _text(row.get("review_language")),
        }
        if row.get("exhaustive_defect_recall_claimed") is not None:
            benchmark[str(row["pr_url"])]["exhaustive_defect_recall_claimed"] = bool(
                row["exhaustive_defect_recall_claimed"]
            )

    lengths.sort()
    n = len(lengths)
    summary = {
        "rendering": rendering,
        "selection": selection,
        "n_instances": len(benchmark),
        "n_goldens": n,
        "dropped_empty": dropped_empty,
        "chars": {
            "p10": lengths[int(n * 0.10)] if n else 0,
            "median": lengths[n // 2] if n else 0,
            "p90": lengths[int(n * 0.90)] if n else 0,
            "max": lengths[-1] if n else 0,
        },
    }
    return benchmark, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--rendering",
        action="append",
        choices=sorted(RENDERINGS),
        help="repeatable; default is every rendering",
    )
    parser.add_argument(
        "--selection",
        action="append",
        choices=sorted(SELECTIONS),
        help="repeatable; default is every selection",
    )
    parser.add_argument(
        "--instances",
        type=Path,
        help="optional file of instance ids, one per line, to restrict output",
    )
    args = parser.parse_args(argv)

    keep_ids = None
    if args.instances:
        keep_ids = {
            line.strip()
            for line in args.instances.read_text().splitlines()
            if line.strip()
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for rendering in args.rendering or sorted(RENDERINGS):
        for selection in args.selection or sorted(SELECTIONS):
            benchmark, summary = build(args.dataset, rendering, selection)
            if keep_ids is not None:
                benchmark = {
                    url: entry
                    for url, entry in benchmark.items()
                    if entry["instance_id"] in keep_ids
                }
                summary["n_instances"] = len(benchmark)
                summary["n_goldens"] = sum(
                    len(e["golden_comments"]) for e in benchmark.values()
                )
            path = args.out_dir / f"benchmark_data_{rendering}_{selection}.json"
            path.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2) + "\n")
            summary["path"] = str(path)
            summaries.append(summary)
            print(
                f"{rendering:<15} {selection:<12} "
                f"{summary['n_instances']:3d} instances  "
                f"{summary['n_goldens']:4d} goldens  "
                f"median {summary['chars']['median']:5d} chars  -> {path.name}",
                file=sys.stderr,
            )
    (args.out_dir / "golden_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
