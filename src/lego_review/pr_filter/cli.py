"""CLI for the no-LLM PR Episode instance filter."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from lego_review.pr_filter.gate import (
    FILTER_POLICY_VERSION,
    SUPPORTED_FILTER_POLICY_VERSIONS,
    FilterPolicy,
)
from lego_review.pr_filter.runner import FilterRunError, run_filter, verify_output


def _positive(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lego-review-pr-filter",
        description=(
            "Filter mined PRs for active defect discussion or exact-head clean "
            "candidacy before PR Episode construction. No LLM is used."
        ),
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run",
        help="stream all input rows into a create-only filter artifact",
        allow_abbrev=False,
    )
    run.add_argument(
        "--input",
        action="append",
        type=Path,
        required=True,
        help=(
            "input JSONL file or directory; repeat as needed. Directories are "
            "expanded to mined_prs.jsonl files in sorted order"
        ),
    )
    run.add_argument("--output", type=Path, required=True)
    run.add_argument(
        "--policy-version",
        choices=sorted(SUPPORTED_FILTER_POLICY_VERSIONS),
        default=FILTER_POLICY_VERSION,
        help=(
            "frozen filter policy to run; production campaigns should pass "
            "this explicitly"
        ),
    )
    run.add_argument(
        "--fail-on-invalid",
        action="store_true",
        help="abort publication instead of quarantining malformed source rows",
    )
    run.add_argument(
        "--progress-every",
        type=_positive,
        default=10_000,
        help="print a progress line after this many input rows (default: 10000)",
    )

    verify = subparsers.add_parser(
        "verify",
        help="replay the manifest, policy, file hashes, and row counts",
        allow_abbrev=False,
    )
    verify.add_argument("--output", type=Path, required=True)
    return parser


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            manifest = run_filter(
                inputs=args.input,
                output=args.output,
                policy=FilterPolicy(policy_version=args.policy_version),
                fail_on_invalid=args.fail_on_invalid,
                progress_every=args.progress_every,
            )
            _print(
                {
                    "output": str(args.output.resolve()),
                    "policy_version": manifest["policy_version"],
                    "counts": manifest["counts"],
                    "quality_routes": manifest["quality_routes"],
                    "estimated_agent_requests": manifest["estimated_agent_requests"],
                }
            )
            return 0
        manifest = verify_output(args.output)
        _print(
            {
                "verified": True,
                "output": str(args.output.resolve()),
                "policy_version": manifest["policy_version"],
                "counts": manifest["counts"],
            }
        )
        return 0
    except FilterRunError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
