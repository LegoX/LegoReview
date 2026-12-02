#!/usr/bin/env python3
"""Check completed job logs against the release OpenHands runtime."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

TOOLS_PREFIX = "Included SDK default tools:"
# Same string as config_contract.CANONICAL_ROLLOUT_RUNTIME_IMAGE; repeated so
# this script stays importable without the config package.
ROLLOUT_RUNTIME_IMAGE = "jierun/c-oh-sdk-1.33.0:v0.1"
GUARD_MARKERS = (
    "Required output validated:",
    "Required output guard rejected finish",
    "Required output validation failed:",
)


def _trial_dirs(job_dir: Path) -> list[Path]:
    return sorted(
        path.parent.parent
        for path in job_dir.glob("*/agent/openhands_sdk.txt")
        if path.is_file()
    )


def _included_default_tools_line(text: str) -> str | None:
    for line in text.splitlines():
        if TOOLS_PREFIX in line:
            return line.strip()
    return None


def _rollout_image_mode(job_dir: Path) -> bool:
    """Read the release runtime identity from the job manifest."""
    manifest = job_dir / "run_manifest.json"
    try:
        data = json.loads(manifest.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        data.get("runtime_image") == ROLLOUT_RUNTIME_IMAGE
        and data.get("required_output") is None
    )


def inspect_trial(trial_dir: Path) -> dict[str, Any]:
    log_path = trial_dir / "agent" / "openhands_sdk.txt"
    text = log_path.read_text(errors="replace")
    tools_line = _included_default_tools_line(text)
    guard_alive = any(marker in text for marker in GUARD_MARKERS)
    return {
        "trial": trial_dir.name,
        "log": str(log_path),
        "guard_alive": guard_alive,
        "tools_line": tools_line,
    }


def verify_openhands_job(job_dir: str | Path) -> dict[str, Any]:
    """Return a structured contract report for one Harbor job directory."""

    root = Path(job_dir).expanduser().resolve()
    rollout_mode = _rollout_image_mode(root)
    trials = [inspect_trial(path) for path in _trial_dirs(root)]
    stray_lines = [
        item["trial"] for item in trials if item["tools_line"] or item["guard_alive"]
    ]
    errors: list[str] = []
    if not root.is_dir():
        errors.append(f"job directory does not exist: {root}")
    elif not trials:
        errors.append(f"no openhands_sdk.txt logs under {root}")
    elif not rollout_mode:
        errors.append("job manifest does not describe the release OpenHands runtime")
    elif stray_lines:
        errors.append(
            "release runtime logs contain unsupported tool/guard lines: "
            + ", ".join(stray_lines)
        )
    return {
        "ok": not errors,
        "job_dir": str(root),
        "mode": "rollout-image",
        "n_trials": len(trials),
        "n_guard_alive": sum(item["guard_alive"] for item in trials),
        "errors": errors,
        "trials": trials,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = verify_openhands_job(args.job_dir)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"[verify] job={report['job_dir']} trials={report['n_trials']} "
            f"guard={report['n_guard_alive']} "
            f"ok={int(report['ok'])}"
        )
        for error in report["errors"]:
            print(f"[verify] {error}", file=sys.stderr)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
