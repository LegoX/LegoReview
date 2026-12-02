"""Shared task manifest, hashing, and container host configuration helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

_COMPOSE_ANCHOR = "    working_dir: /workspace\n"


def _with_extra_hosts(compose: str, pins: list[str]) -> str:
    """Add hostname mappings to the classifier service."""

    if not pins:
        return compose
    if _COMPOSE_ANCHOR not in compose:
        raise SystemExit("compose template has no `working_dir: /workspace` line "
                         "to anchor extra_hosts on")
    for pin in pins:
        if ":" not in pin:
            raise SystemExit(f"--extra-host wants HOST:IP, not {pin!r}")
    block = _COMPOSE_ANCHOR + "    extra_hosts:\n" + "".join(
        f'      - "{pin}"\n' for pin in pins)
    return compose.replace(_COMPOSE_ANCHOR, block, 1)


def _corpus_route(corpus: Path) -> str:
    """Read the classifier route from its corpus manifest."""

    return str(json.loads((corpus / "manifest.json").read_text())["route"])


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
