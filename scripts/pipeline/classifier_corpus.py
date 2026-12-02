"""Streaming corpus selection and deterministic sharding for classifier tasks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

SHARDS = 128


def _shard(slug: str) -> str:
    return f"{int(hashlib.sha1(slug.encode()).hexdigest(), 16) % SHARDS:03d}"


ROUTE_SETS = {
    "defect": {"active_defect"},
    "clean": {"clean_quorum", "both"},
}


def route_keys(decisions: Path,
               routes: set[str]) -> dict[tuple[str, int], dict[str, Any]]:
    """Select PRs by route and shard classifier inputs."""

    keep: dict[tuple[str, int], dict[str, Any]] = {}
    with decisions.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            quality = row.get("quality") or {}
            if quality.get("status") != "accepted":
                continue
            route = str(quality.get("route") or "")
            if route in routes:
                keep[(str(row.get("repo")), int(row.get("pr_number")))] = {
                    "source_route": route,
                    "exact_head_approver_count":
                        quality.get("exact_head_approver_count"),
                    "latest_exact_head_objector_count":
                        quality.get("latest_exact_head_objector_count"),
                }
    return keep


def iter_pool(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield hashlib.sha256(line.encode()).hexdigest(), json.loads(line)
