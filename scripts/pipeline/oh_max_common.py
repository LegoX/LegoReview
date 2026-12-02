"""Shared task identities and indexes for trajectory conversion."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator


def gt_key(repo: str, pr_number: Any) -> str:
    return f"{str(repo).replace('/', '__')}__{pr_number}"


def instance_key_from_record(r: dict[str, Any]) -> str | None:
    if r.get("instance_id"):
        return str(r["instance_id"])
    if r.get("repo") is not None and r.get("pr_number") is not None:
        return gt_key(r["repo"], r["pr_number"])
    if r.get("task_name"):
        return str(r["task_name"])
    return None


def bind_export_identity(
    record: dict[str, Any], index_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve code-review identities; never export a benchmark fallback route.

    Conflicting real routes require checking the original task snapshot, rather
    than guessing which catalog is newer. A short task name is only recoverable
    through its explicit index entry.
    """
    out = dict(record)
    entry = index_entry or {}
    iid = str(entry.get("instance_id") or out.get("instance_id") or "")
    try:
        owner, rest = iid.split("__", 1)
        repo_name, number = rest.rsplit("__", 1)
        pr_number = int(number)
        if not owner or not repo_name or pr_number <= 0:
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            f"Unresolved code-review instance {iid!r}; supply the campaign's "
            "OH_TASK_INDEX_FILES"
        ) from exc
    route, indexed_route = out.get("task_type"), entry.get("task_type")
    if (indexed_route and route in {"defect", "clean", "unlabeled"}
            and route != indexed_route):
        raise ValueError(f"Conflicting task routes for {iid}: {route}/{indexed_route}")
    route = indexed_route or route
    if route not in {"defect", "clean", "unlabeled"}:
        raise ValueError(f"Unresolved code-review task_type for {iid}: {route!r}")
    canonical = {"instance_id": iid, "repo": owner + "/" + repo_name,
                 "pr_number": pr_number, "task_type": route}
    for key in ("repo", "pr_number"):
        if out.get(key) is not None and str(out[key]) != str(canonical[key]):
            raise ValueError(f"Conflicting {key} for {iid}: {out[key]!r}")
    old_id = str(out.get("instance_id") or "")
    if old_id and old_id != iid and old_id != entry.get("task_name"):
        raise ValueError(f"Conflicting instance ids: {old_id}/{iid}")
    out.update(canonical)
    return out


def load_task_index() -> dict[str, dict[str, Any]]:
    """task_name / instance_id → {task_dir, instance_id, task_type, pool}."""
    idx: dict[str, dict[str, Any]] = {}
    explicit = os.environ.get("OH_TASK_INDEX_FILES")
    if not explicit:
        raise ValueError(
            "Set OH_TASK_INDEX_FILES to the task index"
        )
    paths = [Path(p) for p in explicit.split(os.pathsep)]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing explicit task index: {path}")
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rec = {
                    "task_dir": r.get("task_dir"),
                    "instance_id": (r.get("instance_id") or r.get("task_name")
                                    or r.get("task_id")),
                    "task_name": (r.get("task_name") or r.get("instance_id")
                                  or r.get("task_id")),
                    "task_type": r.get("task_type"),
                    "pool": r.get("pool"),
                }
                for key in (rec["task_name"], rec["instance_id"], r.get("task_id")):
                    if key and str(key) in idx and idx[str(key)] != rec:
                        raise ValueError(f"Conflicting task index entry: {key}")
                    if key and str(key) not in idx:
                        idx[str(key)] = rec
    return idx


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(
    path: Path, rows: Iterator[dict[str, Any]] | list[dict[str, Any]],
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_metadata_json(task_dir: Path | None) -> dict[str, Any] | None:
    if not task_dir:
        return None
    p = Path(task_dir) / "metadata.json"
    if not p.is_file():
        return None
    try:
        rec = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return rec if isinstance(rec, dict) else None
