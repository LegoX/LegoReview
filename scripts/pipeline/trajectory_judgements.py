"""Select judgments bound to the current scoring run, preserving its journal."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SELECTION_SCHEMA = "trajectory_judgement_selection"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def trial_identity(row: dict) -> str:
    """Identify the reviewed report, code snapshot, and reference bundle."""
    payload = {name: row.get(name) for name in (
        "instance_id", "task_type", "base_commit", "review_commit",
        "source_row_sha256", "task_manifest_sha256", "reference_bundle_sha256",
        "crafter_ok",
    )}
    for name in ("review", "messages", "tools"):
        value = row.get(name)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        payload[name] = value
    return digest(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode())


def require_matching_trial(gate: dict, judgement: dict) -> None:
    if gate.get("instance_id") != judgement["slug"]:
        raise ValueError(f"Gate/judgement instance mismatch: {judgement['trial_id']}")
    identity = judgement.get("trial_sha256")
    if not identity or gate.get("trial_sha256") != identity:
        raise ValueError(f"Gate/judgement input mismatch: {judgement['trial_id']}")


def request_identity(input_sha256: str, model: str, api_base: str,
                     max_tokens: int) -> str:
    """Bind the actual request settings without persisting credentials or URLs."""
    request = {
        "input_sha256": input_sha256, "model": model,
        "endpoint_sha256": digest(api_base.rstrip("/").encode()),
        "max_tokens": max_tokens, "temperature": 0.0,
    }
    return digest(json.dumps(request, sort_keys=True).encode())


def selection_path(path: Path) -> Path:
    return path.with_name(path.name + ".selection.json")


def write_selection(path: Path, requests: dict[str, str], *, complete: bool) -> None:
    payload = {
        "schema_version": SELECTION_SCHEMA,
        "status": "complete" if complete else "running",
        "requests": requests,
        "journal_sha256": digest(path.read_bytes()) if complete else None,
    }
    target = selection_path(path)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def select_outcomes(rows: list[dict], requests: dict[str, str]) -> dict[str, dict]:
    selected = {}
    for row in rows:
        tid = row["trial_id"]
        if tid in requests and row.get("request_sha256") == requests[tid]:
            selected[tid] = row
    if set(selected) != set(requests):
        raise ValueError("Missing selected judgement outcomes")
    return selected


def load_current_judgements(path: Path) -> dict[str, dict]:
    """Read outcomes selected by a complete scoring run."""
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    receipt = selection_path(path)
    selected: dict[str, dict] = {}
    if receipt.is_file():
        manifest = json.loads(receipt.read_text(encoding="utf-8"))
        if (manifest.get("schema_version") != SELECTION_SCHEMA
                or manifest.get("status") != "complete"):
            raise ValueError(f"Judgement selection is incomplete: {receipt}")
        if manifest.get("journal_sha256") != digest(data):
            raise ValueError(f"Judgement journal changed after selection: {path}")
        run_path = path.parent / "manifest.json"
        if not run_path.is_file():
            raise ValueError(f"Missing judgement run manifest: {run_path}")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if (run.get("schema_version") != "trajectory_judge"
                or run.get("judgement_selection_sha256")
                != digest(receipt.read_bytes())):
            raise ValueError(
                f"Judgement selection differs from run manifest: {receipt}")
        selected = select_outcomes(rows, manifest["requests"])
        if len(selected) != run.get("trials"):
            raise ValueError(f"Judgement population differs from run manifest: {path}")
        return selected

    raise ValueError(f"Missing judgement selection receipt: {receipt}")
