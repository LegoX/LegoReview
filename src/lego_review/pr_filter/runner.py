"""Streaming, create-only materialization for the PR instance filter."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import sys
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from lego_review.pr_filter.gate import (
    SUPPORTED_FILTER_POLICY_VERSIONS,
    FilterInputError,
    FilterPolicy,
    canonical_json_bytes,
    canonical_sha256,
    evaluate_pr,
)

MANIFEST_SCHEMA_VERSION = "pr_episode_instance_filter_manifest"
INVALID_SCHEMA_VERSION = "pr_episode_instance_filter_invalid"
DUPLICATE_SCHEMA_VERSION = "pr_episode_instance_filter_duplicate"

OUTPUT_FILES = (
    "accepted.jsonl",
    "episode_input.jsonl",
    "decisions.jsonl",
    "rejected.jsonl",
    "refetch_required.jsonl",
    "invalid.jsonl",
    "duplicates.jsonl",
)


class FilterRunError(RuntimeError):
    """The full filter run cannot be published safely."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _line_count(path: Path) -> int:
    count = 0
    with path.open("rb") as handle:
        for _line in handle:
            count += 1
    return count


def _file_sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def expand_inputs(values: Sequence[Path | str]) -> tuple[Path, ...]:
    """Resolve input files in a deterministic order.

    A directory contributes only files named ``mined_prs.jsonl`` below it.
    Other JSONL schemas must be passed as explicit file paths.  There is no
    sampling, per-language cap, or ratio control.
    """

    if not values:
        raise FilterRunError("at least one --input path is required")
    resolved: set[Path] = set()
    for raw in values:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            candidates = sorted(
                item.resolve() for item in path.rglob("mined_prs.jsonl")
            )
            if not candidates:
                raise FilterRunError(
                    f"input directory has no mined_prs.jsonl files: {path}"
                )
        elif path.is_file():
            candidates = [path]
        else:
            raise FilterRunError(f"input path does not exist: {path}")
        for candidate in candidates:
            if candidate in resolved:
                raise FilterRunError(
                    f"input file was selected more than once: {candidate}"
                )
            resolved.add(candidate)
    return tuple(sorted(resolved, key=str))


def _language(path: Path, pr: Mapping[str, Any]) -> str:
    parent = path.parent.name.casefold()
    if parent in {
        "c",
        "cpp",
        "go",
        "java",
        "javascript",
        "python",
        "rust",
        "typescript",
    }:
        return parent
    values = pr.get("languages")
    if isinstance(values, list) and len(values) == 1 and values[0]:
        return str(values[0]).casefold()
    return ""


@dataclass
class _JsonlWriter:
    path: Path
    _handle: BinaryIO
    _digest: Any
    rows: int = 0
    size_bytes: int = 0

    @classmethod
    def open(cls, path: Path) -> _JsonlWriter:
        return cls(path=path, _handle=path.open("xb"), _digest=hashlib.sha256())

    def write(self, value: Any) -> None:
        raw = canonical_json_bytes(value) + b"\n"
        self._handle.write(raw)
        self._digest.update(raw)
        self.rows += 1
        self.size_bytes += len(raw)

    def close(self) -> None:
        if self._handle.closed:
            return
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()

    def receipt(self) -> dict[str, Any]:
        if not self._handle.closed:
            raise FilterRunError(f"writer is not closed: {self.path}")
        return {
            "path": self.path.name,
            "rows": self.rows,
            "size_bytes": self.size_bytes,
            "sha256": self._digest.hexdigest(),
        }


class _IdentityIndex:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.database = sqlite3.connect(path)
        self.database.execute(
            """
            CREATE TABLE identities (
                repo TEXT NOT NULL,
                pr_number INTEGER NOT NULL,
                source_sha256 TEXT NOT NULL,
                source_path TEXT NOT NULL,
                source_line INTEGER NOT NULL,
                PRIMARY KEY (repo, pr_number)
            ) WITHOUT ROWID
            """
        )

    def add(
        self,
        *,
        repo: str,
        pr_number: int,
        source_sha256: str,
        source_path: str,
        source_line: int,
    ) -> tuple[str, str, int] | None:
        try:
            self.database.execute(
                "INSERT INTO identities VALUES (?, ?, ?, ?, ?)",
                (repo, pr_number, source_sha256, source_path, source_line),
            )
        except sqlite3.IntegrityError:
            row = self.database.execute(
                """
                SELECT source_sha256, source_path, source_line
                FROM identities WHERE repo = ? AND pr_number = ?
                """,
                (repo, pr_number),
            ).fetchone()
            if row is None:  # pragma: no cover - SQLite invariant
                raise FilterRunError("identity index lost a conflicting row") from None
            return str(row[0]), str(row[1]), int(row[2])
        return None

    def close(self) -> None:
        self.database.commit()
        self.database.close()


def _invalid_record(
    *,
    path: Path,
    line: int,
    raw_sha256: str,
    reason_code: str,
    detail: str,
) -> dict[str, Any]:
    return {
        "schema_version": INVALID_SCHEMA_VERSION,
        "source": {"path": str(path), "line": line, "raw_sha256": raw_sha256},
        "reason_code": reason_code,
        "detail": detail,
    }


def _output_manifest(writers: Mapping[str, _JsonlWriter]) -> dict[str, Any]:
    return {name: writers[name].receipt() for name in OUTPUT_FILES}


def _counter_dict(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items()))


def run_filter(
    *,
    inputs: Sequence[Path | str],
    output: Path | str,
    policy: FilterPolicy | None = None,
    fail_on_invalid: bool = False,
    progress_every: int = 10_000,
    progress: Callable[[str], None] | None = None,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """Filter every unique input row and atomically publish an output directory."""

    selected_policy = policy or FilterPolicy()
    frozen_policy = FilterPolicy(policy_version=selected_policy.policy_version)
    if selected_policy != frozen_policy:
        raise FilterRunError(
            "full runs only accept a supported frozen PR instance filter policy"
        )
    input_paths = expand_inputs(inputs)
    output_path = Path(output).expanduser().resolve()
    if output_path.exists():
        raise FilterRunError(f"output already exists (create-only): {output_path}")
    for input_path in input_paths:
        if output_path == input_path or output_path in input_path.parents:
            raise FilterRunError("output cannot replace or contain an input file")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.parent / f".{output_path.name}.tmp-{uuid.uuid4().hex}"
    staging.mkdir(mode=0o755)
    index_path = staging / ".identity-index.sqlite3"
    writers: dict[str, _JsonlWriter] = {}
    index: _IdentityIndex | None = None
    progress_fn = progress or (lambda message: print(message, file=sys.stderr))
    started = created_at or _utc_now()

    counts: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    readiness_reasons: Counter[str] = Counter()
    source_kinds: Counter[str] = Counter()
    source_actor_kinds: Counter[str] = Counter()
    response_signals: Counter[str] = Counter()
    input_languages: Counter[str] = Counter()
    accepted_languages: Counter[str] = Counter()
    ready_languages: Counter[str] = Counter()
    estimated_requests_before = 0
    estimated_requests_after_quality = 0
    estimated_requests_episode_ready = 0
    input_receipts: list[dict[str, Any]] = []

    try:
        writers = {name: _JsonlWriter.open(staging / name) for name in OUTPUT_FILES}
        index = _IdentityIndex(index_path)
        for path in input_paths:
            input_digest = hashlib.sha256()
            input_size = 0
            input_rows = 0
            with path.open("rb") as handle:
                for source_line, raw_line in enumerate(handle, 1):
                    input_digest.update(raw_line)
                    input_size += len(raw_line)
                    input_rows += 1
                    counts["input_rows"] += 1
                    raw_sha = hashlib.sha256(raw_line).hexdigest()
                    try:
                        text = raw_line.decode("utf-8")
                    except UnicodeDecodeError:
                        record = _invalid_record(
                            path=path,
                            line=source_line,
                            raw_sha256=raw_sha,
                            reason_code="invalid_utf8",
                            detail="row is not valid UTF-8",
                        )
                        writers["invalid.jsonl"].write(record)
                        counts["invalid_rows"] += 1
                        if fail_on_invalid:
                            raise FilterRunError(
                                f"invalid UTF-8 at {path}:{source_line}"
                            )
                        continue
                    try:
                        value = json.loads(text)
                    except json.JSONDecodeError as exc:
                        record = _invalid_record(
                            path=path,
                            line=source_line,
                            raw_sha256=raw_sha,
                            reason_code="invalid_json",
                            detail=f"JSON decode failed at column {exc.colno}",
                        )
                        writers["invalid.jsonl"].write(record)
                        counts["invalid_rows"] += 1
                        if fail_on_invalid:
                            raise FilterRunError(
                                f"invalid JSON at {path}:{source_line}"
                            ) from exc
                        continue
                    if not isinstance(value, Mapping):
                        record = _invalid_record(
                            path=path,
                            line=source_line,
                            raw_sha256=raw_sha,
                            reason_code="invalid_pr_object",
                            detail="row must be a JSON object",
                        )
                        writers["invalid.jsonl"].write(record)
                        counts["invalid_rows"] += 1
                        if fail_on_invalid:
                            raise FilterRunError(
                                f"non-object JSON at {path}:{source_line}"
                            )
                        continue
                    try:
                        decision = evaluate_pr(value, policy=selected_policy)
                    except FilterInputError as exc:
                        record = _invalid_record(
                            path=path,
                            line=source_line,
                            raw_sha256=raw_sha,
                            reason_code="invalid_pr_schema",
                            detail=str(exc),
                        )
                        writers["invalid.jsonl"].write(record)
                        counts["invalid_rows"] += 1
                        if fail_on_invalid:
                            raise FilterRunError(
                                f"invalid PR schema at {path}:{source_line}: {exc}"
                            ) from exc
                        continue

                    duplicate = index.add(
                        repo=decision.repo,
                        pr_number=decision.pr_number,
                        source_sha256=decision.source_sha256,
                        source_path=str(path),
                        source_line=source_line,
                    )
                    if duplicate is not None:
                        previous_sha, previous_path, previous_line = duplicate
                        if previous_sha != decision.source_sha256:
                            raise FilterRunError(
                                "conflicting duplicate PR identity: "
                                f"{decision.repo}#{decision.pr_number} at "
                                f"{previous_path}:{previous_line} and "
                                f"{path}:{source_line}"
                            )
                        writers["duplicates.jsonl"].write(
                            {
                                "schema_version": DUPLICATE_SCHEMA_VERSION,
                                "repo": decision.repo,
                                "pr_number": decision.pr_number,
                                "source_sha256": decision.source_sha256,
                                "reason_code": "duplicate_identity_same_content",
                                "first_source": {
                                    "path": previous_path,
                                    "line": previous_line,
                                },
                                "duplicate_source": {
                                    "path": str(path),
                                    "line": source_line,
                                },
                            }
                        )
                        counts["duplicate_rows"] += 1
                        continue

                    language = _language(path, value)
                    decision_payload = decision.as_dict(
                        source_path=str(path),
                        source_line=source_line,
                        language=language,
                    )
                    writers["decisions.jsonl"].write(decision_payload)
                    counts["unique_prs"] += 1
                    input_languages[language or "unknown"] += 1
                    routes[decision.quality_route] += 1
                    estimated_requests_before += decision.estimated_agent_requests
                    source_kinds.update(unit.kind for unit in decision.source_units)
                    source_actor_kinds.update(
                        unit.author_kind for unit in decision.source_units
                    )
                    response_signals.update(
                        {
                            signal
                            for unit in decision.source_units
                            for signal in unit.activity_signals
                        }
                    )
                    counts["has_qualifying_defect_source"] += bool(
                        decision.source_units
                    )
                    if selected_policy.uses_flexible_clean_admission:
                        counts["clean_candidate_admission"] += (
                            decision.clean_candidate_admission_satisfied
                        )
                        counts["clean_exact_head_eligible_at_1"] += (
                            decision.clean_exact_head_eligible_at_1
                        )
                        counts["clean_exact_head_eligible_at_2"] += (
                            decision.clean_exact_head_eligible_at_2
                        )
                    else:
                        counts["clean_quorum"] += decision.clean_quorum_satisfied
                    counts["supervisory_candidates"] += bool(
                        decision.source_units
                        or decision.clean_candidate_admission_satisfied
                    )
                    counts["active_defect"] += decision.defect_activity_satisfied
                    counts["activity_removed"] += decision.reason_codes == (
                        "inactive_single_source",
                    )
                    if decision.accepted:
                        writers["accepted.jsonl"].write(value)
                        counts["quality_accepted"] += 1
                        accepted_languages[language or "unknown"] += 1
                        estimated_requests_after_quality += (
                            decision.estimated_agent_requests
                        )
                        if decision.episode_ready:
                            writers["episode_input.jsonl"].write(value)
                            counts["episode_ready"] += 1
                            ready_languages[language or "unknown"] += 1
                            estimated_requests_episode_ready += (
                                decision.estimated_agent_requests
                            )
                        else:
                            writers["refetch_required.jsonl"].write(decision_payload)
                            counts["refetch_required"] += 1
                            readiness_reasons.update(decision.readiness_reasons)
                    else:
                        writers["rejected.jsonl"].write(decision_payload)
                        counts["quality_rejected"] += 1
                        rejection_reasons.update(decision.reason_codes)

                    if (
                        progress_every > 0
                        and counts["input_rows"] % progress_every == 0
                    ):
                        progress_fn(
                            "filtered "
                            f"{counts['input_rows']:,} rows; "
                            f"accepted={counts['quality_accepted']:,} "
                            f"ready={counts['episode_ready']:,} "
                            f"invalid={counts['invalid_rows']:,}"
                        )
            input_receipts.append(
                {
                    "path": str(path),
                    "rows": input_rows,
                    "size_bytes": input_size,
                    "sha256": input_digest.hexdigest(),
                }
            )

        index.close()
        index = None
        index_path.unlink()
        for writer in writers.values():
            writer.close()

        required_count_names = [
            "input_rows",
            "unique_prs",
            "invalid_rows",
            "duplicate_rows",
            "quality_accepted",
            "quality_rejected",
            "episode_ready",
            "refetch_required",
            "has_qualifying_defect_source",
            "supervisory_candidates",
            "active_defect",
            "activity_removed",
        ]
        if selected_policy.uses_flexible_clean_admission:
            required_count_names.extend(
                [
                    "clean_candidate_admission",
                    "clean_exact_head_eligible_at_1",
                    "clean_exact_head_eligible_at_2",
                ]
            )
        else:
            required_count_names.append("clean_quorum")
        for count_name in required_count_names:
            counts.setdefault(count_name, 0)
        if counts["quality_accepted"] != (
            counts["episode_ready"] + counts["refetch_required"]
        ):
            raise FilterRunError("accepted/readiness output counts do not partition")
        if counts["input_rows"] != (
            counts["unique_prs"] + counts["invalid_rows"] + counts["duplicate_rows"]
        ):
            raise FilterRunError("input rows are not exactly partitioned")
        if counts["unique_prs"] != (
            counts["quality_accepted"] + counts["quality_rejected"]
        ):
            raise FilterRunError("unique PRs are not exactly partitioned")

        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "policy_version": selected_policy.policy_version,
            "policy_sha256": selected_policy.sha256,
            "policy": selected_policy.as_dict(),
            "created_at": _timestamp(started),
            "completed_at": _timestamp(_utc_now()),
            "execution": {
                "uses_llm": False,
                "sampling": False,
                "ratio_control": False,
                "ordering": "resolved_input_path_then_source_line",
                "duplicate_policy": "deduplicate_identical_fail_on_conflict",
                "invalid_row_policy": (
                    "fail" if fail_on_invalid else "quarantine_and_continue"
                ),
                "publication": "create_only_atomic_directory",
            },
            "inputs": input_receipts,
            "outputs": _output_manifest(writers),
            "counts": dict(sorted(counts.items())),
            "quality_routes": _counter_dict(routes),
            "rejection_reasons": _counter_dict(rejection_reasons),
            "readiness_reasons": _counter_dict(readiness_reasons),
            "source_unit_kinds": _counter_dict(source_kinds),
            "source_unit_actor_kinds": _counter_dict(source_actor_kinds),
            "activity_signal_pr_counts": _counter_dict(response_signals),
            "languages": {
                "input": _counter_dict(input_languages),
                "quality_accepted": _counter_dict(accepted_languages),
                "episode_ready": _counter_dict(ready_languages),
            },
            "estimated_agent_requests": {
                "before_filter": estimated_requests_before,
                "after_quality_filter": estimated_requests_after_quality,
                "episode_ready": estimated_requests_episode_ready,
                "estimator": "raw_review_units_plus_one_root_request_per_pr",
            },
        }
        manifest_raw = canonical_json_bytes(manifest) + b"\n"
        manifest_path = staging / "manifest.json"
        with manifest_path.open("xb") as handle:
            handle.write(manifest_raw)
            handle.flush()
            os.fsync(handle.fileno())
        # ``rename`` publishes the complete tree in one filesystem operation.
        # The precondition above is create-only; a concurrent creator makes this
        # operation fail instead of intentionally overwriting an output.
        staging.rename(output_path)
        return manifest
    except Exception:
        if index is not None:
            index.close()
        for writer in writers.values():
            writer.close()
        if staging.exists():
            shutil.rmtree(staging)
        raise


def verify_output(output: Path | str) -> dict[str, Any]:
    """Replay output file hashes/counts and the frozen policy binding."""

    root = Path(output).expanduser().resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FilterRunError(f"missing manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FilterRunError("filter manifest is unreadable or invalid") from exc
    if not isinstance(manifest, Mapping):
        raise FilterRunError("filter manifest must be a JSON object")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise FilterRunError("unsupported filter manifest schema")
    policy_version = manifest.get("policy_version")
    if policy_version not in SUPPORTED_FILTER_POLICY_VERSIONS:
        raise FilterRunError("unsupported filter policy version")
    frozen_policy = FilterPolicy(policy_version=str(policy_version))
    policy = manifest.get("policy")
    if (
        not isinstance(policy, Mapping)
        or dict(policy) != frozen_policy.as_dict()
        or canonical_sha256(policy) != frozen_policy.sha256
        or manifest.get("policy_sha256") != frozen_policy.sha256
    ):
        raise FilterRunError("filter policy hash differs")
    expected_names = {"manifest.json", *OUTPUT_FILES}
    observed_names = {item.name for item in root.iterdir()}
    if observed_names != expected_names:
        raise FilterRunError(
            "filter output inventory differs from the manifest contract"
        )
    outputs = manifest.get("outputs")
    if not isinstance(outputs, Mapping) or set(outputs) != set(OUTPUT_FILES):
        raise FilterRunError("filter output receipt inventory is invalid")
    for name in OUTPUT_FILES:
        receipt = outputs[name]
        if not isinstance(receipt, Mapping) or receipt.get("path") != name:
            raise FilterRunError(f"invalid output receipt: {name}")
        path = root / name
        digest, size = _file_sha256(path)
        rows = _line_count(path)
        if (
            digest != receipt.get("sha256")
            or size != receipt.get("size_bytes")
            or rows != receipt.get("rows")
        ):
            raise FilterRunError(f"output receipt differs: {name}")
    return dict(manifest)


__all__ = [
    "DUPLICATE_SCHEMA_VERSION",
    "FilterRunError",
    "INVALID_SCHEMA_VERSION",
    "MANIFEST_SCHEMA_VERSION",
    "OUTPUT_FILES",
    "expand_inputs",
    "run_filter",
    "verify_output",
]
