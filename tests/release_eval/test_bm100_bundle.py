"""Build model-visible tasks from the benchmark source bundles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from benchmark_eval.martian_bench.bm100 import build_tasks, golden

INSTANCE = "BCR-0001"


@pytest.mark.parametrize("missing", [None, float("nan"), ""])
def test_missing_description_keeps_the_documented_fallback(missing):
    title, description = build_tasks.pr_context({
        "pr_title": "A real title", "pr_description": missing,
    })
    assert title == "A real title"
    assert description == build_tasks.NO_DESCRIPTION


def test_context_does_not_turn_unexpected_values_into_claimed_pr_text():
    with pytest.raises(ValueError, match="text or null"):
        build_tasks.pr_context({"pr_title": ["not a title"]})


def _dataset(tmp_path: Path, extra: dict[str, str]) -> tuple[Path, dict]:
    root = tmp_path / "dataset"
    inputs = root / "inputs" / INSTANCE
    inputs.mkdir(parents=True)
    (root / "sources").mkdir()
    (root / "tools").mkdir()
    (root / "protocol").mkdir()

    archive = root / "sources" / f"{INSTANCE}.tar.gz"
    archive.write_bytes(b"not really a tarball")
    (root / "tools" / "restore_instance.py").write_text("# restorer\n")
    (root / "protocol" / "instruction.md").write_text("# protocol\n")

    bindings = {
        "baseline_inventory": "baseline.inventory.json",
        "target_inventory": "target.inventory.json",
        "patch_file": "change.diff",
        **{k: v for k, v in extra.items()},
    }
    payload: dict = {"base_commit": "0" * 40}
    for key, name in bindings.items():
        (inputs / name).write_text(f"{name} content\n")
        payload[key] = {"path": f"inputs/{INSTANCE}/{name}"}
    payload["instruction_file"] = {"path": "protocol/instruction.md"}
    payload["source_archive"] = {"path": f"sources/{INSTANCE}.tar.gz"}
    (inputs / "input.json").write_text(json.dumps(payload))

    row = {
        "instance_id": INSTANCE,
        "repo": "acme/widgets",
        "pr_number": 7,
        "base_commit": "0" * 40,
        "review_commit": "1" * 40,
        "pr_url": "https://github.com/acme/widgets/pull/7",
        "changed_files": ["a.py", "b.py"],
        "source_archive": {
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()
        },
        "description_status": "complete",
        "baseline_status": "complete",
        "target_status": "complete",
        "pr_title": "Add widgets",
        "pr_description": "It adds widgets.",
    }
    return root, row


@pytest.mark.parametrize(
    "extra",
    [
        {"pr_metadata_file": "pr_metadata.json"},
        {"pr_metadata_file": "pr_metadata.json", "future_file": "future.json"},
    ],
)
def test_bundle_carries_every_bound_input(tmp_path: Path, extra: dict) -> None:
    dataset, row = _dataset(tmp_path, extra)
    build_tasks.build_one(dataset, row, tmp_path / "out", "review")

    bundled = tmp_path / "out" / INSTANCE / "environment" / "bundle"
    names = {p.name for p in (bundled / "inputs" / INSTANCE).iterdir()}
    assert "input.json" in names
    for name in extra.values():
        assert name in names, f"{name} is bound by input.json but was not bundled"
    assert {"baseline.inventory.json", "target.inventory.json", "change.diff"} <= names
    assert (bundled / "sources" / f"{INSTANCE}.tar.gz").exists()
    assert (bundled / "tools" / "restore_instance.py").exists()
    assert (bundled / "protocol" / "instruction.md").exists()


def test_bundle_does_not_carry_unbound_files(tmp_path: Path) -> None:
    dataset, row = _dataset(tmp_path, {"pr_metadata_file": "pr_metadata.json"})
    (dataset / "inputs" / INSTANCE / "scratch.txt").write_text("not bound\n")
    build_tasks.build_one(dataset, row, tmp_path / "out", "review")

    bundled = (
        tmp_path / "out" / INSTANCE / "environment" / "bundle" / "inputs" / INSTANCE
    )
    assert not (bundled / "scratch.txt").exists()


def test_combined_split_keeps_reference_findings_out_of_the_task(tmp_path: Path):
    dataset, row = _dataset(tmp_path, {})
    (dataset / "data").mkdir()
    finding = "Host-only reference finding"
    row.update(review_language="Python", defects=[{"claim": finding, "priority": "P1"}])
    pq.write_table(pa.Table.from_pylist([row]), dataset / "data/test.parquet")
    out = tmp_path / "out"

    build_tasks.main(["--dataset", str(dataset), "--out-dir", str(out)])
    expected, _ = golden.build(dataset, "claim", "all")

    assert expected[row["pr_url"]]["golden_comments"] == [
        {"comment": finding, "severity": "High"},
    ]
    assert row["pr_title"] in (out / INSTANCE / "instruction.md").read_text()
    assert not list(out.rglob("*.parquet"))
    for path in out.rglob("*"):
        if path.is_file():
            assert finding.encode() not in path.read_bytes()


def test_minimal_review_row_uses_bound_input_metadata(tmp_path: Path) -> None:
    dataset, row = _dataset(tmp_path, {})
    input_path = dataset / "inputs" / INSTANCE / "input.json"
    payload = json.loads(input_path.read_text())
    for key in (
        "changed_files", "description_status", "baseline_status", "target_status"
    ):
        payload[key] = row.pop(key)
    input_path.write_text(json.dumps(payload))

    result = build_tasks.build_one(dataset, row, tmp_path / "out", "review")

    assert result["golden_changed_files"] == 2
    assert result["baseline_status"] == "complete"
    assert result["target_status"] == "complete"


def test_binding_with_a_subdirectory_keeps_its_relative_path(tmp_path: Path) -> None:
    dataset, row = _dataset(tmp_path, {"pr_metadata_file": "pr_metadata.json"})
    inputs = dataset / "inputs" / INSTANCE
    (inputs / "sub").mkdir()
    (inputs / "sub" / "deep.json").write_text("{}")
    payload = json.loads((inputs / "input.json").read_text())
    payload["nested"] = {"inner": {"path": f"inputs/{INSTANCE}/sub/deep.json"}}
    (inputs / "input.json").write_text(json.dumps(payload))
    build_tasks.build_one(dataset, row, tmp_path / "out", "review")
    bundled = tmp_path / "out" / INSTANCE / "environment" / "bundle"
    assert (bundled / "inputs" / INSTANCE / "sub" / "deep.json").exists()


def test_binding_outside_the_instance_dir_fails_closed(tmp_path: Path) -> None:
    dataset, row = _dataset(tmp_path, {"pr_metadata_file": "pr_metadata.json"})
    inputs = dataset / "inputs" / INSTANCE
    payload = json.loads((inputs / "input.json").read_text())
    payload["elsewhere"] = {"path": "shared/thing.json"}
    (inputs / "input.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="outside the bundle"):
        build_tasks.build_one(dataset, row, tmp_path / "out", "review")
