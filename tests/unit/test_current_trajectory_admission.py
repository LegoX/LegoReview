"""Current report decisions must survive gate -> admission -> HF annotation."""

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.pipeline.trajectory_judge_lib import defect_admitted
from scripts.trajectory.attach_judge_to_hf import load_judgements

ROOT = Path(__file__).resolve().parents[2]


def run(script, *args):
    subprocess.run(
        [sys.executable, str(ROOT / script), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("layout", ["flat", "nested", "repartition"])
def test_release_gates_admission_and_annotation_agree(
    tmp_path, layout, reference_bundle, selected_journal,
):
    source = tmp_path / "source"
    (source / "data").mkdir(parents=True)
    cases = [
        ("reject", "defect", "patch is incorrect", [], True),
        ("accept", "defect", "patch is correct", [], True),
        ("minor", "defect", "patch is incorrect", [], True),
        ("minor_accept", "defect", "patch is correct", [], True),
        ("minor_at8", "defect", "patch is correct", [], True),
        ("minor_low", "defect", "patch is correct", [], True),
        ("minor_malformed", "defect", "patch is correct", ["bad"], True),
        ("minor_uncrafted", "defect", "patch is correct", [], False),
        ("low", "defect", "patch is incorrect", [], True),
        ("malformed", "defect", "patch is incorrect", ["bad"], True),
        ("clean", "clean", "patch is correct", [{"priority": "P2"}], True),
        ("important", "clean", "patch is correct", [{"priority": "P1"}], True),
        ("classification", "clean", "patch is correct",
         [{"classification": "must_fix"}], True),
        ("uncrafted", "clean", "patch is correct", [], False),
        ("wrong_decision", "clean", "maybe", [], True),
        ("unknown_priority", "clean", "patch is correct", [{"priority": 1}], True),
        ("missing_importance", "clean", "patch is correct", [{}], True),
        ("unknown_class", "clean", "patch is correct",
         [{"classification": "unknown"}], True),
        ("structured_priority", "clean", "patch is correct",
         [{"priority": ["P1"]}], True),
    ]
    rows = [{
        "instance_id": name, "trial_id": name, "repo": "fixture/repo",
        "pr_number": i, "task_type": route,
        "messages": '[{"role":"assistant","content":"done"}]' if crafted else "[]",
        "review": json.dumps({"findings": findings, "overall_correctness": decision}),
    } for i, (name, route, decision, findings, crafted) in enumerate(cases)]
    instances = reference_bundle(rows)
    # Release schema has no batch, review_status or crafter_ok columns.
    if layout == "flat":
        pq.write_table(pa.Table.from_pylist(rows), source / "data" / "trials.parquet")
    else:
        for name, part in (("first", rows[:5]), ("second", rows[5:])):
            split = source / "data" / name
            split.mkdir()
            pq.write_table(pa.Table.from_pylist(part), split / "trials.parquet")
    gate_dir = tmp_path / "gates"
    run("scripts/pipeline/gate_trajectories.py",
        "--traj-dir", source / "data", "--reference-inputs", instances,
        "--output-dir", gate_dir)
    gates_file = gate_dir / "gates.jsonl"
    gates = {r["trial_id"]: r
             for r in map(json.loads, gates_file.read_text().splitlines())}
    assert gates["accept"]["overall_correctness"] == "patch is correct"
    assert not gates["malformed"]["shape_ok"]
    assert not gates["wrong_decision"]["shape_ok"]
    for name in ("unknown_priority", "missing_importance", "unknown_class",
                 "structured_priority"):
        assert not gates[name]["shape_ok"]
        assert not gates[name]["clean_pass"]
    assert gates["uncrafted"]["clean_pass"]  # content passes, export does not

    judgements = tmp_path / "judgements.jsonl"
    selected_journal(judgements, [{
        "trial_id": r["trial_id"], "slug": r["instance_id"], "n_findings": 0,
        "trial_sha256": gates[r["trial_id"]]["trial_sha256"],
        "severity": "minor" if r["trial_id"].startswith("minor") else "major",
        "result": {"score": (7 if r["trial_id"] in {"low", "minor_low"} else
                             8 if r["trial_id"] == "minor_at8" else 9),
                   "score_reason": "fixture"},
    } for r in rows if r["task_type"] == "defect"])
    admitted = tmp_path / "admitted"
    run("scripts/pipeline/admit_trajectories.py", "--judgements", judgements,
        "--gates", gates_file, "--output-dir", admitted)
    defect_ids = {"reject", "minor", "minor_accept", "minor_at8"}
    for route, expected in (("defect", defect_ids), ("clean", {"clean"})):
        result = list(map(json.loads,
                          (admitted / f"{route}_pass.jsonl").read_text().splitlines()))
        assert {r["trial_id"] for r in result} == expected
        if route == "defect":
            assert all(r["severity"] == "minor" for r in result
                       if r["trial_id"].startswith("minor"))

    published = tmp_path / "annotated"
    extra = []
    if layout == "repartition":
        think_usage = tmp_path / "think.json"
        think_usage.write_text(json.dumps({r["instance_id"]: False for r in rows}))
        extra = ["--think-usage", think_usage]
    run(
        "scripts/trajectory/attach_judge_to_hf.py",
        "--dataset-dir",
        source,
        "--judgements",
        judgements,
        "--gates",
        gates_file,
        "--clean-gates",
        gates_file,
        "--gt",
        "fixture-first-reviewed",
        "--out-dir",
        published,
        *extra,
    )
    output = [row for path in (published / "data").rglob("*.parquet")
              for row in pq.read_table(path).to_pylist()]
    if layout == "nested":
        assert (published / "data" / "first" / "trials.parquet").is_file()
        assert (published / "data" / "second" / "trials.parquet").is_file()
    elif layout == "repartition":
        assert len(list((published / "data" / "no_think").glob("*.parquet"))) == 2
    assert {r["trial_id"] for r in output if r["judge_pass"]} == defect_ids | {"clean"}
    assert len(output) == len(rows)  # scored failures remain inspectable
    assert all("gt_severity" not in row for row in output)


def test_decision_free_gates_require_regeneration():
    with pytest.raises(ValueError, match="regenerate gates"):
        defect_admitted("major", 10, {"shape_ok": True, "crafter_ok": True})


def test_judgement_cannot_be_joined_to_another_instance(tmp_path, selected_journal):
    path = tmp_path / "judgements.jsonl"
    selected_journal(path, [{"trial_id": "t", "slug": "a", "severity": "major",
                        "result": {"score": 10}}])
    with pytest.raises(ValueError, match="instance mismatch"):
        load_judgements([path], 8, {"t": {"instance_id": "b"}}, "fixture")
