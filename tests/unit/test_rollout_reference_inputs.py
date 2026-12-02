"""Released Tasks can be scored without inventing unavailable PR history."""

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.pipeline import prepare_rollout_hf_tasks as builder
from scripts.pipeline import prepare_rollout_reference_inputs as refs
from scripts.pipeline import trajectory_judge as judge
from scripts.pipeline.trajectory_judge_lib import annotation_view, score_prompt

ROOT = Path(__file__).resolve().parents[2]
REVISION = "a" * 40
BOUND_DEFECT = {
    "index": 7,
    "snapshot_relation": "raised_at",
    "claim": "HOST ONLY REFERENCE",
    "category": "correctness",
    "verdict": "supported",
    "priority": "P1",
    "scope": "introduced",
}


def write_jsonl(path, values):
    path.write_text("".join(json.dumps(row) + "\n" for row in values))


def cli(script, *args, env=None):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/pipeline" / script), *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


@pytest.fixture
def selected(tmp_path):
    rows = []
    for n, route in enumerate(("defect", "clean", "defect"), 1):
        rows.append(
            {
                "instance_id": f"example__repo__{n}",
                "repo": "example/repo",
                "pr_number": n,
                "task_type": route,
                "base_commit": "b" * 40,
                "review_commit": "c" * 40,
                "title": "Released title",
                "body": "Released context",
                "patch": "diff --git a/f b/f\n"
                "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n+new\n",
                "defects": json.dumps(annotation_view([BOUND_DEFECT]))
                if route == "defect"
                else None,
            }
        )
    parquet = tmp_path / "release.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    records = builder.load_shard(1, [parquet], limit=2)
    builder._init_worker()
    taskroot = tmp_path / "tasks"
    index = tmp_path / "tasks.jsonl"
    entries = []
    for record in records:
        result = builder._write_one((str(taskroot), record, False))
        assert result[3] == "ok", result
        entries.append(
            {
                "instance_id": record["instance_id"],
                "task_name": record["task_id"],
                "task_dir": str(taskroot / record["task_id"]),
                "task_type": record["task_type"],
            }
        )
    write_jsonl(index, entries)
    return parquet, index, entries, rows


def prepare(selected, tmp_path):
    parquet, index, _, _ = selected
    out = tmp_path / "references"
    refs.prepare([parquet], [index], out, "example/tasks", REVISION)
    return out


def test_exact_selected_projection_context_and_no_reviewer_leak(selected, tmp_path):
    output = prepare(selected, tmp_path)
    records, digest = refs.load_bundle(output)
    assert set(records) == {"example__repo__1", "example__repo__2"}
    assert records["example__repo__1"]["annotation"] == annotation_view([BOUND_DEFECT])
    assert records["example__repo__1"]["severity"] == "major"
    assert records["example__repo__2"]["annotation"] == []
    assert records["example__repo__2"]["severity"] is None
    assert digest == builder.file_sha(output / "manifest.json")
    for entry in selected[2]:
        task = Path(entry["task_dir"])
        for path in [task / "instruction.md", *(task / "environment").iterdir()]:
            assert "HOST ONLY REFERENCE" not in path.read_text()
    reference = records["example__repo__1"]
    trial = {**reference, "findings": []}
    template = (ROOT / "prompts/trajectory_score.txt").read_text()
    assert score_prompt(template, trial, reference["annotation"]) == score_prompt(
        template, trial, annotation_view([BOUND_DEFECT])
    )


@pytest.mark.parametrize("field", ["review_commit", "base_commit", "instance_id"])
def test_task_source_snapshot_mismatch_fails(selected, tmp_path, field):
    task = Path(selected[2][0]["task_dir"])
    metadata = json.loads((task / "metadata.json").read_text())
    metadata[field] = "d" * 40
    (task / "metadata.json").write_text(json.dumps(metadata))
    receipt_path = task / "task_manifest.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["outputs"]["metadata.json"] = builder.file_sha(task / "metadata.json")
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="identity/snapshot"):
        prepare(selected, tmp_path)


def test_source_or_bundle_drift_is_rejected(selected, tmp_path):
    output = prepare(selected, tmp_path)
    with (output / "references.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="differ from manifest"):
        refs.load_bundle(output)
    rows = selected[3]
    rows[0]["review_commit"] = "d" * 40
    pq.write_table(pa.Table.from_pylist(rows), selected[0])
    with pytest.raises(ValueError, match="source is not supplied"):
        refs.prepare(
            [selected[0]], [selected[1]], tmp_path / "other", "example/tasks", REVISION
        )


@pytest.mark.parametrize(
    "change",
    [
        {"snapshot_relation": "raised_at"},
        {"scope": "unknown"},
        {"id": "Ginvalid"},
    ],
)
def test_unsupported_reference_fields_rejected(change):
    annotation = {**annotation_view([BOUND_DEFECT])[0], **change}
    with pytest.raises(ValueError):
        refs.parse_annotation(
            {"defects": [annotation], "task_type": "defect"}
        )


def test_collector_export_gate_and_judge_join(selected, tmp_path, monkeypatch):
    import os

    output = prepare(selected, tmp_path)
    references, _ = refs.load_bundle(output)
    merged = tmp_path / "merged"
    merged.mkdir()
    jobs = []
    for entry in selected[2]:
        trial = tmp_path / f"{entry['task_name']}__trial"
        (trial / "verifier").mkdir(parents=True)
        (trial / "config.json").write_text(
            json.dumps({"task": {"path": entry["task_dir"]}})
        )
        (trial / "result.json").write_text(
            json.dumps({"task_name": entry["task_name"]})
        )
        (trial / "verifier/review.json").write_text(
            json.dumps(
                {
                    "findings": [],
                    "overall_correctness": "patch is incorrect"
                    if entry["task_type"] == "defect"
                    else "patch is correct",
                    "overall_explanation": "Synthetic report",
                    "overall_confidence_score": 1,
                }
            )
        )
        jobs.append(
            {
                "trial_dir": str(trial),
                "merged_name": trial.name,
                "source_job": "fixture",
                "batch": "fixture",
            }
        )
    write_jsonl(merged / "index.jsonl", jobs)
    collected = tmp_path / "collected.jsonl"
    cli(
        "oh_max_collect.py",
        "--merged",
        merged,
        "--output",
        collected,
        "--reference-inputs",
        output,
        env={**os.environ, "OH_TASK_INDEX_FILES": str(selected[1])},
    )
    rows = [json.loads(line) for line in collected.read_text().splitlines()]
    for row in rows:
        refs.validate_trial(row, references)
    for filename in ("im", "lf"):
        write_jsonl(
            tmp_path / f"{filename}.jsonl",
            [
                {
                    "_trial_name": r["merged_name"],
                    "messages": [{"role": "assistant", "content": "Synthetic"}],
                }
                for r in rows
            ],
        )
    write_jsonl(
        tmp_path / "status.jsonl",
        [{"merged_name": r["merged_name"], "crafter_ok": True} for r in rows],
    )
    raw = tmp_path / "raw"
    cli(
        "oh_max_publish.py",
        "--im",
        tmp_path / "im.jsonl",
        "--lf",
        tmp_path / "lf.jsonl",
        "--traj",
        collected,
        "--convert-status",
        tmp_path / "status.jsonl",
        "--out-dir",
        raw,
        "--teacher",
        "synthetic",
        "--no-upload",
    )
    cli(
        "gate_trajectories.py",
        "--traj-dir",
        raw / "data",
        "--reference-inputs",
        output,
        "--output-dir",
        tmp_path / "gates",
    )
    gates = [
        json.loads(line)
        for line in (tmp_path / "gates/gates.jsonl").read_text().splitlines()
    ]
    assert {r["released_config"] for r in gates} == {"defect", "clean"}
    assert next(r for r in gates if r["task_type"] == "clean")["clean_pass"]
    calls = []

    def fake_call(base, key, model, message, **kwargs):
        calls.append(message)
        return json.dumps({"matches": [], "score": 9, "score_reason": "stub"}), {}

    monkeypatch.setattr(judge, "call", fake_call)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-unused")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://unused.invalid")
    argv = [
        "judge",
        "--traj-dir",
        str(raw / "data"),
        "--reference-inputs",
        str(output),
        "--output-dir",
        str(tmp_path / "judge"),
        "--workers",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    judge.main()
    assert len(calls) == 1  # The clean trial never goes to the model.
    assert "[G7]" in calls[0] and "Released context" in calls[0]
    judgement = json.loads((tmp_path / "judge/judgements.jsonl").read_text())
    assert judgement["severity"] == "major" and judgement["result"]["score"] == 9
    cli(
        "admit_trajectories.py",
        "--judgements",
        tmp_path / "judge/judgements.jsonl",
        "--gates",
        tmp_path / "gates/gates.jsonl",
        "--output-dir",
        tmp_path / "admit",
    )
    assert len((tmp_path / "admit/defect_pass.jsonl").read_text().splitlines()) == 1
    # A different snapshot of the same PR must fail before a model call.
    part = next((raw / "data").glob("*.parquet"))
    table = pq.read_table(part)
    broken = table.to_pylist()
    broken[0]["review_commit"] = "e" * 40
    pq.write_table(pa.Table.from_pylist(broken, schema=table.schema), part)
    with pytest.raises(ValueError, match="review_commit"):
        judge.main()
    assert len(calls) == 1
    with pytest.raises(subprocess.CalledProcessError):
        cli(
            "gate_trajectories.py",
            "--traj-dir",
            raw / "data",
            "--reference-inputs",
            output,
            "--output-dir",
            tmp_path / "wrong-gates",
        )


@pytest.mark.parametrize(("priority", "scope", "expected"), [
    ("P1", "introduced", "major"),
    ("P2", "introduced", "minor"),
    ("P1", "pre_existing", "minor"),
])
def test_release_findings_supply_severity_without_dataset_column(
    priority, scope, expected
):
    finding = {**annotation_view([BOUND_DEFECT])[0],
               "priority": priority, "scope": scope}
    _, tier = refs.parse_annotation({"task_type": "defect", "defects": [finding]})
    assert tier == expected
