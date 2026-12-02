"""Published instance schemas and provenance survive task generation and staging."""

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.pipeline import oh_max_common
from scripts.pipeline import prepare_rollout_hf_tasks as builder

ROOT = Path(__file__).resolve().parents[2]


def instance():
    return {
        "instance_id": "example__repo__1", "repo": "example/repo", "pr_number": 1,
        "task_type": "defect", "base_commit": "a" * 40, "review_commit": "b" * 40,
        "title": "Title", "body": "Description",
        "patch": "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n+new\n",
        "n_supported": 1, "n_major": 1, "certifier_count": None,
        "defects": json.dumps([{"claim": "PRIVATE REFERENCE"}]),
    }


def run(script, *args, check=True):
    return subprocess.run(
        [sys.executable, str(ROOT / script), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, check=check,
    )


def test_new_release_build_resume_staging_and_export_index(tmp_path, monkeypatch):
    parquet = tmp_path / "release.parquet"
    pq.write_table(pa.Table.from_pylist([instance()]), parquet)
    out = tmp_path / "tasks"
    args = ("--input-parquet", parquet, "--output-root", out, "--shards", "1",
            "--workers", "1")
    run("scripts/pipeline/prepare_rollout_hf_tasks.py", *args)
    index_path = out / "shard1.jsonl"
    rec = json.loads(index_path.read_text())
    task = Path(rec["task_dir"])
    receipt = json.loads((task / "task_manifest.json").read_text())
    assert receipt["binding"]["source"]["sha256"] == builder.file_sha(parquet)
    assert receipt["binding"]["source"]["row"] == 0
    assert "a" * 40 in (task / "environment" / "Dockerfile").read_text()
    assert "b" * 40 not in (task / "environment" / "Dockerfile").read_text()
    for path in [task / "instruction.md", *list((task / "environment").iterdir())]:
        assert "PRIVATE REFERENCE" not in path.read_text()
    meta = json.loads((task / "metadata.json").read_text())
    assert "gt_severity" not in meta
    assert meta["defects"][0]["claim"] == "PRIVATE REFERENCE"
    run("scripts/pipeline/prepare_rollout_hf_tasks.py", *args)
    manifest_path = out / "manifest.json"
    manifest_text = manifest_path.read_text()
    part = json.loads(manifest_text)["parts"][0]
    assert part["n_skip"] == 1
    assert "node" not in part
    assert part["sources"] == {str(parquet): builder.file_sha(parquet)}
    assert part["list_sha256"] == builder.file_sha(index_path)
    assert set(receipt["outputs"]) == set(builder.TASK_OUTPUTS)
    manifest_path.write_text("broken")
    failed = run("scripts/pipeline/prepare_rollout_hf_tasks.py", *args, check=False)
    assert failed.returncode != 0
    assert "Invalid existing manifest" in failed.stderr
    assert manifest_path.read_text() == "broken"
    manifest_path.write_text(manifest_text)

    staging = tmp_path / "staging"
    stage_args = ("--tasks-root", out, "--shard", "1", "--staging", staging)
    run("scripts/pipeline/prepare_rollout_staging.py", *stage_args)
    assert (staging / rec["task_name"]).resolve() == task
    manifest = json.loads(Path(f"{staging}.manifest.json").read_text())
    assert manifest["n_source"] == manifest["n_staged"] == 1
    monkeypatch.setenv("OH_TASK_INDEX_FILES", str(index_path))
    assert oh_max_common.load_task_index()[rec["instance_id"]]["task_dir"] == str(task)

    # Identical names in a stale staging directory must not bind another campaign.
    (staging / rec["task_name"]).unlink()
    wrong = tmp_path / "other-task"
    wrong.mkdir()
    (staging / rec["task_name"]).symlink_to(wrong)
    assert run("scripts/pipeline/prepare_rollout_staging.py", *stage_args,
               check=False).returncode != 0

    (task / "environment" / "pr.diff").write_text("changed")
    failed = run("scripts/pipeline/prepare_rollout_hf_tasks.py", *args, check=False)
    assert failed.returncode != 0
    assert "differs from input/template" in failed.stderr
    assert (task / "environment" / "pr.diff").read_text() == "changed"


def test_local_instance_schema_builds_tasks(tmp_path):
    row = instance()
    row["route"] = row.pop("task_type")
    row["severity"] = "major"
    row["defects"] = json.loads(row["defects"])
    path = tmp_path / "local.parquet"
    pq.write_table(pa.Table.from_pylist([row]), path)
    result = builder.load_shard(3, [path])[0]
    assert result["task_type"] == "defect"
    assert "gt_severity" not in result


@pytest.mark.parametrize("change", [
    {"base_commit": None}, {"review_commit": None}, {"patch": " "},
    {"route": "clean"}, {"task_type": "unknown"},
])
def test_invalid_snapshot_or_route_is_not_silently_dropped(tmp_path, change):
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pylist([{**instance(), **change}]), path)
    with pytest.raises(ValueError):
        builder.load_shard(1, [path])


def test_duplicate_instances_fail_before_building(tmp_path):
    path = tmp_path / "duplicate.parquet"
    pq.write_table(pa.Table.from_pylist([instance(), instance()]), path)
    with pytest.raises(ValueError, match="duplicate/colliding"):
        builder.load_shard(1, [path])


def test_explicit_export_index_does_not_fall_back_to_history(tmp_path, monkeypatch):
    monkeypatch.delenv("OH_TASK_INDEX_FILES", raising=False)
    with pytest.raises(ValueError, match="Set OH_TASK_INDEX_FILES"):
        oh_max_common.load_task_index()
    monkeypatch.setenv("OH_TASK_INDEX_FILES", str(tmp_path / "missing.jsonl"))
    with pytest.raises(ValueError, match="Missing explicit task index"):
        oh_max_common.load_task_index()


def test_export_recovers_short_id_only_from_campaign_index():
    row = {"instance_id": "short-a1b2c3", "task_type": "martian", "repo": None}
    index = {"instance_id": "owner__repo__with__underscores__12",
             "task_name": "short-a1b2c3", "task_type": "clean"}
    fixed = oh_max_common.bind_export_identity(row, index)
    assert fixed["instance_id"] == index["instance_id"]
    assert fixed["repo"] == "owner/repo__with__underscores"
    assert fixed["pr_number"] == 12
    assert fixed["task_type"] == "clean"
    assert row["task_type"] == "martian"


@pytest.mark.parametrize("row,index", [
    ({"instance_id": "short-a1b2c3", "task_type": "defect"}, None),
    ({"instance_id": "owner__repo__1", "task_type": "martian"}, None),
    ({"instance_id": "owner__repo__1", "task_type": "clean"},
     {"instance_id": "owner__repo__1", "task_type": "defect"}),
    ({"instance_id": "owner__repo__1", "task_type": "defect", "repo": "wrong/repo"},
     None),
    ({"instance_id": "wrong__repo__1", "task_type": "defect"},
     {"instance_id": "owner__repo__1", "task_type": "defect"}),
])
def test_export_rejects_unknown_or_conflicting_metadata(row, index):
    with pytest.raises(ValueError):
        oh_max_common.bind_export_identity(row, index)


def test_collector_conflict_preserves_last_complete_export(tmp_path, monkeypatch):
    from scripts.pipeline import oh_max_collect as collector

    iid = "owner__repo__12"
    merged = tmp_path / "merged"
    merged.mkdir()
    trial = merged / (iid + "__run")
    (merged / "index.jsonl").write_text(json.dumps({
        "trial_dir": str(trial), "merged_name": trial.name,
    }) + "\n")
    output = tmp_path / "trajectories.jsonl"
    output.write_text("previous complete export\n")
    monkeypatch.setattr(collector, "load_task_index", lambda: {
        iid: {"instance_id": iid, "task_name": iid, "task_type": "defect"},
    })
    monkeypatch.setattr(collector, "collect_trial", lambda *a, **kw: {
        "instance_id": iid, "task_type": "clean",
    })
    monkeypatch.setattr(sys, "argv", ["collect", "--merged", str(merged),
                                      "--output", str(output)])
    with pytest.raises(ValueError, match="Conflicting task routes"):
        collector.main()
    assert output.read_text() == "previous complete export\n"
