"""Unlabeled tasks keep missing references distinct from verified clean tasks."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.pipeline import oh_max_common
from scripts.pipeline import prepare_rollout_hf_tasks as builder


def test_unlabeled_build_and_export_preserve_unknown_references(tmp_path):
    row = {
        "instance_id": "example__repo__1",
        "repo": "example/repo",
        "pr_number": 1,
        "task_type": "unlabeled",
        "base_commit": "a" * 40,
        "review_commit": "b" * 40,
        "title": "Example",
        "body": "",
        "patch": "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n",
        "defects": None,
        "n_supported": None,
        "n_major": None,
        "certifier_count": None,
    }
    path = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist([row]), path)
    loaded = builder.load_shard(1, [path])[0]
    assert loaded["defects"] is None
    builder._init_worker()
    result = builder._write_one((str(tmp_path / "tasks"), loaded, False))
    assert result[3] == "ok", result
    task = tmp_path / "tasks" / loaded["task_id"]
    assert json.loads((task / "metadata.json").read_text())["defects"] is None
    assert "unlabeled" not in (task / "instruction.md").read_text()
    exported = oh_max_common.bind_export_identity(
        {"instance_id": loaded["task_id"], "task_type": "martian"},
        {
            "instance_id": row["instance_id"],
            "task_name": loaded["task_id"],
            "task_type": "unlabeled",
        },
    )
    assert exported["task_type"] == "unlabeled"
    row["n_supported"] = 0
    pq.write_table(pa.Table.from_pylist([row]), path)
    with pytest.raises(ValueError, match="unlabeled task carries reference labels"):
        builder.load_shard(1, [path])
