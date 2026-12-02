"""Raw exports retain one schema across nullable shards and reject route guessing."""

import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]


def test_export_nullable_shards_and_duplicate_trials(tmp_path):
    source = []
    im, lf, status = [], [], []
    for number in range(1, 2002):
        trial = f"trial-{number}"
        source.append(
            {
                "instance_id": f"synthetic__repo__{number}",
                "repo": "synthetic/repo",
                "pr_number": number,
                "task_type": "defect",
                "trial_name": trial,
                "source_job": "late-job" if number == 2001 else None,
                "review": {"findings": [], "overall_correctness": "patch is incorrect"},
            }
        )
        im.append({"_trial_name": trial, "messages": [], "tools": []})
        lf.append(
            {
                "_trial_name": trial,
                "messages": [{"role": "assistant", "content": "fixture"}],
            }
        )
        status.append({"merged_name": trial, "crafter_ok": True})
    for name, values in (
        ("traj", source),
        ("im", im),
        ("lf", lf),
        ("convert-status", status),
    ):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in values)
        )
    args = [
        sys.executable,
        str(ROOT / "scripts/pipeline/oh_max_publish.py"),
        "--teacher",
        "synthetic",
        "--no-upload",
    ]
    for name in ("traj", "im", "lf", "convert-status"):
        args.extend([f"--{name}", str(tmp_path / f"{name}.jsonl")])
    run = subprocess.run(
        args + ["--out-dir", str(tmp_path / "output")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    parts = sorted((tmp_path / "output/data").glob("*.parquet"))
    assert len(parts) == 2
    assert pq.read_schema(parts[0]) == pq.read_schema(parts[1])
    assert pq.read_table(parts[1]).to_pylist()[0]["source_job"] == "late-job"
    with (tmp_path / "traj.jsonl").open("a") as stream:
        stream.write(json.dumps(source[-1]) + "\n")
    failed = subprocess.run(
        args + ["--out-dir", str(tmp_path / "duplicate")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert failed.returncode != 0
    assert "duplicate collected trial" in failed.stderr
