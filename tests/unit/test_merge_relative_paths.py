"""The documented relative campaign paths must produce usable trial links."""

import json
import subprocess
import sys
from pathlib import Path


def test_merge_relative_job_paths(tmp_path):
    script = (
        Path(__file__).resolve().parents[2] / "scripts/pipeline/oh_max_merge_jobs.py"
    )
    trial = tmp_path / "outputs/jobs/example/task__trial"
    (trial / "verifier").mkdir(parents=True)
    (trial / "verifier/review.json").write_text("{}")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--jobs-dir",
            "outputs/jobs",
            "--out",
            "outputs/merged",
            "--job",
            "example:smoke",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    merged = tmp_path / "outputs/merged"
    assert (merged / "task__trial/verifier/review.json").read_text() == "{}"
    row = json.loads((merged / "index.jsonl").read_text())
    assert Path(row["trial_dir"]) == trial
