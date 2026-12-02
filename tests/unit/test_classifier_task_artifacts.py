"""Exercise verifier artifact export and task-builder resume boundaries."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "harbor/pr_classifier/template"


@pytest.mark.parametrize("case", ["valid", "malformed", "missing", "no_python"])
def test_verifier_preserves_original_output_and_distinguishes_failures(tmp_path, case):
    result_path = tmp_path / "result.json"
    original = b'{"messages": {}, "defects": []}\n'
    if case == "malformed":
        original = b'{"messages": {}, "defects": [\n'
    if case != "missing":
        result_path.write_bytes(original)
    verifier = tmp_path / "verifier"
    artifacts = tmp_path / "artifacts"
    subprocess.run(
        ["bash", str(TEMPLATE / "test.sh")], check=True, capture_output=True,
        env={**os.environ, "CLASSIFIER_RESULT_PATH": str(result_path),
             "CLASSIFIER_VERIFIER_DIR": str(verifier),
             "CLASSIFIER_ARTIFACTS_DIR": str(artifacts),
             "CUSTOM_AGENT_PYTHON": (str(tmp_path / "no-python")
                                     if case == "no_python" else sys.executable)},
    )
    assert (verifier / "reward.txt").read_text().strip() == (
        "1" if case == "valid" else "0")
    if case == "missing":
        assert not (artifacts / "result.json").exists()
        assert "missing" in (verifier / "reason.txt").read_text()
    else:
        assert (artifacts / "result.json").read_bytes() == original
    if case == "no_python":
        assert "Python is unavailable" in (verifier / "reason.txt").read_text()
    if case == "malformed":
        assert "expected shape" in (verifier / "reason.txt").read_text()


@pytest.mark.parametrize("change", ["template", "input", "receipt", "extra_file"])
def test_builder_reuses_only_identical_bound_tasks(tmp_path, change):
    corpus = tmp_path / "corpus"
    source = corpus / "documents/00/owner__repo__1"
    source.mkdir(parents=True)
    document = b"# Synthetic PR\n"
    (source / "pr.md").write_bytes(document)
    (corpus / "documents.jsonl").write_text(json.dumps({
        "slug": "owner__repo__1", "shard": "00", "repo": "owner/repo",
        "pr_number": 1, "episode_id": "owner/repo#1", "bytes": len(document),
        "sha256": hashlib.sha256(document).hexdigest(),
    }) + "\n")
    (corpus / "manifest.json").write_text(json.dumps({"route": "defect"}))
    template = tmp_path / "template"
    shutil.copytree(TEMPLATE, template)
    output = tmp_path / "output"
    command = [
        sys.executable, str(ROOT / "scripts/pipeline/build_classifier_tasks.py"),
        "--corpus", str(corpus), "--output-dir", str(output),
        "--template", str(template),
    ]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(first.stdout)["tasks_built"] == 1
    second = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(second.stdout)["skipped_already_built"] == 1
    task = output / "tasks/owner__repo__1"
    if change == "template":
        (template / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    elif change == "input":
        (task / "environment/input/pr.md").write_text("altered input\n")
    elif change == "receipt":
        receipt_path = task / "environment/input/task_manifest.json"
        receipt = json.loads(receipt_path.read_text())
        del receipt["files_sha256"]
        receipt_path.write_text(json.dumps(receipt))
    else:
        (task / "environment/input/unbound.md").write_text("extra input\n")
    before = {str(p.relative_to(task)): p.read_bytes()
              for p in task.rglob("*") if p.is_file()}
    third = subprocess.run(command, capture_output=True, text=True)
    assert third.returncode != 0
    assert "use a new --output-dir" in third.stderr
    assert {str(p.relative_to(task)): p.read_bytes()
            for p in task.rglob("*") if p.is_file()} == before
