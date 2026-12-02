"""The classifier credential must reach Harbor without entering argv/config."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("layout", ["builder_root", "tasks_directory"])
def test_classifier_passes_key_only_through_environment(tmp_path, layout):
    root = Path(__file__).resolve().parents[2]
    script = tmp_path / "scripts/pipeline/run_classifier.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(root / "scripts/pipeline/run_classifier.sh", script)
    harbor = tmp_path / ".external/harbor/.venv/bin/harbor"
    harbor.parent.mkdir(parents=True)
    harbor.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys, json\n"
        "print(json.dumps({'argv':sys.argv[1:], "
        "'received_key':os.environ.get('LLM_API_KEY') == 'test-only-sentinel'}))\n"
    )
    harbor.chmod(0o755)
    output = tmp_path / "builder output"
    task_dir = output / "tasks"
    task_dir.mkdir(parents=True)
    (output / "manifest.json").write_text('{}\n')
    selected = output if layout == "builder_root" else task_dir
    result = subprocess.run(
        ["bash", str(script), str(selected), "classifier-test", "1"],
        env={**os.environ, "LLM_API_KEY": "test-only-sentinel",
             "LLM_MODEL": "openai/example-model",
             "LLM_BASE_URL": "https://example.test/v1"},
        capture_output=True, text=True, check=True,
    )
    receipt = json.loads(result.stdout)
    assert receipt["received_key"]
    assert receipt["argv"][:2] == ["job", "start"]
    assert receipt["argv"][receipt["argv"].index("--path") + 1] == str(task_dir)
    assert "LLM_BASE_URL=https://example.test/v1" in receipt["argv"]
    assert "openai/example-model" in receipt["argv"]
    assert "--no-delete" in receipt["argv"]
    assert not any(arg.startswith("LLM_API_KEY=") for arg in receipt["argv"])
    assert "test-only-sentinel" not in result.stdout + result.stderr
