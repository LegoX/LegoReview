"""Prebuild status must reach the process launching the Harbor job."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.pipeline import prebuild_task_images as prebuild


@pytest.mark.parametrize("returncode", [0, 1])
def test_prebuild_exit_status_and_report(tmp_path, monkeypatch, returncode):
    for name in ("good", "other"):
        env = tmp_path / "tasks" / name / "environment"
        env.mkdir(parents=True)
        (env / "Dockerfile").write_text("FROM scratch\n")
    monkeypatch.setattr(prebuild, "base_ready", lambda build: True)

    def docker(cmd, **kwargs):
        code = returncode if "other" in cmd[-1] else 0
        return SimpleNamespace(returncode=code, stdout="", stderr="build failed")

    monkeypatch.setattr(prebuild.subprocess, "run", docker)
    report = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["prebuild", "--tasks", str(tmp_path / "tasks"),
        "--workers", "1", "--report", str(report)])
    if returncode:
        with pytest.raises(SystemExit) as failure:
            prebuild.main()
        assert failure.value.code == 1
    else:
        prebuild.main()
    payload = json.loads(report.read_text())
    assert payload["summary"]["failed"] == returncode
    assert payload["summary"]["ok"] == 2 - returncode
    assert len(payload["builds"]) == 2


def test_timeout_is_a_failed_build(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(prebuild.subprocess, "run", timeout)
    result = prebuild.build_one(tmp_path / "task", 5)
    assert not result["ok"] and result["error"] == "timeout"
