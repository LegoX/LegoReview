"""Two jobs of the same task set prebuild concurrently; that must not fail them.

2026-09-19: three overlapping bm100 prebuilds each lost 20-24 tags to docker's
`image "..." already exists`, which failed the build, which failed the job. The
tag is a content hash of the task's environment directory, so an image another
builder just created IS this task's image.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from benchmark_eval.martian_bench.scripts import prebuild_images as pb

TAG = "lego-review-bm100/bcr-0001:review-deadbeef"


def _fake_proc(returncode: int) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=["docker"], returncode=returncode,
        stdout="", stderr='failed to solve: image "..." already exists',
    )


def test_build_failure_is_success_when_the_tag_exists(monkeypatch, tmp_path: Path):
    seen = {"calls": 0}

    def image_exists(tag: str) -> bool:
        # missing before the build, present after it (another builder won)
        seen["calls"] += 1
        return seen["calls"] > 2

    monkeypatch.setattr(pb, "image_exists", image_exists)
    monkeypatch.setattr(pb.subprocess, "run", lambda *a, **k: _fake_proc(1))
    monkeypatch.setattr(pb, "LOCK_DIR", tmp_path / "locks")

    result = pb.build_one("BCR-0001", TAG, tmp_path, timeout=60)
    assert result["status"] == "exists"
    assert "error" not in result


def test_build_failure_stays_failed_when_missing(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(pb, "image_exists", lambda tag: False)
    monkeypatch.setattr(pb.subprocess, "run", lambda *a, **k: _fake_proc(1))
    monkeypatch.setattr(pb, "LOCK_DIR", tmp_path / "locks")

    result = pb.build_one("BCR-0001", TAG, tmp_path, timeout=60)
    assert result["status"] == "failed"
    assert "already exists" in result["error"]


def test_lock_is_per_tag_and_released(monkeypatch, tmp_path: Path):
    monkey = tmp_path / "locks"
    monkeypatch.setattr(pb, "LOCK_DIR", monkey)
    with pb.tag_lock(TAG):
        pass
    # taking it a second time must not block
    with pb.tag_lock(TAG):
        pass
    assert (monkey / "lego-review-bm100_bcr-0001_review-deadbeef.lock").exists()


def test_worker_exception_is_reported_and_exits_nonzero(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "declared_images", lambda _: {"task": TAG})
    monkeypatch.setattr(pb, "image_exists", lambda _: False)
    broken_lock = tmp_path / "not-a-directory"
    broken_lock.write_text("fixture")
    monkeypatch.setattr(pb, "LOCK_DIR", broken_lock)
    report = tmp_path / "report.json"
    assert pb.main(["--tasks", str(tmp_path), "--workers", "1",
                    "--report", str(report)]) == 1
    result = json.loads(report.read_text())
    assert result["summary"]["failed"] == 1
    assert result["builds"][0]["status"] == "error"
    assert "FileExistsError" in result["builds"][0]["error"]
