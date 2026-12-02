"""A route subset must not claim unused sources or unfinished patches as complete."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.pipeline.fetch_instance_patches import SCHEMA

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("both_routes", [False, True])
@pytest.mark.parametrize("with_patch", [False, True])
def test_actual_sources_and_patch_completeness(tmp_path, both_routes, with_patch):
    def write_rows(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    slug = "example__repo__1"
    context = write_rows("context.jsonl", [{
        "slug": slug, "repo": "example/repo", "number": 1,
        "title": "Synthetic PR", "body": "",
    }])
    commits = write_rows("commits.jsonl", [])
    supervision = write_rows("supervision.jsonl", [{
        "slug": slug, "base_commit": "base", "review_snapshot": "head",
        "defects": [{"index": 0, "claim": "Synthetic defect", "priority": "P2",
                     "category": "correctness", "verdict": "supported",
                     "scope": "introduced", "snapshot_relation": "raised_at"}],
    }])
    store = tmp_path / "patches.sqlite3"
    with sqlite3.connect(store) as db:
        db.executescript(SCHEMA)
        if with_patch:
            db.execute(
                "INSERT INTO patches (key, repo, base_sha, review_sha, "
                "merge_base_sha, patch, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("example/repo@base..head", "example/repo", "base", "head",
                 "merge-base", "diff --git a/a.py b/a.py\n", "ok"),
            )
    output = tmp_path / "instances"
    command = [
        sys.executable, str(ROOT / "scripts/pipeline/build_instance_set.py"),
        "--output-dir", str(output), "--routes", "defect",
    ]
    if both_routes:
        clean = write_rows("clean.jsonl", [])
        clean_index = write_rows("clean-index.jsonl", [])
        command += ["clean", "--clean-verified", str(clean),
                    "--clean-corpus-index", str(clean_index)]
    command += ["--teacher-eligible", str(supervision),
                "--context-index", str(context), "--commits-index", str(commits),
                "--patch-store", str(store)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["selected_routes_patch_complete"] is with_patch
    assert manifest["complete"] is (both_routes and with_patch)
    assert manifest["outputs"]["defect"]["lines"] == 1
    sources = manifest["sources"]
    assert sources["defect_supervision"] == str(supervision)
    if both_routes:
        assert sources["clean_verified"] == [str(clean)]
        assert sources["clean_corpus_index"] == str(clean_index)
    else:
        assert "clean_verified" not in sources
        assert "clean_corpus_index" not in sources
    for paths in sources.values():
        for path in paths if isinstance(paths, list) else [paths]:
            assert Path(path).is_file()
