"""score_parallel's merge must be a partition and must sum, not average."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from benchmark_eval.martian_bench.scripts import score_parallel as sp


def _shard(dir_: Path, i: int, evals: dict, tp: int, fp: int, fn: int) -> Path:
    golden = dir_ / f"golden_{i}.json"
    golden.write_text(json.dumps({k: [] for k in evals}))
    (dir_ / f"score_{i}.json").write_text(json.dumps({
        "schema_version": 1, "job": "j", "benchmark_data": {"path": str(golden)},
        "summary": {"n_pr": len(evals), "n_with_output": len(evals),
                    "total_candidates": tp + fp, "total_golden": tp + fn,
                    "tp": tp, "fp": fp, "fn": fn, "errors": 0},
        "evaluations": evals,
    }))
    return golden


def _golden_file(tmp: Path, keys: list[str]) -> tuple[Path, dict]:
    data = {k: [] for k in keys}
    g = tmp / "benchmark_data.json"
    g.write_text(json.dumps(data))
    return g, data


def test_merge_sums_disjoint_shards_and_recomputes_f1(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "SCORES", tmp_path / "scores")
    sp.SCORES.mkdir()
    g, data = _golden_file(tmp_path, ["pr-a", "pr-b", "pr-c"])
    shards = [
        _shard(tmp_path, 0, {"pr-a": {}, "pr-c": {}}, tp=3, fp=1, fn=2),
        _shard(tmp_path, 1, {"pr-b": {}}, tp=1, fp=3, fn=0),
    ]
    out = sp.merge("j", shards, "_x", g, data)
    s = json.loads(out.read_text())["summary"]
    assert (s["tp"], s["fp"], s["fn"]) == (4, 4, 2)
    assert s["precision"] == pytest.approx(0.5)
    assert s["recall"] == pytest.approx(4 / 6)
    assert s["f1"] == pytest.approx(2 * 0.5 * (4 / 6) / (0.5 + 4 / 6))
    blob = json.loads(out.read_text())
    assert blob["benchmark_data"]["n_entries"] == 3
    expected = hashlib.sha256(g.read_bytes()).hexdigest()
    assert blob["benchmark_data"]["sha256"] == expected


def test_merge_rejects_a_pr_present_in_two_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "SCORES", tmp_path / "scores")
    sp.SCORES.mkdir()
    g, data = _golden_file(tmp_path, ["pr-a", "pr-b"])
    shards = [
        _shard(tmp_path, 0, {"pr-a": {}, "pr-b": {}}, 1, 1, 1),
        _shard(tmp_path, 1, {"pr-b": {}}, 1, 1, 1),  # stale, from another partition
    ]
    with pytest.raises(SystemExit, match="not a partition"):
        sp.merge("j", shards, "_x", g, data)


def test_merge_rejects_a_missing_pr(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "SCORES", tmp_path / "scores")
    sp.SCORES.mkdir()
    g, data = _golden_file(tmp_path, ["pr-a", "pr-b"])
    shards = [_shard(tmp_path, 0, {"pr-a": {}}, 1, 1, 1)]  # a shard that died midway
    with pytest.raises(SystemExit, match="missing 1"):
        sp.merge("j", shards, "_x", g, data)


def test_shard_goldens_partitions_every_pr_exactly_once(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "STATE", tmp_path / "state")
    g, _ = _golden_file(tmp_path, [f"pr-{i}" for i in range(11)])
    shards, data = sp.shard_goldens(g, "j", 4)
    seen: list[str] = []
    for s in shards:
        seen += list(json.loads(s.read_text()))
    assert sorted(seen) == sorted(data)
    assert len(seen) == len(set(seen)) == 11
    # a different shard count gets its own directory, so partitions never mix
    other, _ = sp.shard_goldens(g, "j", 3)
    assert other[0].parent != shards[0].parent


@pytest.mark.parametrize("damage", [None, "changed", "missing"])
def test_merge_retains_and_verifies_every_request_receipt(
    tmp_path, monkeypatch, damage,
):
    monkeypatch.setattr(sp, "SCORES", tmp_path)
    golden, data = _golden_file(tmp_path, ["a", "b", "legacy"])
    shards = [_shard(tmp_path, i, {key: {}}, 1, 0, 0)
              for i, key in enumerate(data)]
    expected = []
    for i in range(2):
        path = tmp_path / f"score_{i}.requests.jsonl"
        path.write_text(json.dumps({"event": "fixture", "shard": i}) + "\n")
        receipt = {"path": str(path),
                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        score = tmp_path / f"score_{i}.json"
        blob = json.loads(score.read_text())
        blob["request_receipts"] = [receipt]
        score.write_text(json.dumps(blob))
        expected.append({"score_output": str(score), **receipt})
    expected.append({"score_output": str(tmp_path / "score_2.json"),
                     "path": None, "sha256": None})
    if damage:
        path = tmp_path / "score_1.requests.jsonl"
        if damage == "changed":
            path.write_text("changed\n")
        else:
            path.unlink()
        with pytest.raises(SystemExit, match="Request receipt changed or missing"):
            sp.merge("j", shards, "_x", golden, data)
    else:
        result = json.loads(sp.merge("j", shards, "_x", golden, data).read_text())
        assert result["request_receipts"] == expected
        assert result["summary"]["f1"] == 1.0
