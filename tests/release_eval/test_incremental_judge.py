"""Incremental judging must exclude pending inputs and reuse successful pairs."""

import asyncio
import json

import pytest

from benchmark_eval.martian_bench.collect import collect
from benchmark_eval.martian_bench.score import score_job


def _trial(root, name, url, *, finished=True):
    trial = root / name
    trial.mkdir()
    task = root.parent / f"task-{name}"
    task.mkdir()
    (task / "metadata.json").write_text(json.dumps({"golden_url": url}))
    (trial / "config.json").write_text(json.dumps({"task": {"path": str(task)}}))
    (trial / "result.json").write_text(json.dumps({
        "task_id": {"path": str(task)}, "finished_at": "now" if finished else None,
    }))
    return trial


def test_terminal_snapshot_excludes_pending_rejects_changes_and_duplicates(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    ready = _trial(job, "ready", "url-a")
    _trial(job, "pending", "url-b", finished=False)
    cache = {}
    records, summary = collect.collect_completed_job(job, cache=cache)
    assert [r["golden_url"] for r in records] == ["url-a"]
    assert summary["n_trials"] == 1
    assert summary["input_receipts"]["url-a"]["sha256"]["result.json"]
    with (ready / "result.json").open("a") as handle:
        handle.write(" ")
    with pytest.raises(ValueError, match="changed"):
        collect.collect_completed_job(job, cache=cache)
    _trial(job, "duplicate", "url-a")
    with pytest.raises(ValueError, match="duplicate"):
        collect.collect_completed_job(job)


def test_snapshot_rejects_change_during_read(tmp_path, monkeypatch):
    job = tmp_path / "job"
    job.mkdir()
    trial = _trial(job, "ready", "url-a")
    original = collect.collect_trial

    def changing(*args, **kwargs):
        record = original(*args, **kwargs)
        (trial / "config.json").write_text("{}")
        return record

    monkeypatch.setattr(collect, "collect_trial", changing)
    with pytest.raises(ValueError, match="changed during collection"):
        collect.collect_completed_job(job)


def test_new_terminal_pr_is_judged_once_and_final_pass_reuses_cache(
    tmp_path, monkeypatch,
):
    score_job._configure_judge_timeout()
    import code_review_benchmark.step3_judge_comments as step3

    job = tmp_path / "job"
    job.mkdir()
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps({url: {
        "golden_comments": [{"comment": url, "severity": "P1"}],
    } for url in ("a", "b")}))
    ready, calls = [], []

    class Judge:
        def __init__(self, **kwargs):
            pass

        async def match_comment(self, golden, candidate):
            calls.append(candidate)
            return {"match": True, "confidence": 0.9}

    def snapshot(*args, **kwargs):
        return ([{"golden_url": u, "review": u} for u in ready],
                {"input_receipts": {u: {"sha256": u} for u in ready}})

    monkeypatch.setattr(step3, "LLMJudge", Judge)
    monkeypatch.setattr(score_job, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(score_job, "collect_completed_job", snapshot)
    monkeypatch.setattr(score_job, "review_to_candidates", lambda u: [{"text": u}])
    monkeypatch.setenv("MARTIAN_API_KEY", "test-only")
    args = score_job._parse_args([
        "--job-dir", str(job), "--benchmark-data", str(golden),
        "--output", str(tmp_path / "score.json"),
        "--pairwise-audit-output", str(tmp_path / "pairs.json"),
        "--judge-model", "test", "--judge-base-url", "https://example.invalid/v1",
        "--watch-completed",
    ])
    result = asyncio.run(score_job.score(args))
    assert result["evaluations"] == {}
    assert result["summary"]["fn"] == 0
    ready.append("a")
    result = asyncio.run(score_job.score(args))
    assert set(result["evaluations"]) == {"a"}
    assert not result["incremental"]["complete"]
    ready.append("b")
    result = asyncio.run(score_job.score(args))
    assert result["incremental"]["complete"]
    assert calls == ["a", "b"]
    args.watch_completed = False
    monkeypatch.setattr(score_job, "load_job_candidates",
                        lambda _: {u: [{"text": u}] for u in ready})
    monkeypatch.setattr(score_job, "collect_job", lambda _: ([], {}))
    result = asyncio.run(score_job.score(args))
    assert result["summary"]["tp"] == 2
    assert calls == ["a", "b"]
