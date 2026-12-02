import asyncio
import fcntl
import json
from argparse import Namespace

import pytest

from benchmark_eval.martian_bench.score.judge_runtime import LimitedJudge, PairJournal
from benchmark_eval.martian_bench.score.score_job import _PairwiseAuditJudge


def test_completed_pairs_survive_interruption_within_pr(tmp_path):
    path = tmp_path / "pairs.progress.jsonl"
    identity = {"job_dir": "/job", "judge": {"model": "fixed"}}
    golden = [{"comment": "bug", "severity": "P1"}]
    candidates = ["yes", "no"]

    class Delegate:
        def __init__(self):
            self.calls = []

        async def match_comment(self, golden, candidate):
            self.calls.append(candidate)
            return {"match": candidate == "yes", "confidence": 0.8}

    first = PairJournal(path, identity)
    delegate = Delegate()
    audit = _PairwiseAuditJudge(
        delegate, golden, candidates,
        checkpoint=lambda row: first.checkpoint("url", "hash", row),
    )
    asyncio.run(audit.match_comment("bug", "yes"))
    # The PR did not finish and no native PR audit was written.
    resumed = PairJournal(path, identity)
    retry = Delegate()
    audit = _PairwiseAuditJudge(
        retry, golden, candidates,
        resumed.prior("url", "hash", golden, candidates, []),
    )

    async def finish():
        return await asyncio.gather(
            *(audit.match_comment("bug", c) for c in candidates)
        )

    assert asyncio.run(finish()) == [
        {"match": True, "confidence": 0.8},
        {"match": False, "confidence": 0.8},
    ]
    assert retry.calls == ["no"]
    assert resumed.prior("url", "changed", golden, candidates, []) == []


def test_errors_retry_but_conflicting_canonical_decisions_fail(tmp_path):
    path = tmp_path / "pairs.jsonl"
    journal = PairJournal(path, {"judge": "same"})
    row = {"golden_index": 0, "candidate_index": 0, "response": {"error": "timeout"}}
    journal.checkpoint("url", "hash", row)
    golden, candidates = [{"comment": "g"}], ["c"]
    reloaded = PairJournal(path, {"judge": "same"})
    assert reloaded.prior("url", "hash", golden, candidates, []) == []
    row["response"] = {"match": True, "confidence": 1}
    journal.checkpoint("url", "hash", row)
    prior = journal.prior("url", "hash", golden, candidates, [])
    prior[0] = {**prior[0], "response": {"match": False, "confidence": 1}}
    with pytest.raises(ValueError, match="differs"):
        journal.prior("url", "hash", golden, candidates, prior)
    with pytest.raises(ValueError, match="identity"):
        PairJournal(path, {"judge": "different"})
    # A partial append is retained for inspection, never silently treated as done.
    with path.open("a") as target:
        target.write('{"incomplete":')
    with pytest.raises(json.JSONDecodeError):
        PairJournal(path, {"judge": "same"})


def test_shared_slots_release_on_cancel_and_delegate_failure(tmp_path):
    class Delegate:
        async def match_comment(self, golden, candidate):
            raise RuntimeError("provider failed")

    async def run():
        limiter = LimitedJudge(Delegate(), tmp_path, capacity=1, per_shard=1)
        other_owner = (tmp_path / "0.lock").open("a")
        fcntl.flock(other_owner, fcntl.LOCK_EX)
        blocked = asyncio.create_task(limiter.match_comment("g", "c"))
        await asyncio.sleep(0.03)
        assert not blocked.done()
        blocked.cancel()
        with pytest.raises(asyncio.CancelledError):
            await blocked
        other_owner.close()
        with pytest.raises(RuntimeError, match="provider"):
            await asyncio.wait_for(limiter.match_comment("g", "c"), 1)
        with (tmp_path / "0.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    asyncio.run(run())


def test_score_resumes_partial_pr_without_rejudging_success(tmp_path, monkeypatch):
    from benchmark_eval.martian_bench.score import score_job

    score_job._configure_judge_timeout()
    import code_review_benchmark.step3_judge_comments as step3

    job = tmp_path / "job"
    job.mkdir()
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps({"url": {
        "golden_comments": [{"comment": "bug", "severity": "P1"}],
    }}))
    calls = []
    interrupted = True

    class Delegate:
        def __init__(self, **kwargs):
            pass

        async def match_comment(self, golden, candidate):
            calls.append(candidate)
            if candidate == "slow" and interrupted:
                await asyncio.sleep(100)
            return {"match": candidate == "fast", "confidence": 0.8}

    monkeypatch.setattr(step3, "LLMJudge", Delegate)
    monkeypatch.setattr(score_job, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(score_job, "load_job_candidates", lambda _: {
        "url": [{"text": "fast"}, {"text": "slow"}],
    })
    monkeypatch.setattr(score_job, "collect_job", lambda _: ([], {}))
    monkeypatch.setenv("MARTIAN_API_KEY", "test-only")
    args = Namespace(
        job_dir=job, job=None, benchmark_data=golden,
        judge_api_key_env="MARTIAN_API_KEY", judge_model="test-judge",
        judge_base_url="https://example.invalid/v1", structured_output=False,
        output=tmp_path / "score.json", force=False,
        pairwise_audit_output=tmp_path / "score_pairs.json",
    )

    async def cancel_mid_pr():
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(score_job.score(args), 0.1)

    asyncio.run(cancel_mid_pr())
    assert not args.output.exists()
    assert args.pairwise_audit_output.with_suffix(".progress.jsonl").exists()
    interrupted = False
    result = asyncio.run(score_job.score(args))
    assert calls.count("fast") == 1
    assert result["summary"]["errors"] == 0
    assert result["pairwise_audit"]["total_pairs"] == 2
    assert result["summary"]["tp"] == 1
