"""Regression coverage for pooled scores and retrospective no-output policy."""

import copy
import json
from pathlib import Path

import pytest

from benchmark_eval.martian_bench.score import micro_metrics as mm
from benchmark_eval.martian_bench.score import pr_metrics as pm


def row(url, counts, *, clean=False, valid=True, job="j", high_fp=0):
    tp, fp, fn = counts
    return {
        "golden_url": url, "job": job, "model": "m",
        "golden_count": 0 if clean else tp + fn, "p01_golden_count": 0,
        "tp": tp, "fp": fp, "fn": fn,
        "tp_p01": 0, "fp_p01": high_fp, "fn_p01": 0,
        "valid_output": valid, "original_valid_output": valid,
        "retry_as_no_output": False, "clean_pass_rate_p1": float(valid)
        if clean else None,
    }


def test_pooled_counts_not_mean_of_pr_or_repeat_rates():
    rows = [row("small", (1, 0, 0)), row("large", (0, 0, 9)),
            row("small", (0, 0, 1), job="k"),
            row("large", (1, 3, 8), job="k")]
    s = mm.summarize(rows)
    assert (s["tp"], s["fp"], s["fn"]) == (2, 3, 18)
    assert s["precision"] == 2 / 5
    assert s["recall"] == 2 / 20
    assert s["f1"] == 4 / 25
    assert s["n_trials"] == 4


def test_legacy_clean_skip_includes_false_alarms_but_counts_failures():
    rows = [row("defect", (1, 1, 1)), row("clean", (0, 20, 0), clean=True),
            row("failed_clean", (0, 0, 0), clean=True, valid=False)]
    s = mm.summarize(rows)
    assert s["precision"] == s["recall"] == s["f1"] == 0.5
    assert s["failed_outputs"] == 1
    assert s["clean_pass_rate_p1"] == 0.5


def test_missing_high_audit_does_not_block_main_metrics():
    s = mm.summarize([row("pr", (1, 1, 1), high_fp=None)])
    assert s["f1"] == 0.5
    assert s["precision_p01"] is s["f1_p01"] is None
    assert s["p01_audit_missing_trials"] == 1


@pytest.mark.parametrize("rows", [
    [row("p", (1, 0, 0)), row("p", (1, 0, 0))],
    [row("p", (1, 0, 0)), row("q", (1, 0, 0), job="k")],
    [row("p", (1, 0, 0)), row("p", (2, 0, 0), job="k")],
])
def test_incomplete_duplicate_or_changed_goldens_fail_closed(rows):
    with pytest.raises(ValueError):
        mm.summarize(rows)


def test_retry_zeroes_tp_and_fp_without_dropping_golden(monkeypatch):
    original = row("p", (1, 5, 1))
    original.update(candidate_count=6, pr_f1=0.1, pr_precision=0.1,
                    defect_recall=0.5, p01_golden_count=1,
                    tp_p01=1, fp_p01=None, fn_p01=0)
    monkeypatch.setattr(pm, "derive_trials", lambda *a: [copy.deepcopy(original)])
    score = {"job": "j", "summary": {"tp": 1, "fp": 5, "fn": 1, "errors": 0},
             "evaluations": {"p": {"tp": 1, "fp": 5, "fn": 1}}}
    args = ({"p": {}}, score, [{"golden_url": "p", "task_id": "task"}], {})
    before = copy.deepcopy(score)
    retained = mm.derive_trials(*args)[0]
    corrected = mm.derive_trials(*args, {"p": {"task": "task"}})[0]
    assert (retained["tp"], retained["fp"], retained["fn"]) == (1, 5, 1)
    assert (corrected["tp"], corrected["fp"], corrected["fn"]) == (0, 0, 2)
    assert (corrected["tp_p01"], corrected["fp_p01"], corrected["fn_p01"]) == (0, 0, 1)
    assert not corrected["valid_output"]
    assert not any(k.startswith(("pr_", "defect_")) for k in corrected)
    assert score == before
    s = mm.summarize([corrected])
    assert s["failed_outputs"] == s["newly_no_output_trials"] == 1
    with pytest.raises(ValueError, match="identity"):
        mm.derive_trials(*args, {"p": {"task": "different"}})
    with pytest.raises(ValueError, match="outside"):
        mm.derive_trials(*args, {"other": {"task": "task"}})


def test_retry_manifest_requires_coverage_and_unchanged_evidence(tmp_path: Path):
    evidence = tmp_path / "job.log"
    evidence.write_text("original\n")
    manifest = tmp_path / "retry.json"
    job = "lego-review-major-low1k-bm100-s1"
    data = {
        "policy": "pooled-micro-v1-defect-retry-no-output-20260923",
        "user_directed": True,
        "jobs": {
            job: {
                "sources": [{"path": str(evidence), "sha256": pm.digest(evidence)}],
                "no_output": [{"task": "t", "golden_url": "u"}],
            }
        },
    }
    manifest.write_text(json.dumps(data))
    assert set(mm.load_retry_exclusions(job, manifest)[0]) == {"u"}
    assert mm.load_retry_exclusions("new-ckpt-bm100-s1", None) == ({}, [])
    with pytest.raises(KeyError):
        mm.load_retry_exclusions("lego-review-major-low1k-bm100-s2", manifest)
    evidence.write_text("changed\n")
    with pytest.raises(ValueError, match="changed"):
        mm.load_retry_exclusions(job, manifest)
