"""Malformed findings remain invalid through collection and clean metrics."""
import json

import pytest

from benchmark_eval.martian_bench.collect.collect import collect_trial
from benchmark_eval.martian_bench.collect.review_normalize import normalize_review
from benchmark_eval.martian_bench.score.pr_metrics import derive_trials
from benchmark_eval.martian_bench.score.score_job import _input_sha256


@pytest.mark.parametrize("findings", [["[P1] Bad code"], "[P1] Bad code", None, 7])
def test_invalid_findings_cannot_become_a_successful_clean_review(tmp_path, findings):
    trial = tmp_path / "trial"
    (trial / "verifier").mkdir(parents=True)
    raw = {"findings": findings, "overall_correctness": "patch is correct",
           "overall_explanation": "Fixture", "overall_confidence_score": 0.9}
    (trial / "verifier/review.json").write_text(json.dumps(raw))
    row = collect_trial(trial)
    assert row["status"] == "invalid_review"
    assert not row["review_diagnostics"]["valid_schema"]
    assert row["review"]["findings"] == findings
    url = "https://github.com/fixture/repo/pull/1"
    row.update(golden_url=url, model="fixture", finished_at="2026-11-04T00:00:00Z")
    score = {"job": "fixture", "summary": {"errors": 0}, "no_guard": {},
             "evaluations": {url: {"skipped": True, "errors_count": 0,
                                    "input_sha256": _input_sha256([], [])}}}
    metric = derive_trials({url: {"golden_comments": []}}, score, [row], {})[0]
    assert metric["clean_pass_rate_p1"] == 0.0
    assert not metric["valid_output"]


def test_missing_findings_is_not_fabricated_as_empty():
    review = normalize_review({"overall_correctness": "patch is correct"})
    assert "findings" not in review
