"""Metric semantics and evidence gates, without any model calls."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from benchmark_eval.martian_bench.collect.review_normalize import review_to_candidates
from benchmark_eval.martian_bench.score import pr_metrics as pm
from benchmark_eval.martian_bench.score.score_job import _input_sha256


def fixture(severities, priorities, matches=(), *, status="completed", job="j"):
    comments = [{"comment": f"golden-{i}", "severity": severity}
                for i, severity in enumerate(severities)]
    findings = [{"title": f"[{priority}] finding-{i}", "body": f"body-{i}",
                 "priority": priority} for i, priority in enumerate(priorities)]
    review = {"findings": findings}
    texts = [c["text"] for c in review_to_candidates(review)]
    fingerprint = _input_sha256(comments, texts)
    matched_goldens = {g for g, c in matches}
    matched_candidates = {c for g, c in matches}
    evaluation = {
        "skipped": not comments, "input_sha256": fingerprint, "errors_count": 0,
        "total_golden": len(comments), "total_candidates": len(texts),
        "tp": len(matched_goldens), "fp": len(texts) - len(matched_candidates),
        "fn": len(comments) - len(matched_goldens),
        "true_positives": [
            {"golden_comment": comments[i]["comment"],
             "severity": comments[i]["severity"]}
            for i in sorted(matched_goldens)
        ],
    }
    comparisons = [{
        "sequence": g * len(texts) + c, "golden_index": g, "candidate_index": c,
        "golden_comment": comment["comment"], "golden_severity": comment["severity"],
        "candidate": candidate,
        "response": {"match": (g, c) in matches, "confidence": 0.9},
    } for g, comment in enumerate(comments) for c, candidate in enumerate(texts)]
    return (
        {"pr": {"golden_comments": comments}},
        {"job": job, "summary": {"errors": 0},
         "no_guard": {"rejected_golden_urls": []}, "evaluations": {"pr": evaluation}},
        [{"golden_url": "pr", "status": status, "review": review, "model": "model",
          "finished_at": "2026-09-21T12:00:00Z"}],
        {"evaluations": {"pr": {
            "total_golden": len(comments), "total_candidates": len(texts),
            "expected_pairs": len(comments) * len(texts),
            "input_sha256": fingerprint, "comparisons": comparisons,
        }}},
    )


def test_p01_fp_requires_no_match_at_any_severity():
    data = fixture(["High", "Low"], ["P2", "P1", "P0", "P3"], {(0, 0), (1, 1)})
    r = pm.derive_trials(*data)[0]
    # A high golden found at predicted P2 is a TP. Predicted P1 matching a low
    # golden is neutral. Only the entirely unmatched predicted P0 is a high FP.
    assert (r["tp_p01"], r["fp_p01"], r["fn_p01"]) == (1, 1, 0)
    assert r["defect_precision_p01"] == 0.5
    assert r["defect_recall_p01"] == 1
    assert r["pr_f1_p01"] == pytest.approx(2 / 3)


def test_any_match_exempts_candidate_even_if_legacy_fp_contains_it():
    data = fixture(["High"], ["P1", "P1"], {(0, 0), (0, 1)})
    data[1]["evaluations"]["pr"]["fp"] = 1  # legacy best-confidence bookkeeping
    r = pm.derive_trials(*data)[0]
    assert r["pr_f1"] == pytest.approx(2 / 3)  # historical main counts unchanged
    assert r["fp_p01"] == 0
    assert r["pr_f1_p01"] == 1


@pytest.mark.parametrize("priority,base_f1,high_f1,cpr", [
    (None, 1, 1, 1), ("P3", 0, 1, 1), ("P2", 0, 1, 1),
    ("P1", 0, 0, 0), ("P0", 0, 0, 0),
])
def test_clean_empty_output_and_priority_threshold(priority, base_f1, high_f1, cpr):
    data = fixture([], [priority] if priority else [])
    r = pm.derive_trials(*data)[0]
    assert r["pr_f1"] == base_f1
    assert r["pr_precision"] == base_f1
    assert r["pr_recall"] == 1  # no golden to miss, even if findings are false
    assert r["pr_f1_p01"] == high_f1
    assert r["pr_precision_p01"] == high_f1
    assert r["pr_recall_p01"] == 1
    assert r["clean_pass_rate_p1"] == cpr
    assert r["defect_recall"] is None
    assert r["defect_recall_p01"] is None


@pytest.mark.parametrize("status", ["failed", "no_review", "invalid_review"])
def test_no_output_is_not_a_successful_clean_prediction(status):
    r = pm.derive_trials(*fixture([], [], status=status))[0]
    assert (r["pr_f1"], r["pr_f1_p01"], r["clean_pass_rate_p1"]) == (0, 0, 0)
    assert (r["pr_precision"], r["pr_recall"]) == (0, 0)
    assert (r["pr_precision_p01"], r["pr_recall_p01"]) == (0, 0)


def test_low_only_golden_with_overstated_priority_is_neutral():
    r = pm.derive_trials(*fixture(["Low"], ["P0"], {(0, 0)}))[0]
    assert (r["tp_p01"], r["fp_p01"], r["fn_p01"]) == (0, 0, 0)
    assert r["pr_f1_p01"] == 1
    assert r["pr_precision_p01"] == r["pr_recall_p01"] == 1
    assert r["defect_precision_p01"] is None


@pytest.mark.parametrize("status,priorities,matches,expected", [
    ("completed", ["P0"], (), (0, 1, 0)),
    ("completed", ["P0"], {(0, 0)}, (1, 1, 1)),
    ("completed", [], (), (1, 1, 1)),
    ("failed", [], (), (0, 0, 0)),
])
def test_no_high_golden_uses_threshold_fp_for_p_and_validity_for_r(
    status, priorities, matches, expected,
):
    r = pm.derive_trials(*fixture(["Low"], priorities, matches, status=status))[0]
    assert (r["pr_precision_p01"], r["pr_recall_p01"], r["pr_f1_p01"]) == expected


def test_clean_pr_has_equal_weight_in_all_three_primary_metrics():
    defect = pm.derive_trials(*fixture(["High"], ["P1"], {(0, 0)}))[0]
    clean = pm.derive_trials(*fixture([], ["P1"]))[0]
    clean["golden_url"] = "clean"
    s = pm.summarize([defect, clean])
    assert (s["pr_precision"], s["pr_recall"], s["pr_f1"]) == (0.5, 1, 0.5)
    assert (s["pr_precision_p01"], s["pr_recall_p01"], s["pr_f1_p01"]) == (0.5, 1, 0.5)
    assert s["defect_precision"] == s["defect_recall"] == 1
    # Each PR's F1 is harmonic(P, R), but the macro means need not be harmonic.
    assert s["pr_f1"] != pytest.approx(
        2 * s["pr_precision"] * s["pr_recall"] / (s["pr_precision"] + s["pr_recall"])
    )


def test_missing_audit_retains_base_metrics_and_high_recall_only():
    data = fixture(["High", "Low"], ["P1"], {(0, 0)})
    r = pm.derive_trials(*data[:3], {})[0]
    assert r["pr_f1"] == pytest.approx(2 / 3)
    assert r["defect_recall_p01"] == 1
    assert r["fp_p01"] is None
    assert r["pr_f1_p01"] is None
    assert r["defect_precision_p01"] is None
    assert r["pr_precision_p01"] is None
    assert r["pr_recall_p01"] == 1
    assert r["p01_audit_issue"]


def test_low_only_golden_missing_audit_does_not_remove_pr_from_primary_p():
    data = fixture(["Low"], ["P1"], {(0, 0)})
    r = pm.derive_trials(*data[:3], {})[0]
    assert r["pr_recall_p01"] == 1
    assert r["pr_precision_p01"] is None
    assert pm.summarize([r])["pr_precision_p01"] is None


@pytest.mark.parametrize("corruption", ["pair_text", "pair_index", "pair_error"])
def test_invalid_matrix_never_becomes_an_unmatched_candidate(corruption):
    data = fixture(["High"], ["P1"], {(0, 0)})
    pair = data[3]["evaluations"]["pr"]["comparisons"][0]
    if corruption == "pair_text":
        pair["candidate"] = "another candidate"
    elif corruption == "pair_index":
        pair["candidate_index"] = 1
    else:
        pair["response"] = {"error": "network error"}
    assert pm.derive_trials(*data)[0]["fp_p01"] is None


def test_no_guard_rejection_overrides_stale_success_lists():
    data = fixture(["High"], ["P1"], {(0, 0)})
    data[1]["no_guard"]["rejected_golden_urls"] = ["pr"]
    data[1]["evaluations"]["pr"].update(tp=0, fp=0, fn=1, no_guard=True)
    r = pm.derive_trials(*data)[0]
    assert r["pr_f1"] == r["pr_f1_p01"] == r["defect_recall_p01"] == 0
    assert not r["valid_output"]


@pytest.mark.parametrize(
    "corruption", ["fingerprint", "duplicate", "unfinished", "errors"],
)
def test_input_identity_and_completion_gates(corruption):
    data = fixture(["High"], ["P1"], {(0, 0)})
    if corruption == "fingerprint":
        data[0]["pr"]["golden_comments"][0]["severity"] = "Low"
    elif corruption == "duplicate":
        data[2].append(copy.deepcopy(data[2][0]))
    elif corruption == "unfinished":
        data[2][0]["finished_at"] = None
    else:
        data[1]["summary"]["errors"] = 1
    with pytest.raises(ValueError):
        pm.derive_trials(*data)


def test_macro_does_not_pool_claims_or_harmonize_averaged_p_and_r():
    a = pm.derive_trials(*fixture(["High"], ["P1"], {(0, 0)}))[0]
    b = pm.derive_trials(*fixture(["High"] * 9, ["P1"], {(0, 0)}))[0]
    b["golden_url"] = "other-pr"
    s = pm.summarize([a, b])
    assert s["pr_f1"] == pytest.approx((1 + 0.2) / 2)
    assert s["defect_recall"] == pytest.approx((1 + 1 / 9) / 2)
    assert s["pr_f1"] != pytest.approx(4 / 12)  # micro F1
    assert s["clean_pass_rate_p1"] is None


def test_repeat_coverage_and_duplicate_identity_are_required():
    rows = pm.derive_trials(*fixture(["High"], ["P1"], {(0, 0)}))
    with pytest.raises(ValueError, match="Duplicate"):
        pm.summarize(rows + rows)
    other = copy.deepcopy(rows[0])
    other.update(job="repeat2", golden_url="another-pr")
    with pytest.raises(ValueError, match="Incomplete repeat"):
        pm.summarize(rows + [other])


def test_cannot_pool_different_models():
    rows = pm.derive_trials(*fixture(["High"], ["P1"], {(0, 0)}))
    other = {**rows[0], "model": "different", "job": "repeat2"}
    with pytest.raises(ValueError, match="different model"):
        pm.summarize(rows + [other])


def test_three_repeats_have_one_weight_per_pr():
    rows = []
    for i in range(3):
        a = pm.derive_trials(*fixture(["High"], ["P1"], {(0, 0)}, job=f"s{i}"))[0]
        b = pm.derive_trials(*fixture([], [], job=f"s{i}"))[0]
        b["golden_url"] = "clean"
        b["pr_f1"] = float(i == 0)
        rows.extend([a, b])
    assert pm.summarize(rows)["pr_f1"] == pytest.approx((1 + 1 / 3) / 2)


def write_inputs(tmp_path, data):
    paths = []
    names = ["golden.json", "score.json", "collection.jsonl", "pairs.json"]
    for name, value in zip(names, data):
        path = tmp_path / name
        text = ("\n".join(json.dumps(x) for x in value)
                if name.endswith("jsonl") else json.dumps(value))
        path.write_text(text)
        paths.append(path)
    return paths


def test_derived_artifact_preserves_sources_and_invalidates_changed_evidence(tmp_path):
    g, s, c, a = write_inputs(tmp_path, fixture(["High"], ["P1"], {(0, 0)}))
    before = {p: p.read_bytes() for p in (g, s, c, a)}
    out = tmp_path / "derived.json"
    pm.write_report(golden_path=g, inputs=[(s, c, a)], output=out)
    assert pm.report_current(out, ["j"], g)
    assert all(p.read_bytes() == text for p, text in before.items())
    a.write_text(a.read_text() + "\n")
    assert not pm.report_current(out, ["j"], g)


def test_missing_matrix_fails_strict_export_without_erasing_previous_report(tmp_path):
    g, s, c, a = write_inputs(tmp_path, fixture(["High"], ["P1"], {(0, 0)}))
    a.unlink()
    out = tmp_path / "derived.json"
    out.write_text("previous report")
    with pytest.raises(ValueError, match="lack a complete pair"):
        pm.write_report(golden_path=g, inputs=[(s, c, a)], output=out)
    assert out.read_text() == "previous report"
    report = pm.write_report(golden_path=g, inputs=[(s, c, a)], output=out,
                             require_complete=False)
    assert report["summary"]["defect_precision_p01"] is None
    assert report["summary"]["defect_recall_p01"] == 1


def test_postprocessing_cli_reads_existing_scores_without_model_calls(tmp_path, capsys):
    data = fixture(["High"], ["P1"], {(0, 0)}, job="j")
    paths = write_inputs(tmp_path, data)
    scores = tmp_path / "scores"
    scores.mkdir()
    previous_report = scores / "j_pr_metrics.json"
    previous_report.write_text("previous report")
    for source, name in zip(paths[1:], [
        "j_claim_all_noguard.json", "j_openhands.jsonl",
        "j__claim_all_gpt56_pairs.json",
    ]):
        source.rename(scores / name)
    args = ["--job", "j", "--state", str(tmp_path), "--golden", str(paths[0])]
    assert pm.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["percent"]["pr_f1"] == 100
    assert result["percent"]["pr_precision"] == 100
    assert result["percent"]["pr_recall"] == 100
    assert result["percent"]["clean_pass_rate_p1"] is None
    assert Path(result["output"]).name == "j_pr_equal_metrics.json"
    assert previous_report.read_text() == "previous report"
    assert pm.main(args + ["--check"]) == 0
